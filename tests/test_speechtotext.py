"""Tests for SpeechToText component — requires rclpy."""

import json
import queue
import sys
import threading
import time
import wave
from collections import deque

import numpy as np
import pytest
from builtin_interfaces.msg import Time
from unittest.mock import MagicMock, patch

from agents.config import SpeechToTextConfig
from agents.ros import (
    VOICE_SIGNALS_TOPIC,
    Action,
    Audio,
    MutuallyExclusiveCallbackGroup,
    Topic,
    VoiceSignal,
)
from agents.utils import VADStatus
from agents.components.model_component import ModelComponent
from agents.components.speechtotext import SpeechToText
from agents.utils.voice_signals import VoiceSignals
from tests.conftest import mock_component_internals


class TestSTTConstruction:
    def test_with_model_client(self, rclpy_init, mock_model_client):
        audio = Topic(name="audio", msg_type="Audio")
        text = Topic(name="text", msg_type="String")
        comp = SpeechToText(
            inputs=[audio],
            outputs=[text],
            model_client=mock_model_client,
            config=SpeechToTextConfig(),
            trigger=audio,
            component_name="test_stt",
        )
        assert comp.model_client is mock_model_client

    def test_with_local_model(self, rclpy_init):
        audio = Topic(name="audio", msg_type="Audio")
        text = Topic(name="text", msg_type="String")
        comp = SpeechToText(
            inputs=[audio],
            outputs=[text],
            config=SpeechToTextConfig(enable_local_model=True),
            trigger=audio,
            component_name="test_stt_local",
        )
        assert comp.config.enable_local_model is True

    def test_no_client_no_local_raises(self, rclpy_init):
        audio = Topic(name="audio", msg_type="Audio")
        text = Topic(name="text", msg_type="String")
        with pytest.raises(TypeError):
            SpeechToText(
                inputs=[audio],
                outputs=[text],
                config=SpeechToTextConfig(),
                trigger=audio,
                component_name="test_stt_fail",
            )

    def test_float_trigger_raises(self, rclpy_init, mock_model_client):
        audio = Topic(name="audio", msg_type="Audio")
        text = Topic(name="text", msg_type="String")
        with pytest.raises(TypeError):
            SpeechToText(
                inputs=[audio],
                outputs=[text],
                model_client=mock_model_client,
                config=SpeechToTextConfig(),
                trigger=1.0,
                component_name="test_stt_timed",
            )


class TestSTTLocalModel:
    def _loaded(self, has_gpu=True, **config):
        """Gives the model a local SpeechToText loads with the given config."""
        audio = Topic(name="audio", msg_type="Audio")
        comp = SpeechToText(
            inputs=[audio],
            outputs=[Topic(name="text", msg_type="String")],
            config=SpeechToTextConfig(enable_local_model=True, **config),
            trigger=audio,
            component_name="test_stt_local_model",
        )
        with (
            patch("agents.utils.local_stt.LocalSTT"),
            patch(
                "agents.utils.local_models._sherpa_onnx_has_gpu", return_value=has_gpu
            ),
            patch("agents.components.speechtotext.load_model_repo") as load,
        ):
            comp._deploy_local_model()
        return load.call_args.args[1]

    def test_the_default_model_follows_the_device(self, rclpy_init):
        on_gpu = self._loaded(device_local_model="cuda")
        assert self._loaded(device_local_model="cpu") == f"{on_gpu}-int8"
        assert self._loaded(device_local_model="cuda", has_gpu=False) != on_gpu

    def test_a_model_named_in_the_config_is_kept(self, rclpy_init):
        assert self._loaded(local_model_path="some/model") == "some/model"


class TestSTTCreateInput:
    @pytest.fixture
    def stt(self, rclpy_init, mock_model_client):
        audio = Topic(name="audio", msg_type="Audio")
        text = Topic(name="text", msg_type="String")
        comp = SpeechToText(
            inputs=[audio],
            outputs=[text],
            model_client=mock_model_client,
            config=SpeechToTextConfig(),
            trigger=audio,
            component_name="test_stt_input",
        )
        mock_component_internals(comp)
        return comp

    def test_from_vad_speech(self, stt):
        stt.config.enable_vad = True
        result = stt._create_input(speech=[b"aaa", b"bbb"])
        assert result is not None
        assert result["query"] == b"aaabbb"

    def test_from_trigger(self, stt):
        trigger = Topic(name="audio", msg_type="Audio")
        mock_cb = MagicMock()
        mock_cb.get_output.return_value = b"audio_bytes"
        stt.trig_callbacks = {"audio": mock_cb}

        result = stt._create_input(topic=trigger)
        assert result is not None
        assert result["query"] == b"audio_bytes"
        # Check the sound a recorded call names
        assert stt._call_inputs == [("audio", mock_cb.msg)]

    def test_empty_returns_none(self, stt):
        trigger = Topic(name="audio", msg_type="Audio")
        mock_cb = MagicMock()
        mock_cb.get_output.return_value = None
        stt.trig_callbacks = {"audio": mock_cb}

        result = stt._create_input(topic=trigger)
        assert result is None

    def test_warmup_times_a_call_when_the_client_takes_the_audio_out_of_its_input(
        self, stt, mock_model_client
    ):
        sounds = []

        def inference(inference_input):
            sounds.append(inference_input.pop("query"))
            return {"output": "test"}

        mock_model_client.inference.side_effect = inference
        stt._warmup()
        assert len(sounds) == 2
        assert sounds[0] == sounds[1]
        stt.get_logger().error.assert_not_called()


class TestSTTEndOfSpeech:
    """What happens to the buffered speech when the VAD reports its end"""

    @pytest.fixture
    def stt(self, rclpy_init, mock_model_client):
        audio = Topic(name="audio", msg_type="Audio")
        text = Topic(name="text", msg_type="String")
        comp = SpeechToText(
            inputs=[audio],
            outputs=[text],
            model_client=mock_model_client,
            config=SpeechToTextConfig(enable_vad=True),
            trigger=audio,
            component_name="test_stt_end_of_speech",
        )
        mock_component_internals(comp)
        comp.get_ros_time = MagicMock(return_value=Time(sec=5))
        comp.speech_buffer = deque(maxlen=10)
        comp.utterances = queue.Queue()
        comp.paused_speech = None
        comp.turn_detector = None
        comp._signals = MagicMock()
        return comp

    @staticmethod
    def _start_of_speech(stt):
        stt._SpeechToText__process_vad_output(VADStatus.START)

    @staticmethod
    def _pause(stt, *blocks):
        stt.speech_buffer.extend(blocks)
        stt._SpeechToText__process_vad_output(VADStatus.PAUSE)

    @staticmethod
    def _end_of_speech(stt, *blocks):
        stt.speech_buffer.extend(blocks)
        stt._SpeechToText__process_vad_output(VADStatus.END)

    @staticmethod
    def _transcribe(stt):
        """Run the transcription thread's loop over what is waiting"""
        stt.utterances.put(None)
        stt._transcribe_utterances()

    def test_the_listening_thread_does_not_transcribe(self, stt, mock_model_client):
        self._end_of_speech(stt, b"aaa", b"bbb")

        mock_model_client.inference.assert_not_called()
        assert stt.utterances.qsize() == 1
        assert not stt.speech_buffer

    def test_utterances_are_transcribed_in_order(self, stt, mock_model_client):
        # a new result for each call, as publishing empties it
        mock_model_client.inference.side_effect = lambda _: {"output": "text"}
        self._end_of_speech(stt, b"one", b"one")
        self._end_of_speech(stt, b"two")
        self._transcribe(stt)

        heard = [c[0][0]["query"] for c in mock_model_client.inference.call_args_list]
        assert heard == [b"oneone", b"two"]
        assert stt.publishers_dict["out"].publish.call_count == 2

    def test_speech_during_a_transcription_is_kept(self, stt, mock_model_client):
        def transcribe(_):
            # the audio callback buffers the next utterance meanwhile
            stt.speech_buffer.append(b"second")
            return {"output": "first"}

        mock_model_client.inference.side_effect = transcribe
        self._end_of_speech(stt, b"first")
        self._transcribe(stt)

        assert mock_model_client.inference.call_args[0][0]["query"] == b"first"
        assert list(stt.speech_buffer) == [b"second"]

    def test_a_transcript_carries_its_turn_and_the_end_of_its_speech(self, stt):
        stt._turn = 7
        self._start_of_speech(stt)
        self._end_of_speech(stt, b"aaa")
        self._transcribe(stt)

        stt.publishers_dict["out"].publish.assert_called_once_with(
            "test", turn_id=8, stamp=stt.get_ros_time.return_value, speaker=""
        )

    def test_a_turn_keeps_its_id_when_the_next_one_has_started(
        self, stt, mock_model_client
    ):
        mock_model_client.inference.side_effect = lambda _: {"output": "text"}
        stt._turn = 7
        self._start_of_speech(stt)
        self._end_of_speech(stt, b"one")
        # the user speaks again before the first utterance is transcribed
        self._start_of_speech(stt)
        self._end_of_speech(stt, b"two")
        self._transcribe(stt)

        published = stt.publishers_dict["out"].publish.call_args_list
        assert [c.kwargs["turn_id"] for c in published] == [8, 9]

    def test_no_speech_is_not_transcribed(self, stt):
        self._pause(stt)
        self._end_of_speech(stt)

        assert stt.utterances.empty()

    def test_speech_is_transcribed_at_a_pause(self, stt, mock_model_client):
        self._pause(stt, b"aaa", b"bbb")
        self._transcribe(stt)

        assert mock_model_client.inference.call_args[0][0]["query"] == b"aaabbb"
        # its transcript waits for the end of the turn
        stt.publishers_dict["out"].publish.assert_not_called()

    def test_a_turn_that_ends_at_a_pause_is_not_transcribed_again(
        self, stt, mock_model_client
    ):
        stt._turn = 8
        self._pause(stt, b"aaa")
        self._end_of_speech(stt, b"quiet")
        self._transcribe(stt)

        mock_model_client.inference.assert_called_once()
        assert mock_model_client.inference.call_args[0][0]["query"] == b"aaa"
        stt.publishers_dict["out"].publish.assert_called_once_with(
            "test", turn_id=8, stamp=stt.get_ros_time.return_value, speaker=""
        )

    def test_speech_after_a_pause_is_transcribed_with_what_came_before(
        self, stt, mock_model_client
    ):
        mock_model_client.inference.side_effect = lambda _: {"output": "text"}
        self._pause(stt, b"one")
        stt._SpeechToText__process_vad_output(VADStatus.RESUME)
        self._pause(stt, b"two")
        self._end_of_speech(stt)
        self._transcribe(stt)

        heard = [c[0][0]["query"] for c in mock_model_client.inference.call_args_list]
        assert heard == [b"one", b"onetwo"]
        stt.publishers_dict["out"].publish.assert_called_once()

    def test_a_turn_that_ends_after_more_speech_is_transcribed_whole(
        self, stt, mock_model_client
    ):
        mock_model_client.inference.side_effect = lambda _: {"output": "text"}
        self._pause(stt, b"one")
        stt._SpeechToText__process_vad_output(VADStatus.RESUME)
        self._end_of_speech(stt, b"two")
        self._transcribe(stt)

        heard = [c[0][0]["query"] for c in mock_model_client.inference.call_args_list]
        assert heard == [b"one", b"onetwo"]
        stt.publishers_dict["out"].publish.assert_called_once()

    @pytest.fixture
    def interim(self, stt, mock_model_client):
        """The listener with interim transcripts on and a StreamingString output"""
        stt.config.interim_transcripts = True
        stt.publishers_dict["out"].output_topic = Topic(
            name="text", msg_type="StreamingString"
        )
        stt._turn = 8
        mock_model_client.inference.side_effect = lambda _: {"output": "text"}
        return stt

    def test_the_text_so_far_is_published_at_a_pause_marked_not_done(self, interim):
        self._pause(interim, b"aaa")
        self._transcribe(interim)

        interim.publishers_dict["out"].publish.assert_called_once_with(
            "text", done=False, turn_id=8, speaker=""
        )

    def test_the_whole_text_follows_at_the_end_of_the_turn(
        self, interim, mock_model_client
    ):
        publish = interim.publishers_dict["out"].publish

        def end_the_turn(*_, done=True, **__):
            # the turn ends once its interim text is out
            if not done:
                self._end_of_speech(interim, b"quiet")
                interim.utterances.put(None)

        publish.side_effect = end_the_turn
        self._pause(interim, b"aaa")
        interim._transcribe_utterances()

        mock_model_client.inference.assert_called_once()
        published = [
            (c.args, c.kwargs.get("done", True)) for c in publish.call_args_list
        ]
        assert published == [(("text",), False), (("text",), True)]
        assert publish.call_args.kwargs["stamp"] is interim.get_ros_time.return_value

    def test_no_text_is_published_at_a_pause_after_which_the_user_went_on(
        self, interim
    ):
        self._pause(interim, b"one")
        interim._SpeechToText__process_vad_output(VADStatus.RESUME)
        self._transcribe(interim)

        interim.publishers_dict["out"].publish.assert_not_called()

    def test_a_turn_yet_to_be_judged_has_no_interim_text(self, interim):
        interim._undecided = 8
        self._pause(interim, b"aaa")
        self._transcribe(interim)

        interim.publishers_dict["out"].publish.assert_not_called()

    def test_an_empty_text_is_not_published_at_a_pause(
        self, interim, mock_model_client
    ):
        mock_model_client.inference.side_effect = lambda _: {"output": ""}
        self._pause(interim, b"aaa")
        self._transcribe(interim)

        interim.publishers_dict["out"].publish.assert_not_called()

    def test_a_string_output_gets_only_the_whole_text(self, stt):
        stt.config.interim_transcripts = True
        self._pause(stt, b"aaa")
        self._transcribe(stt)
        stt.publishers_dict["out"].publish.assert_not_called()

        self._end_of_speech(stt, b"quiet")
        self._transcribe(stt)
        stt.publishers_dict["out"].publish.assert_called_once()

    def test_without_interim_transcripts_nothing_is_published_at_a_pause(self, interim):
        interim.config.interim_transcripts = False
        self._pause(interim, b"aaa")
        self._transcribe(interim)

        interim.publishers_dict["out"].publish.assert_not_called()

    @pytest.fixture
    def recognizing(self, interim):
        """The listener with a speaker recognizer that hears ana in every voice"""
        interim.speaker_recognizer = MagicMock(return_value="ana")
        return interim

    def test_a_transcript_carries_the_name_of_its_speaker(self, recognizing):
        self._end_of_speech(recognizing, np.full(512, 3, dtype=np.int16).tobytes())
        self._transcribe(recognizing)

        speech, turn = recognizing.speaker_recognizer.call_args.args
        np.testing.assert_array_equal(speech, np.full(512, 3, dtype=np.float32))
        assert turn == 8
        recognizing.publishers_dict["out"].publish.assert_called_once_with(
            "text",
            turn_id=8,
            stamp=recognizing.get_ros_time.return_value,
            speaker="ana",
        )

    def test_the_text_at_a_pause_carries_the_name_of_its_speaker(self, recognizing):
        self._pause(recognizing, b"aaaa")
        self._transcribe(recognizing)

        recognizing.publishers_dict["out"].publish.assert_called_once_with(
            "text", done=False, turn_id=8, speaker="ana"
        )

    def test_a_turn_that_ends_at_a_pause_keeps_the_name_it_got_there(self, recognizing):
        self._pause(recognizing, b"aaaa")
        self._end_of_speech(recognizing, b"quiet!")
        self._transcribe(recognizing)

        recognizing.speaker_recognizer.assert_called_once()
        publish = recognizing.publishers_dict["out"].publish
        assert publish.call_args.kwargs["speaker"] == "ana"

    def test_the_speaker_is_recognized_while_the_speech_is_transcribed(
        self, recognizing, mock_model_client
    ):
        recognizing_now, transcribing_now = threading.Event(), threading.Event()

        def recognize(*_):
            recognizing_now.set()
            assert transcribing_now.wait(timeout=2)
            return "ana"

        def transcribe(_):
            transcribing_now.set()
            assert recognizing_now.wait(timeout=2)
            return {"output": "text"}

        recognizing.speaker_recognizer.side_effect = recognize
        mock_model_client.inference.side_effect = transcribe
        self._end_of_speech(recognizing, b"aaaa")
        self._transcribe(recognizing)

        publish = recognizing.publishers_dict["out"].publish
        assert publish.call_args.kwargs["speaker"] == "ana"

    def test_activation_loads_the_recognizer_with_the_people_to_recognize(self, stt):
        stt.config.enable_speaker_recognition = True
        stt.config.speakers = {"ana": "ana.wav"}
        stt.config.device_speaker = "cuda"
        stt.create_publisher = MagicMock()
        stt.create_subscription = MagicMock()
        voice = MagicMock()

        with (
            patch.object(ModelComponent, "custom_on_activate"),
            patch.dict(sys.modules, {"agents.utils.voice": voice}),
            patch("agents.components.speechtotext.load_model") as load_model,
            patch("agents.components.speechtotext.threading"),
        ):
            stt.custom_on_activate()

        load_model.assert_any_call("speaker_embedding", stt.config.speaker_model_path)
        voice.SpeakerRecognizer.assert_called_once_with(
            model_path=load_model.return_value,
            speakers={"ana": "ana.wav"},
            speakers_file=None,
            threshold=stt.config.speaker_threshold,
            sample_rate=16000,
            ncpu=1,
            device="cuda",
        )
        assert stt.speaker_recognizer is voice.SpeakerRecognizer.return_value

    def test_activation_loads_no_recognizer_unless_enabled(self, stt):
        stt.create_publisher = MagicMock()
        stt.create_subscription = MagicMock()
        voice = MagicMock()

        with (
            patch.object(ModelComponent, "custom_on_activate"),
            patch.dict(sys.modules, {"agents.utils.voice": voice}),
            patch("agents.components.speechtotext.load_model"),
            patch("agents.components.speechtotext.threading"),
        ):
            stt.custom_on_activate()

        voice.SpeakerRecognizer.assert_not_called()
        assert stt.speaker_recognizer is None

    @pytest.fixture
    def gating(self, recognizing):
        """The recognizing listener set to ignore the speakers it does not know"""
        recognizing.config.ignore_unknown_speakers = True
        return recognizing

    def test_what_an_unknown_voice_says_is_not_sent(self, gating):
        gating.speaker_recognizer.return_value = ""
        self._pause(gating, b"aaaa")
        self._transcribe(gating)
        self._end_of_speech(gating, b"quiet!")
        self._transcribe(gating)

        gating.publishers_dict["out"].publish.assert_not_called()

    def test_what_a_known_voice_says_is_sent(self, gating):
        self._end_of_speech(gating, b"aaaa")
        self._transcribe(gating)

        publish = gating.publishers_dict["out"].publish
        assert publish.call_args.kwargs["speaker"] == "ana"

    def test_without_speaker_recognition_nobody_is_ignored(self, interim):
        interim.config.ignore_unknown_speakers = True
        self._end_of_speech(interim, b"aaaa")
        self._transcribe(interim)

        interim.publishers_dict["out"].publish.assert_called_once()

    def test_unless_they_are_ignored_an_unknown_voice_is_answered(self, recognizing):
        recognizing.speaker_recognizer.return_value = ""
        self._end_of_speech(recognizing, b"aaaa")
        self._transcribe(recognizing)

        publish = recognizing.publishers_dict["out"].publish
        assert publish.call_args.kwargs["speaker"] == ""

    def test_the_speaker_of_the_last_turn_is_enrolled_under_a_name(self, recognizing):
        recognizing.speaker_recognizer.enroll.return_value = 2

        done, message = recognizing.enroll_speaker.__wrapped__(recognizing, "ana")

        recognizing.speaker_recognizer.enroll.assert_called_once_with("ana")
        assert done and message == "Enrolled ana from 2 turn(s) of their speech"

    def test_nobody_is_enrolled_when_nobody_has_spoken(self, recognizing):
        recognizing.speaker_recognizer.enroll.return_value = 0

        done, message = recognizing.enroll_speaker.__wrapped__(recognizing, "ana")

        assert not done and "Nobody has spoken" in message

    def test_a_person_is_forgotten_by_name(self, recognizing):
        recognizing.speaker_recognizer.forget.side_effect = lambda name: name == "ana"

        assert recognizing.forget_speaker.__wrapped__(recognizing, "ana") == (
            True,
            "Forgot ana",
        )
        done, message = recognizing.forget_speaker.__wrapped__(recognizing, "ben")
        assert not done and message == "Nobody is enrolled as ben"

    def test_without_speaker_recognition_nobody_is_enrolled_or_forgotten(self, stt):
        for action in (stt.enroll_speaker, stt.forget_speaker):
            done, message = action.__wrapped__(stt, "ana")
            assert not done and "not enabled" in message


class TestSTTTurnDetection:
    """What the listener does with the turn model's answer at a pause"""

    @pytest.fixture
    def stt(self, rclpy_init, mock_model_client):
        audio = Topic(name="audio", msg_type="Audio")
        text = Topic(name="text", msg_type="String")
        comp = SpeechToText(
            inputs=[audio],
            outputs=[text],
            model_client=mock_model_client,
            config=SpeechToTextConfig(enable_vad=True, enable_turn_detection=True),
            trigger=audio,
            component_name="test_stt_turn_detection",
        )
        mock_component_internals(comp)
        comp.speech_buffer = deque([np.full(512, 3, dtype=np.int16).tobytes()])
        comp.utterances = queue.Queue()
        comp.paused_speech = None
        comp.turn_detector = MagicMock(return_value=True)
        comp.vad_iterator = MagicMock(paused=True, turn_over=False)
        return comp

    def test_activation_loads_the_model_and_sets_the_longer_silence(self, stt):
        stt.create_publisher = MagicMock()
        stt.create_subscription = MagicMock()
        voice = MagicMock()

        with (
            patch.object(ModelComponent, "custom_on_activate"),
            patch.dict(sys.modules, {"agents.utils.voice": voice}),
            patch("agents.components.speechtotext.load_model") as load_model,
            patch("agents.components.speechtotext.threading"),
        ):
            stt.custom_on_activate()

        assert voice.VADIterator.call_args.kwargs["max_silence_duration_ms"] == 3000
        load_model.assert_any_call("smart_turn", stt.config.turn_model_path)
        voice.TurnDetector.assert_called_once_with(load_model.return_value)
        assert stt.turn_detector is voice.TurnDetector.return_value

    def test_the_model_is_asked_about_the_speech_up_to_the_pause(self, stt):
        stt._SpeechToText__process_vad_output(VADStatus.PAUSE)

        (speech,) = stt.turn_detector.call_args.args
        np.testing.assert_array_equal(speech, np.full(512, 3, dtype=np.float32))
        assert stt.vad_iterator.turn_over is True

    def test_a_turn_the_model_takes_as_unfinished_is_left_to_the_silence(self, stt):
        stt.turn_detector.return_value = False

        stt._SpeechToText__process_vad_output(VADStatus.PAUSE)

        assert stt.vad_iterator.turn_over is False

    def test_the_answer_is_dropped_if_the_user_went_on_meanwhile(self, stt):
        stt.vad_iterator.paused = False

        stt._SpeechToText__process_vad_output(VADStatus.PAUSE)

        assert stt.vad_iterator.turn_over is False


class TestSTTStartOfSpeech:
    """The signal that the user started speaking"""

    @pytest.fixture
    def stt(self, rclpy_init, mock_model_client):
        audio = Topic(name="audio", msg_type="Audio")
        comp = SpeechToText(
            inputs=[audio],
            outputs=[Topic(name="text", msg_type="String")],
            model_client=mock_model_client,
            config=SpeechToTextConfig(enable_vad=True),
            trigger=audio,
            component_name="test_stt_start_of_speech",
        )
        mock_component_internals(comp)
        comp.get_ros_time = MagicMock(return_value=Time(sec=5))
        comp.vad_iterator = MagicMock()
        comp._signals = MagicMock()
        comp._turn = 7
        return comp

    @staticmethod
    def _signals_sent(stt):
        """The voice signals the listener sent, as (kind, turn)."""
        return [c.args for c in stt._signals.publish.call_args_list]

    def test_the_start_of_speech_is_signalled_with_its_turn(self, stt):
        stt._SpeechToText__process_vad_output(VADStatus.START)

        assert self._signals_sent(stt) == [(VoiceSignal.USER_STARTED, 8)]

    def test_the_end_of_a_turn_is_signalled_with_its_turn(self, stt):
        stt.speech_buffer = deque([b"speech"], maxlen=10)
        stt.utterances = queue.Queue()
        stt.paused_speech = None
        stt._SpeechToText__process_vad_output(VADStatus.START)
        stt._SpeechToText__process_vad_output(VADStatus.ONGOING)
        stt._SpeechToText__process_vad_output(VADStatus.END)

        assert self._signals_sent(stt) == [
            (VoiceSignal.USER_STARTED, 8),
            (VoiceSignal.TURN_ENDED, 8),
        ]

    def test_a_pause_in_a_turn_does_not_end_it(self, stt):
        stt.speech_buffer = deque([b"speech"], maxlen=10)
        stt.utterances = queue.Queue()
        stt.turn_detector = None
        stt._SpeechToText__process_vad_output(VADStatus.START)
        stt._SpeechToText__process_vad_output(VADStatus.PAUSE)
        stt._SpeechToText__process_vad_output(VADStatus.RESUME)

        assert self._signals_sent(stt) == [(VoiceSignal.USER_STARTED, 8)]

    def test_speech_without_the_wake_phrase_is_not_a_turn(self, stt):
        stt.config.enable_wakeword = True
        stt.wake_word = MagicMock()
        stt.wake_word_triggered = False
        stt.speech_buffer = deque(maxlen=10)
        stt._SpeechToText__process_vad_output(VADStatus.START)
        stt._SpeechToText__process_vad_output(VADStatus.END)

        assert self._signals_sent(stt) == []

    def test_speech_before_the_reply_starts_interrupts_at_once(self, stt):
        stt.speech_buffer = deque([b"speech"], maxlen=10)
        stt.utterances = queue.Queue()
        stt.paused_speech = None
        stt._SpeechToText__process_vad_output(VADStatus.END)
        stt._SpeechToText__process_vad_output(VADStatus.START)

        assert self._signals_sent(stt) == [
            (VoiceSignal.TURN_ENDED, 7),
            (VoiceSignal.USER_STARTED, 8),
            (VoiceSignal.INTERRUPTED, 8),
        ]
        assert not stt._undecided

    def test_speech_while_the_reply_is_spoken_is_judged_before_it_interrupts(self, stt):
        stt._voice_signal_callback(VoiceSignal.convert(VoiceSignal.AGENT_STARTED))
        stt._SpeechToText__process_vad_output(VADStatus.START)

        assert self._signals_sent(stt) == [(VoiceSignal.USER_STARTED, 8)]
        assert stt._undecided == 8

    def test_the_voice_activity_detection_is_told_while_the_agent_speaks(self, stt):
        stt._voice_signal_callback(VoiceSignal.convert(VoiceSignal.AGENT_STARTED))
        assert stt.vad_iterator.agent_speaking is True

        stt._voice_signal_callback(VoiceSignal.convert(VoiceSignal.AGENT_STOPPED))
        assert stt.vad_iterator.agent_speaking is False

    def test_speech_after_the_reply_is_not_judged(self, stt):
        stt._voice_signal_callback(VoiceSignal.convert(VoiceSignal.AGENT_STARTED))
        stt._voice_signal_callback(VoiceSignal.convert(VoiceSignal.AGENT_STOPPED))
        stt._SpeechToText__process_vad_output(VADStatus.START)

        assert self._signals_sent(stt) == [(VoiceSignal.USER_STARTED, 8)]
        assert not stt._undecided

    def test_with_a_wake_word_speech_interrupts_at_once(self, stt):
        stt.config.enable_wakeword = True
        stt._voice_signal_callback(VoiceSignal.convert(VoiceSignal.AGENT_STARTED))
        stt._signal_user_started()

        assert self._signals_sent(stt) == [
            (VoiceSignal.USER_STARTED, 7),
            (VoiceSignal.INTERRUPTED, 7),
        ]

    def test_the_audio_before_the_start_of_speech_is_kept(self, stt):
        stt.vad_iterator = MagicMock()
        stt.speech_buffer = deque(maxlen=10)
        stt.lead_buffer = deque(maxlen=2)
        stt.queue = queue.Queue()

        def hear(sample, status=None, speaking=False):
            stt.vad_iterator.return_value = status
            stt.vad_iterator.triggered = speaking
            block = bytes([sample]) * (2 * stt.config._block_size)
            with patch.dict(sys.modules, {"pyaudio": MagicMock()}):
                stt._SpeechToText__stream_callback(
                    block, stt.config._block_size, None, 0
                )
            return block

        quiet = [hear(sample) for sample in (1, 2, 3)]
        start = hear(4, VADStatus.START, speaking=True)
        speech = hear(5, speaking=True)

        # the last blocks from before the start come first
        assert list(stt.speech_buffer) == [*quiet[1:], start, speech]
        # and are not given to the next speech as well
        assert not stt.lead_buffer

    def test_the_length_of_the_audio_kept_follows_the_setting(self, stt):
        stt.config.speech_pad_ms = 100
        stt.create_publisher = MagicMock()
        stt.create_subscription = MagicMock()

        with (
            patch.object(ModelComponent, "custom_on_activate"),
            patch.dict(sys.modules, {"agents.utils.voice": MagicMock()}),
            patch("agents.components.speechtotext.load_model"),
            patch("agents.components.speechtotext.threading"),
        ):
            stt.custom_on_activate()

        # 100 ms in blocks of 32 ms, rounded up
        assert stt.lead_buffer.maxlen == 4

    def test_the_voice_activity_detection_is_muted_by_the_setting(self, stt):
        stt.config.mute_while_agent_speaks = True
        stt.create_publisher = MagicMock()
        stt.create_subscription = MagicMock()
        voice = MagicMock()

        with (
            patch.object(ModelComponent, "custom_on_activate"),
            patch.dict(sys.modules, {"agents.utils.voice": voice}),
            patch("agents.components.speechtotext.load_model"),
            patch("agents.components.speechtotext.threading"),
        ):
            stt.custom_on_activate()

        assert voice.VADIterator.call_args.kwargs["mute_while_agent_speaks"] is True

    def test_with_a_wake_word_the_phrase_starts_the_turn(self, stt):
        stt.config.enable_wakeword = True
        stt.vad_iterator = MagicMock(return_value=None)
        stt.wake_word = MagicMock()
        stt.wake_word_triggered = False
        stt.speech_buffer = deque(maxlen=10)
        stt.queue = queue.Queue()
        block = bytes(2 * stt.config._block_size)

        def hear(phrase):
            stt.wake_word.process.return_value = phrase
            with patch.dict(sys.modules, {"pyaudio": MagicMock()}):
                stt._SpeechToText__stream_callback(
                    block, stt.config._block_size, None, 0
                )

        # speech that is not for the robot
        stt._SpeechToText__process_vad_output(VADStatus.START)
        hear(None)
        assert self._signals_sent(stt) == []

        hear("hey robot")
        hear(None)
        assert self._signals_sent(stt) == [(VoiceSignal.USER_STARTED, 8)]


class TestSTTSpeechOverAReply:
    """Whether what the user says while a reply is spoken interrupts it"""

    @pytest.fixture
    def stt(self, rclpy_init, mock_model_client):
        audio = Topic(name="audio", msg_type="Audio")
        comp = SpeechToText(
            inputs=[audio],
            outputs=[Topic(name="text", msg_type="String")],
            model_client=mock_model_client,
            config=SpeechToTextConfig(enable_vad=True),
            trigger=audio,
            component_name="test_stt_speech_over_a_reply",
        )
        mock_component_internals(comp)
        comp.get_ros_time = MagicMock(return_value=Time(sec=5))
        comp.speech_buffer = deque(maxlen=10)
        comp.lead_buffer = deque(maxlen=2)
        comp.utterances = queue.Queue()
        comp.queue = queue.Queue()
        comp.paused_speech = None
        comp.turn_detector = None
        comp.vad_iterator = MagicMock(current_sample=0, speech_end=0, triggered=True)
        comp._signals = MagicMock()
        comp._turn = 7
        # the reply to the last turn is being spoken
        comp._voice_signal_callback(VoiceSignal.convert(VoiceSignal.AGENT_STARTED))
        return comp

    @staticmethod
    def _signals_sent(stt):
        """The voice signals the listener sent, as (kind, turn)."""
        return [c.args for c in stt._signals.publish.call_args_list]

    @staticmethod
    def _hear(stt, status=None, speech_ms=0):
        """A block of audio arrives, with this much speech heard so far"""
        stt.vad_iterator.return_value = status
        stt.vad_iterator.speech_end = speech_ms * stt.config._sample_rate // 1000
        block = bytes(2 * stt.config._block_size)
        with patch.dict(sys.modules, {"pyaudio": MagicMock()}):
            stt._SpeechToText__stream_callback(block, stt.config._block_size, None, 0)
        if status:
            stt._SpeechToText__process_vad_output(status)

    @staticmethod
    def _transcribe(stt, mock_model_client, words):
        """The speech that ended is transcribed as these words"""
        mock_model_client.inference.side_effect = lambda _: {"output": words}
        stt.utterances.put(None)
        stt._transcribe_utterances()

    def test_a_non_interrupting_phrase_is_dismissed_and_not_published(
        self, stt, mock_model_client
    ):
        self._hear(stt, VADStatus.START)
        self._hear(stt, VADStatus.END, speech_ms=400)
        self._transcribe(stt, mock_model_client, "Yeah.")

        assert self._signals_sent(stt) == [
            (VoiceSignal.USER_STARTED, 8),
            (VoiceSignal.TURN_ENDED, 8),
            (VoiceSignal.TURN_CANCELLED, 8),
        ]
        stt.publishers_dict["out"].publish.assert_not_called()

    def test_a_turn_made_up_only_of_such_phrases_is_dismissed(
        self, stt, mock_model_client
    ):
        self._hear(stt, VADStatus.START)
        self._hear(stt, VADStatus.END, speech_ms=600)
        self._transcribe(stt, mock_model_client, "Yeah, okay. Got it")

        assert self._signals_sent(stt) == [
            (VoiceSignal.USER_STARTED, 8),
            (VoiceSignal.TURN_ENDED, 8),
            (VoiceSignal.TURN_CANCELLED, 8),
        ]
        stt.publishers_dict["out"].publish.assert_not_called()

    def test_such_a_phrase_among_other_words_interrupts(self, stt, mock_model_client):
        self._hear(stt, VADStatus.START)
        self._hear(stt, VADStatus.END, speech_ms=600)
        self._transcribe(stt, mock_model_client, "Okay, stop.")

        assert self._signals_sent(stt)[-1] == (VoiceSignal.INTERRUPTED, 8)
        stt.publishers_dict["out"].publish.assert_called_once()

    def test_a_word_that_starts_with_such_a_phrase_interrupts(
        self, stt, mock_model_client
    ):
        self._hear(stt, VADStatus.START)
        self._hear(stt, VADStatus.END, speech_ms=400)
        self._transcribe(stt, mock_model_client, "Yesterday.")

        assert self._signals_sent(stt)[-1] == (VoiceSignal.INTERRUPTED, 8)
        stt.publishers_dict["out"].publish.assert_called_once()

    def test_nothing_is_dismissed_without_such_phrases(self, stt, mock_model_client):
        stt.config.non_interrupting_phrases = []
        self._hear(stt, VADStatus.START)
        self._hear(stt, VADStatus.END, speech_ms=400)
        self._transcribe(stt, mock_model_client, "Yeah.")

        assert self._signals_sent(stt)[-1] == (VoiceSignal.INTERRUPTED, 8)
        stt.publishers_dict["out"].publish.assert_called_once()

    def test_an_unknown_voice_is_dismissed_when_unknown_speakers_are_ignored(
        self, stt, mock_model_client
    ):
        stt.config.ignore_unknown_speakers = True
        stt.speaker_recognizer = MagicMock(return_value="")
        self._hear(stt, VADStatus.START)
        self._hear(stt, VADStatus.END, speech_ms=400)
        self._transcribe(stt, mock_model_client, "Stop.")

        assert self._signals_sent(stt) == [
            (VoiceSignal.USER_STARTED, 8),
            (VoiceSignal.TURN_ENDED, 8),
            (VoiceSignal.TURN_CANCELLED, 8),
        ]
        stt.publishers_dict["out"].publish.assert_not_called()

    def test_a_known_voice_interrupts_when_unknown_speakers_are_ignored(
        self, stt, mock_model_client
    ):
        stt.config.ignore_unknown_speakers = True
        stt.speaker_recognizer = MagicMock(return_value="ana")
        self._hear(stt, VADStatus.START)
        self._hear(stt, VADStatus.END, speech_ms=400)
        self._transcribe(stt, mock_model_client, "Stop.")

        assert self._signals_sent(stt)[-1] == (VoiceSignal.INTERRUPTED, 8)
        stt.publishers_dict["out"].publish.assert_called_once_with(
            "Stop.", turn_id=8, stamp=stt.get_ros_time.return_value, speaker="ana"
        )

    def test_other_words_interrupt_and_are_published(self, stt, mock_model_client):
        self._hear(stt, VADStatus.START)
        self._hear(stt, VADStatus.END, speech_ms=400)
        self._transcribe(stt, mock_model_client, "Stop.")

        assert self._signals_sent(stt) == [
            (VoiceSignal.USER_STARTED, 8),
            (VoiceSignal.TURN_ENDED, 8),
            (VoiceSignal.INTERRUPTED, 8),
        ]
        stt.publishers_dict["out"].publish.assert_called_once_with(
            "Stop.", turn_id=8, stamp=stt.get_ros_time.return_value, speaker=""
        )

    def test_the_phrase_said_when_no_reply_was_spoken_is_published(
        self, stt, mock_model_client
    ):
        # the last reply stopped and nothing speaks a reply to the next turn
        stt._voice_signal_callback(VoiceSignal.convert(VoiceSignal.AGENT_STOPPED))
        self._hear(stt, VADStatus.START)
        self._hear(stt, VADStatus.END, speech_ms=900)
        self._transcribe(stt, mock_model_client, "Should I go on?")
        stt.publishers_dict["out"].publish.reset_mock()
        stt.utterances = queue.Queue()

        self._hear(stt, VADStatus.START)
        self._hear(stt, VADStatus.END, speech_ms=400)
        self._transcribe(stt, mock_model_client, "Yes.")

        stt.publishers_dict["out"].publish.assert_called_once_with(
            "Yes.", turn_id=9, stamp=stt.get_ros_time.return_value, speaker=""
        )

    def test_the_phrase_said_after_the_reply_is_published(self, stt, mock_model_client):
        stt._voice_signal_callback(VoiceSignal.convert(VoiceSignal.AGENT_STOPPED))
        self._hear(stt, VADStatus.START)
        self._hear(stt, VADStatus.END, speech_ms=400)
        self._transcribe(stt, mock_model_client, "Yeah.")

        assert self._signals_sent(stt) == [
            (VoiceSignal.USER_STARTED, 8),
            (VoiceSignal.TURN_ENDED, 8),
        ]
        stt.publishers_dict["out"].publish.assert_called_once()

    def test_long_speech_interrupts_without_waiting_for_its_words(
        self, stt, mock_model_client
    ):
        self._hear(stt, VADStatus.START)
        self._hear(stt, speech_ms=stt.config.interrupt_after_ms)
        assert self._signals_sent(stt) == [(VoiceSignal.USER_STARTED, 8)]

        self._hear(stt, speech_ms=stt.config.interrupt_after_ms + 32)
        interrupted = [(VoiceSignal.USER_STARTED, 8), (VoiceSignal.INTERRUPTED, 8)]
        assert self._signals_sent(stt) == interrupted

        # and is not judged again, by its length or by its words
        self._hear(stt, VADStatus.END, speech_ms=2000)
        self._transcribe(stt, mock_model_client, "Yeah.")
        assert self._signals_sent(stt) == [*interrupted, (VoiceSignal.TURN_ENDED, 8)]
        stt.publishers_dict["out"].publish.assert_called_once()

    @pytest.fixture
    def gating(self, stt):
        """The listener ignoring unknown speakers, hearing a voice it does not
        know, with the checks of the voice it has started"""
        stt.config.ignore_unknown_speakers = True
        stt.speaker_recognizer = MagicMock(return_value="")
        stt.checks, thread = [], threading.Thread

        def started(*args, **kwargs):
            # the checks are the daemon threads, the others transcribe
            stt.checks += [thread(*args, **kwargs)] if kwargs.get("daemon") else []
            return stt.checks[-1] if kwargs.get("daemon") else thread(*args, **kwargs)

        with patch("agents.components.speechtotext.threading.Thread", started):
            yield stt

    @staticmethod
    def _checked(stt):
        """Wait for the checks started to be over. Gives how many there were"""
        for check in stt.checks:
            check.join(timeout=2)
        return len(stt.checks)

    def test_long_speech_in_a_known_voice_interrupts(self, gating):
        gating.speaker_recognizer.return_value = "ana"
        self._hear(gating, VADStatus.START)
        self._hear(gating, speech_ms=1032)

        assert self._checked(gating) == 1
        speech, turn = gating.speaker_recognizer.call_args.args
        assert (len(speech), speech.dtype, turn) == (512, np.float32, 8)
        assert self._signals_sent(gating) == [
            (VoiceSignal.USER_STARTED, 8),
            (VoiceSignal.INTERRUPTED, 8),
        ]

    def test_long_speech_in_an_unknown_voice_holds_the_reply_for_two_seconds(
        self, gating, mock_model_client
    ):
        self._hear(gating, VADStatus.START)
        self._hear(gating, speech_ms=1032)
        self._hear(gating, speech_ms=1500)
        assert self._checked(gating) == 1
        assert self._signals_sent(gating) == [(VoiceSignal.USER_STARTED, 8)]

        # checked once more after two seconds of speech, then the reply goes on
        self._hear(gating, speech_ms=2032)
        self._hear(gating, speech_ms=3000)
        assert self._checked(gating) == 2
        assert self._signals_sent(gating)[-1] == (VoiceSignal.TURN_CANCELLED, 8)

        self._hear(gating, VADStatus.END, speech_ms=3000)
        self._transcribe(gating, mock_model_client, "Stop that.")
        assert VoiceSignal.INTERRUPTED not in dict(self._signals_sent(gating))
        gating.publishers_dict["out"].publish.assert_not_called()

    def test_a_voice_known_only_after_two_seconds_interrupts(self, gating):
        self._hear(gating, VADStatus.START)
        self._hear(gating, speech_ms=1032)
        assert self._checked(gating) == 1
        gating.speaker_recognizer.return_value = "ana"
        self._hear(gating, speech_ms=2032)

        assert self._checked(gating) == 2
        assert self._signals_sent(gating) == [
            (VoiceSignal.USER_STARTED, 8),
            (VoiceSignal.INTERRUPTED, 8),
        ]

    def test_a_voice_known_only_at_the_end_of_the_turn_interrupts_then(
        self, gating, mock_model_client
    ):
        self._hear(gating, VADStatus.START)
        self._hear(gating, speech_ms=1032)
        self._hear(gating, speech_ms=2032)
        assert self._checked(gating) == 2
        gating.speaker_recognizer.return_value = "ana"
        self._hear(gating, VADStatus.END, speech_ms=3000)
        self._transcribe(gating, mock_model_client, "Stop that.")

        assert self._signals_sent(gating) == [
            (VoiceSignal.USER_STARTED, 8),
            (VoiceSignal.TURN_CANCELLED, 8),
            (VoiceSignal.TURN_ENDED, 8),
            (VoiceSignal.INTERRUPTED, 8),
        ]
        gating.publishers_dict["out"].publish.assert_called_once()

    @pytest.fixture
    def awaited(self, gating):
        """The listener ignoring unknown speakers, with the reply to the last
        turn awaited and not yet spoken"""
        gating._voice_signal_callback(VoiceSignal.convert(VoiceSignal.AGENT_STOPPED))
        gating._replying = True
        return gating

    def test_an_unknown_voice_does_not_interrupt_a_reply_that_is_awaited(
        self, awaited, mock_model_client
    ):
        self._hear(awaited, VADStatus.START)
        assert self._signals_sent(awaited) == [(VoiceSignal.USER_STARTED, 8)]

        self._hear(awaited, VADStatus.END, speech_ms=400)
        self._transcribe(awaited, mock_model_client, "Stop.")
        assert self._signals_sent(awaited) == [
            (VoiceSignal.USER_STARTED, 8),
            (VoiceSignal.TURN_ENDED, 8),
            (VoiceSignal.TURN_CANCELLED, 8),
        ]
        awaited.publishers_dict["out"].publish.assert_not_called()

    def test_a_known_voice_interrupts_a_reply_that_is_awaited_whatever_it_says(
        self, awaited, mock_model_client
    ):
        awaited.speaker_recognizer.return_value = "ana"
        self._hear(awaited, VADStatus.START)
        self._hear(awaited, VADStatus.END, speech_ms=400)
        self._transcribe(awaited, mock_model_client, "Yes.")

        assert self._signals_sent(awaited) == [
            (VoiceSignal.USER_STARTED, 8),
            (VoiceSignal.TURN_ENDED, 8),
            (VoiceSignal.INTERRUPTED, 8),
        ]
        awaited.publishers_dict["out"].publish.assert_called_once_with(
            "Yes.", turn_id=8, stamp=awaited.get_ros_time.return_value, speaker="ana"
        )

    def test_long_speech_in_a_known_voice_interrupts_a_reply_that_is_awaited(
        self, awaited
    ):
        awaited.speaker_recognizer.return_value = "ana"
        self._hear(awaited, VADStatus.START)
        self._hear(awaited, speech_ms=1032)

        assert self._checked(awaited) == 1
        assert self._signals_sent(awaited) == [
            (VoiceSignal.USER_STARTED, 8),
            (VoiceSignal.INTERRUPTED, 8),
        ]

    def test_a_known_voice_is_answered_after_an_unknown_one_was_ignored(
        self, gating, mock_model_client
    ):
        # nothing is spoken or awaited when a voice that is not known speaks
        gating._voice_signal_callback(VoiceSignal.convert(VoiceSignal.AGENT_STOPPED))
        self._hear(gating, VADStatus.START)
        self._hear(gating, VADStatus.END, speech_ms=900)
        self._transcribe(gating, mock_model_client, "Is it on?")
        gating.publishers_dict["out"].publish.assert_not_called()
        gating.utterances = queue.Queue()

        gating.speaker_recognizer.return_value = "ana"
        self._hear(gating, VADStatus.START)
        self._hear(gating, VADStatus.END, speech_ms=400)
        self._transcribe(gating, mock_model_client, "Yes.")
        gating.publishers_dict["out"].publish.assert_called_once_with(
            "Yes.", turn_id=9, stamp=gating.get_ros_time.return_value, speaker="ana"
        )

    def test_the_wake_phrase_interrupts_a_reply_that_is_awaited_at_once(self, awaited):
        awaited.config.enable_wakeword = True
        awaited._signal_user_started()

        assert self._signals_sent(awaited) == [
            (VoiceSignal.USER_STARTED, 7),
            (VoiceSignal.INTERRUPTED, 7),
        ]

    def test_a_known_voice_interrupts_a_reply_that_is_awaited_at_its_first_pause(
        self, awaited, mock_model_client
    ):
        awaited.speaker_recognizer.return_value = "ana"
        self._hear(awaited, VADStatus.START)
        self._hear(awaited, VADStatus.PAUSE, speech_ms=400)
        self._transcribe(awaited, mock_model_client, "Stop.")

        assert self._signals_sent(awaited) == [
            (VoiceSignal.USER_STARTED, 8),
            (VoiceSignal.INTERRUPTED, 8),
        ]

    def test_an_unknown_voice_is_not_judged_at_a_pause(
        self, awaited, mock_model_client
    ):
        self._hear(awaited, VADStatus.START)
        self._hear(awaited, VADStatus.PAUSE, speech_ms=400)
        self._transcribe(awaited, mock_model_client, "Stop.")

        assert self._signals_sent(awaited) == [(VoiceSignal.USER_STARTED, 8)]

    def test_a_reply_is_awaited_after_a_turn_cut_the_one_before_at_its_end(
        self, gating, mock_model_client
    ):
        # a short turn in a known voice stops the reply when it ends
        gating.speaker_recognizer.return_value = "ana"
        self._hear(gating, VADStatus.START)
        self._hear(gating, VADStatus.END, speech_ms=400)
        self._transcribe(gating, mock_model_client, "Wait.")
        gating._voice_signal_callback(
            VoiceSignal.convert(VoiceSignal.AGENT_STOPPED, turn_id=7)
        )
        gating.utterances = queue.Queue()

        # a voice that is not known then does not hold its reply back for good
        gating.speaker_recognizer.return_value = ""
        self._hear(gating, VADStatus.START)
        self._hear(gating, VADStatus.END, speech_ms=400)
        self._transcribe(gating, mock_model_client, "Is it on?")

        assert self._signals_sent(gating)[3:] == [
            (VoiceSignal.USER_STARTED, 9),
            (VoiceSignal.TURN_ENDED, 9),
            (VoiceSignal.TURN_CANCELLED, 9),
        ]

    def test_a_reply_spoken_to_its_end_leaves_none_awaited(self, stt):
        self._hear(stt, VADStatus.START)
        stt._voice_signal_callback(
            VoiceSignal.convert(VoiceSignal.AGENT_STOPPED, turn_id=7, complete=True)
        )

        assert not stt._replying

    def test_the_length_of_speech_is_counted_from_its_start(self, stt):
        stt.vad_iterator.current_sample = 5 * stt.config._sample_rate
        self._hear(stt, VADStatus.START, speech_ms=5000)
        self._hear(stt, speech_ms=5900)

        assert self._signals_sent(stt) == [(VoiceSignal.USER_STARTED, 8)]


class TestSTTTurns:
    """The ids given to the user's turns"""

    @pytest.fixture
    def stt(self, rclpy_init, mock_model_client):
        audio = Topic(name="audio", msg_type="Audio")
        text = Topic(name="text", msg_type="StreamingString")
        comp = SpeechToText(
            inputs=[audio],
            outputs=[text],
            model_client=mock_model_client,
            config=SpeechToTextConfig(),
            trigger=audio,
            component_name="test_stt_turns",
        )
        mock_component_internals(comp)
        return comp

    def test_a_streaming_string_output_is_handled(self, stt):
        stt._validate_output_topics()

    def test_turn_ids_go_on_from_the_clock(self, stt):
        with patch.object(ModelComponent, "custom_on_activate"):
            stt.custom_on_activate()

        assert abs(stt._turn - time.time()) < 5

    def test_audio_from_a_topic_is_a_turn_of_its_own(self, stt, mock_model_client):
        mock_model_client.inference.side_effect = lambda _: {"output": "text"}
        audio = MagicMock()
        audio.get_output.return_value = b"audio_bytes"
        stt.trig_callbacks = {"audio": audio}
        stt._turn = 7

        trigger = Topic(name="audio", msg_type="Audio")
        stt._execution_step(topic=trigger)
        stt._execution_step(topic=trigger)

        published = stt.publishers_dict["out"].publish.call_args_list
        assert [c.kwargs["turn_id"] for c in published] == [8, 9]
        assert published[0].kwargs["stamp"] is None


class TestSTTDeactivation:
    def test_deactivation_does_not_wait_for_a_sound(
        self, rclpy_init, mock_model_client
    ):
        audio = Topic(name="audio", msg_type="Audio")
        stt = SpeechToText(
            inputs=[audio],
            outputs=[Topic(name="text", msg_type="String")],
            model_client=mock_model_client,
            config=SpeechToTextConfig(enable_vad=True),
            trigger=audio,
            component_name="test_stt_deactivation",
        )
        mock_component_internals(stt)
        stt.event = threading.Event()
        stt.queue = queue.Queue()
        stt.utterances = queue.Queue()
        stt._signals = signals = MagicMock()

        # a device that reports when the listening thread has opened it
        opened = threading.Event()
        pyaudio = MagicMock()
        pyaudio.PyAudio.return_value.open.side_effect = lambda **_: (
            opened.set() or MagicMock()
        )
        with patch.dict(sys.modules, {"pyaudio": pyaudio}):
            stt.listening_thread = threading.Thread(
                target=stt._process_audio, daemon=True
            )
            stt.transcription_thread = threading.Thread(
                target=stt._transcribe_utterances, daemon=True
            )
            stt.listening_thread.start()
            stt.transcription_thread.start()
            assert opened.wait(timeout=2)

            # nobody speaks, so the VAD reports nothing
            with patch.object(ModelComponent, "custom_on_deactivate"):
                deactivation = threading.Thread(
                    target=stt.custom_on_deactivate, daemon=True
                )
                deactivation.start()
                deactivation.join(timeout=2)

        assert not deactivation.is_alive()
        assert not stt.listening_thread.is_alive()
        assert not stt.transcription_thread.is_alive()
        signals.close.assert_called_once_with()
        assert stt._signals is None


class TestSTTStream:
    """Audio that comes as a stream on the input topic, such as from the web UI"""

    @staticmethod
    def _listener(mock_model_client, name, **config):
        audio = Topic(name="audio", msg_type="Audio")
        comp = SpeechToText(
            inputs=[audio],
            outputs=[Topic(name="text", msg_type="String")],
            model_client=mock_model_client,
            config=SpeechToTextConfig(enable_vad=True, **config),
            trigger=audio,
            component_name=name,
        )
        mock_component_internals(comp)
        comp._signals = MagicMock()
        comp._hear_block = MagicMock()
        return comp

    @pytest.fixture
    def stt(self, rclpy_init, mock_model_client):
        return self._listener(
            mock_model_client, "test_stt_stream", listen_on_device=False
        )

    @staticmethod
    def _hear(stt, data, **fields):
        fields = {"sample_rate": 16000, "stream": True, "done": False, **fields}
        stt._execution_step(
            topic=Topic(name="audio", msg_type="Audio"),
            msg=Audio.convert(data, **fields),
        )

    @staticmethod
    def _blocks(stt):
        return [call.args[0] for call in stt._hear_block.call_args_list]

    def test_the_pieces_of_a_stream_are_heard_one_at_a_time(self, stt):
        # triggers of the component never run at the same time, so the pieces of a
        # burst are heard in the order they came
        assert isinstance(stt.callback_group, MutuallyExclusiveCallbackGroup)

    def test_a_stream_is_cut_into_the_blocks_of_the_device(self, stt):
        size = 2 * stt.config._block_size
        sound = np.arange(1100, dtype=np.int16).tobytes()

        self._hear(stt, sound[:1400])
        assert self._blocks(stt) == [sound[:size]]
        self._hear(stt, sound[1400:])
        assert self._blocks(stt) == [sound[:size], sound[size : 2 * size]]
        # the rest waits for the next piece
        assert stt._frames == sound[2 * size :]

    def test_the_end_of_a_stream_drops_what_is_left(self, stt):
        self._hear(stt, bytes(200), done=True)

        stt._hear_block.assert_not_called()
        assert stt._frames == b""

    def test_a_stream_is_not_heard_before_the_listener_is_up(self, stt):
        stt._signals = None
        self._hear(stt, bytes(2 * stt.config._block_size))

        stt._hear_block.assert_not_called()

    def test_a_stream_of_another_rate_is_not_heard(self, stt):
        self._hear(stt, bytes(2 * stt.config._block_size), sample_rate=48000)

        stt._hear_block.assert_not_called()

    def test_a_stream_is_not_heard_while_listening_on_the_device(
        self, rclpy_init, mock_model_client
    ):
        stt = self._listener(mock_model_client, "test_stt_stream_device")
        self._hear(stt, bytes(2 * stt.config._block_size))

        stt._hear_block.assert_not_called()

    def test_no_device_is_opened_for_a_stream(self, stt):
        stt.event = threading.Event()
        stt.queue = queue.Queue()
        pyaudio = MagicMock()
        with patch.dict(sys.modules, {"pyaudio": pyaudio}):
            listening = threading.Thread(target=stt._process_audio, daemon=True)
            listening.start()
            time.sleep(0.1)
            assert listening.is_alive()
            stt.event.set()
            stt.queue.put(None)
            listening.join(timeout=2)

        assert not listening.is_alive()
        pyaudio.PyAudio.assert_not_called()


class TestVADIterator:
    """Start and end of speech from the probabilities the model gives."""

    @pytest.fixture(autouse=True)
    def _needs_onnxruntime(self):
        # importing agents.utils.voice pulls in onnxruntime (VAD) at module level
        pytest.importorskip("onnxruntime")

    @staticmethod
    def _iterator(
        probabilities,
        min_silence_duration_ms=100,
        pause_duration_ms=200,
        max_silence_duration_ms=None,
    ):
        """A VADIterator on a model that gives these probabilities, one a block"""
        from agents.utils import voice

        state = np.zeros((2, 1, 128), dtype=np.float32)
        with patch.object(voice.ort, "InferenceSession") as session:
            session.return_value.run.side_effect = [
                (np.array([[probability]], dtype=np.float32), state)
                for probability in probabilities
            ]
            return voice.VADIterator(
                "silero_vad.onnx",
                min_silence_duration_ms=min_silence_duration_ms,
                pause_duration_ms=pause_duration_ms,
                max_silence_duration_ms=max_silence_duration_ms,
            )

    @staticmethod
    def _statuses(vad, blocks):
        """What the iterator gives for that many blocks of 32 ms"""
        return [vad(np.zeros(512, dtype=np.float32)) for _ in range(blocks)]

    def test_speech_starts_at_its_first_block(self):
        vad = self._iterator([0.1, 0.6, 0.9])

        assert self._statuses(vad, 3) == [None, VADStatus.START, None]
        assert vad.triggered

    def test_speech_ends_after_the_silence_since_its_last_block(self):
        # 100 ms of silence are over with the fourth quiet block of 32 ms
        vad = self._iterator([0.9, 0.1, 0.1, 0.1, 0.1])

        assert self._statuses(vad, 5) == [
            VADStatus.START,
            VADStatus.ONGOING,
            VADStatus.ONGOING,
            VADStatus.ONGOING,
            VADStatus.END,
        ]
        assert not vad.triggered

    def test_speech_in_the_silence_starts_the_count_again(self):
        vad = self._iterator([0.9, 0.1, 0.1, 0.9, 0.1, 0.1, 0.1, 0.1])

        assert self._statuses(vad, 8) == [
            VADStatus.START,
            VADStatus.ONGOING,
            VADStatus.ONGOING,
            None,
            VADStatus.ONGOING,
            VADStatus.ONGOING,
            VADStatus.ONGOING,
            VADStatus.END,
        ]

    def test_a_block_that_is_neither_speech_nor_silence_does_not_end_it(self):
        vad = self._iterator([0.9, 0.4, 0.4, 0.4, 0.4, 0.4, 0.1])

        assert self._statuses(vad, 6) == [VADStatus.START, None, None, None, None, None]
        # the silence is still counted from the last block of speech
        assert self._statuses(vad, 1) == [VADStatus.END]

    def test_a_pause_is_reported_once_before_the_end(self):
        # 64 ms of silence are over with the second quiet block of 32 ms
        vad = self._iterator([0.9, 0.1, 0.1, 0.1, 0.1], pause_duration_ms=64)

        assert self._statuses(vad, 5) == [
            VADStatus.START,
            VADStatus.ONGOING,
            VADStatus.PAUSE,
            VADStatus.ONGOING,
            VADStatus.END,
        ]

    def test_speech_after_a_pause_resumes_it(self):
        vad = self._iterator([0.9, 0.1, 0.1, 0.9, 0.9, 0.1, 0.1], pause_duration_ms=64)

        assert self._statuses(vad, 7) == [
            VADStatus.START,
            VADStatus.ONGOING,
            VADStatus.PAUSE,
            VADStatus.RESUME,
            None,
            VADStatus.ONGOING,
            VADStatus.PAUSE,
        ]
        assert vad.triggered

    def test_speech_ends_at_the_longer_silence_until_the_turn_is_over(self):
        vad = self._iterator(
            [0.9, 0.1, 0.1, 0.1, 0.1],
            min_silence_duration_ms=64,
            pause_duration_ms=32,
            max_silence_duration_ms=1000,
        )

        # the shorter silence passes without an end
        assert self._statuses(vad, 4) == [
            VADStatus.START,
            VADStatus.PAUSE,
            VADStatus.ONGOING,
            VADStatus.ONGOING,
        ]
        vad.turn_over = True
        assert self._statuses(vad, 1) == [VADStatus.END]
        assert not vad.turn_over

    def test_speech_after_a_pause_takes_back_that_the_turn_is_over(self):
        vad = self._iterator(
            [0.9, 0.1, 0.9, 0.1, 0.1, 0.1],
            min_silence_duration_ms=64,
            pause_duration_ms=32,
            max_silence_duration_ms=1000,
        )
        assert self._statuses(vad, 2) == [VADStatus.START, VADStatus.PAUSE]
        vad.turn_over = True

        assert self._statuses(vad, 4) == [
            VADStatus.RESUME,
            VADStatus.PAUSE,
            VADStatus.ONGOING,
            VADStatus.ONGOING,
        ]

    @staticmethod
    def _hear(vad, levels):
        """What the iterator gives for blocks of 32 ms at these levels"""
        return [vad(np.full(512, level, dtype=np.float32)) for level in levels]

    def test_the_agents_own_voice_does_not_start_a_speech(self):
        vad = self._iterator([0.9] * 40)
        vad.agent_speaking = True

        assert self._hear(vad, [1000] * 40) == [None] * 40
        assert not vad.triggered

    def test_speech_3_db_louder_than_the_agents_own_voice_starts(self):
        vad = self._iterator([0.9] * 33)
        vad.agent_speaking = True
        self._hear(vad, [1000] * 32)

        assert self._hear(vad, [1500]) == [VADStatus.START]

    def test_speech_less_than_3_db_louder_counts_as_the_agents_own_voice(self):
        vad = self._iterator([0.9] * 34)
        vad.agent_speaking = True
        self._hear(vad, [1000] * 32)

        # and the next block has to be louder than it
        assert self._hear(vad, [1300, 1500]) == [None, None]

    def test_no_speech_starts_in_the_first_second_the_agent_speaks(self):
        vad = self._iterator([0.1] * 31 + [0.9])
        vad.agent_speaking = True

        assert self._hear(vad, [0] * 31 + [1000]) == [None] * 32

    def test_speech_starts_at_once_when_the_agent_does_not_hear_itself(self):
        vad = self._iterator([0.1] * 32 + [0.9])
        vad.agent_speaking = True

        assert self._hear(vad, [0] * 32 + [100]) == [None] * 32 + [VADStatus.START]

    def test_the_agents_own_voice_is_forgotten_after_15_seconds_of_its_speech(self):
        vad = self._iterator([0.9] * 32 + [0.1] * 468 + [0.9])
        vad.agent_speaking = True
        self._hear(vad, [1000] * 32 + [0] * 468)

        assert self._hear(vad, [500]) == [VADStatus.START]

    def test_nothing_starts_a_speech_while_the_agent_speaks_when_muted(self):
        vad = self._iterator([0.1] * 32 + [0.9] * 2)
        vad.mute_while_agent_speaks = vad.agent_speaking = True
        assert self._hear(vad, [0] * 32 + [1000]) == [None] * 33

        vad.agent_speaking = False
        assert self._hear(vad, [1000]) == [VADStatus.START]

    def test_what_the_user_says_after_they_started_needs_no_level(self):
        vad = self._iterator([0.9] * 34)
        vad.agent_speaking = True
        self._hear(vad, [1000] * 32 + [1500])

        assert self._hear(vad, [100]) == [None]
        assert vad.speech_end == vad.current_sample

    def test_the_model_gets_each_block_with_the_samples_before_it(self):
        vad = self._iterator([0.1, 0.1])
        first = np.arange(512, dtype=np.float32)
        second = np.arange(512, 1024, dtype=np.float32)

        vad(first)
        vad(second)

        blocks = [made.args[1]["input"] for made in vad.model.run.call_args_list]
        assert [block.shape for block in blocks] == [(1, 576), (1, 576)]
        assert not blocks[0][0, :64].any()
        np.testing.assert_allclose(blocks[0][0, 64:], first / 32768)
        np.testing.assert_allclose(blocks[1][0, :64], first[-64:] / 32768)
        np.testing.assert_allclose(blocks[1][0, 64:], second / 32768)


class TestTurnDetector:
    """Whether the turn is over, from the probability the model gives."""

    @pytest.fixture(autouse=True)
    def _needs_onnxruntime(self):
        # importing agents.utils.voice pulls in onnxruntime (VAD) at module level
        pytest.importorskip("onnxruntime")

    @staticmethod
    def _detector(probability):
        """A TurnDetector on a model that gives this probability"""
        from agents.utils import voice

        with patch.object(voice.ort, "InferenceSession") as session:
            session.return_value.run.return_value = [
                np.array([[probability]], dtype=np.float32)
            ]
            return voice.TurnDetector("smart_turn.onnx")

    def test_the_turn_is_over_above_half(self):
        speech = np.zeros(16000, dtype=np.float32)

        assert self._detector(0.9)(speech)
        assert not self._detector(0.1)(speech)

    def test_the_model_gets_the_end_of_the_speech_after_silence(self):
        detector = self._detector(0.9)
        tone = 8000 * np.sin(2 * np.pi * 440 * np.arange(2 * 16000) / 16000)

        detector(tone.astype(np.float32))

        features = detector.model.run.call_args.args[1]["input_features"]
        # 80 mel bands for each 10 ms of 8 seconds
        assert features.shape == (1, 80, 800) and features.dtype == np.float32
        # the six seconds before the tone are silence, which is the lowest value
        assert (features[0, :, :590] == features.min()).all()
        assert (features[0, :, 610:].max(axis=0) > features.min()).all()

    def test_longer_speech_is_cut_to_its_last_eight_seconds(self):
        detector = self._detector(0.9)
        speech = np.zeros(10 * 16000, dtype=np.float32)
        # a tone that ends eight seconds before the end of the speech
        speech[: 2 * 16000] = 8000 * np.sin(np.arange(2 * 16000))

        detector(speech)

        features = detector.model.run.call_args.args[1]["input_features"]
        assert features.shape == (1, 80, 800)
        assert (features[0, :, 10:] == features.min()).all()


class TestWakeWordSpotter:
    """Keyword-file building for the sherpa keyword spotter."""

    @pytest.fixture(autouse=True)
    def _needs_onnxruntime(self):
        # importing agents.utils.voice pulls in onnxruntime (VAD) at module level
        pytest.importorskip("onnxruntime")

    @staticmethod
    def _bundle_with_tokens(tmp_path, tokens):
        bundle = tmp_path / "kws-bundle"
        bundle.mkdir()
        (bundle / "bpe.model").touch()
        (bundle / "tokens.txt").write_text(
            "".join(f"{token} {i}\n" for i, token in enumerate(tokens))
        )
        return bundle

    @staticmethod
    def _mock_sentencepiece(pieces_map):
        """Mock sentencepiece whose encode_as_pieces uses a lookup table."""
        spm = MagicMock()
        sp = spm.SentencePieceProcessor.return_value
        sp.encode_as_pieces.side_effect = lambda text: pieces_map.get(text, ["<unk>"])
        return spm

    def test_keywords_file_built_with_casing_fallback(self, tmp_path):
        from agents.utils.voice import WakeWordSpotter

        bundle = self._bundle_with_tokens(tmp_path, ["▁HEY", "▁JARVIS"])
        spm = self._mock_sentencepiece({"HEY JARVIS": ["▁HEY", "▁JARVIS"]})
        with patch.dict(sys.modules, {"sentencepiece": spm}):
            keywords_file = WakeWordSpotter._build_keywords_file(bundle, ["hey jarvis"])
        content = (bundle / "agents_keywords.txt").read_text()
        assert keywords_file.endswith("agents_keywords.txt")
        # uppercase encoding matched the vocab; label must be space-free
        assert content == "▁HEY ▁JARVIS @hey_jarvis\n"

    def test_unencodable_phrase_raises(self, tmp_path):
        from agents.utils.voice import WakeWordSpotter

        bundle = self._bundle_with_tokens(tmp_path, ["▁HEY", "▁JARVIS"])
        spm = self._mock_sentencepiece({})  # nothing encodes into the vocab
        with patch.dict(sys.modules, {"sentencepiece": spm}):
            with pytest.raises(ValueError, match="cannot be encoded"):
                WakeWordSpotter._build_keywords_file(bundle, ["bonjour robot"])

    def test_missing_bpe_model_raises(self, tmp_path):
        from agents.utils.voice import WakeWordSpotter

        bundle = tmp_path / "no-bpe"
        bundle.mkdir()
        (bundle / "tokens.txt").touch()
        with pytest.raises(FileNotFoundError, match="BPE"):
            WakeWordSpotter._build_keywords_file(bundle, ["hey jarvis"])


class TestSpeakerRecognizer:
    """Who is speaking, with the model and the enrolment of sherpa-onnx faked."""

    @pytest.fixture(autouse=True)
    def _needs_onnxruntime(self):
        # importing agents.utils.voice pulls in onnxruntime (VAD) at module level
        pytest.importorskip("onnxruntime")

    @staticmethod
    def _wav(path, value, rate=16000):
        """A recording in which every sample has this value"""
        with wave.open(str(path), "wb") as recording:
            recording.setnchannels(1)
            recording.setsampwidth(2)
            recording.setframerate(rate)
            recording.writeframes(np.full(rate, value, dtype=np.int16).tobytes())
        return str(path)

    @staticmethod
    def _recognizer(speakers, **kwargs):
        """A SpeakerRecognizer on a model that takes the first two samples of a
        voice as its embedding, with the fake sherpa-onnx and the streams it was
        given"""
        from agents.utils.voice import SpeakerRecognizer

        sherpa, streams = MagicMock(), []
        extractor = sherpa.SpeakerEmbeddingExtractor.return_value
        extractor.create_stream.side_effect = lambda: (
            streams.append(MagicMock()) or streams[-1]
        )
        extractor.compute.side_effect = lambda stream: [
            float(sample) for sample in stream.accept_waveform.call_args.args[1][:2]
        ]
        with patch.dict(sys.modules, {"sherpa_onnx": sherpa}):
            return SpeakerRecognizer("model.onnx", speakers, **kwargs), sherpa, streams

    @staticmethod
    def _speech(*first_samples):
        """Speech whose voice the fake model takes as these two numbers"""
        return 32768 * np.array(first_samples, dtype=np.float32)

    @staticmethod
    def _enrolled(sherpa):
        """The people enrolled last, with their voices, and those removed"""
        manager = sherpa.SpeakerEmbeddingManager.return_value
        added = [c.args for c in manager.add.call_args_list]
        removed = [c.args[0] for c in manager.remove.call_args_list]
        manager.reset_mock()
        return added, removed

    def test_people_are_enrolled_from_their_recordings(self, tmp_path):
        speakers = {
            "ana": [
                self._wav(tmp_path / "ana_1.wav", 8192),
                self._wav(tmp_path / "ana_2.wav", 16384, rate=48000),
            ],
            "ben": self._wav(tmp_path / "ben.wav", -16384),
        }
        _, sherpa, streams = self._recognizer(speakers)

        added, _ = self._enrolled(sherpa)
        assert added == [
            ("ana", [[0.25, 0.25], [0.5, 0.5]]),
            ("ben", [[-0.5, -0.5]]),
        ]
        # each recording is given whole, at its own sample rate
        given = [stream.accept_waveform.call_args.args for stream in streams]
        assert [(rate, len(samples)) for rate, samples in given] == [
            (16000, 16000),
            (48000, 48000),
            (16000, 16000),
        ]
        assert all(stream.input_finished.called for stream in streams)

    def test_speech_gets_the_name_of_the_person_its_voice_is_most_like(self):
        recognizer, sherpa, streams = self._recognizer({}, threshold=0.3)
        enrolled = sherpa.SpeakerEmbeddingManager.return_value
        enrolled.search.return_value = "ana"

        assert recognizer(np.full(512, 16384, dtype=np.float32), 1) == "ana"

        # the voice is given at full scale and compared with the threshold
        rate, samples = streams[-1].accept_waveform.call_args.args
        assert rate == 16000 and samples.dtype == np.float32
        enrolled.search.assert_called_once_with([0.5, 0.5], 0.3)

    def test_the_model_is_loaded_for_the_device(self):
        _, sherpa, _ = self._recognizer({}, ncpu=2, device="cuda")

        sherpa.SpeakerEmbeddingExtractorConfig.assert_called_once_with(
            model="model.onnx", num_threads=2, provider="cuda"
        )
        sherpa.SpeakerEmbeddingManager.assert_called_once_with(
            sherpa.SpeakerEmbeddingExtractor.return_value.dim
        )

    def test_without_sherpa_onnx_the_error_says_what_to_install(self):
        from agents.utils.voice import SpeakerRecognizer

        with patch.dict(sys.modules, {"sherpa_onnx": None}):
            with pytest.raises(ImportError, match="pip install sherpa-onnx"):
                SpeakerRecognizer("model.onnx", {})

    def test_the_last_speaker_is_enrolled_from_their_turns_in_the_same_voice(self):
        recognizer, sherpa, _ = self._recognizer({})
        recognizer(self._speech(0.5, 0.125), 1)
        recognizer(self._speech(0.0, 0.5), 2)  # somebody else
        recognizer(self._speech(0.25, 0.0), 3)

        assert recognizer.enroll("ana") == 2
        assert self._enrolled(sherpa) == (
            [("ana", [[0.5, 0.125], [0.25, 0.0]])],
            ["ana"],
        )
        # nobody is enrolled from the turn left until somebody has spoken again
        assert recognizer.enroll("ana") == 0
        recognizer(self._speech(0.0, 0.25), 4)
        assert recognizer.enroll("ben") == 2
        assert self._enrolled(sherpa) == (
            [("ben", [[0.0, 0.5], [0.0, 0.25]])],
            ["ben"],
        )

    def test_more_speech_of_a_turn_replaces_what_was_kept_of_it(self):
        recognizer, sherpa, _ = self._recognizer({})
        recognizer(self._speech(0.5, 0.25), 1)
        recognizer(self._speech(0.5, 0.0), 1)

        assert recognizer.enroll("ana") == 1
        assert self._enrolled(sherpa)[0] == [("ana", [[0.5, 0.0]])]

    def test_the_last_eight_turns_are_kept(self):
        recognizer, _, _ = self._recognizer({})
        for turn in range(1, 12):
            recognizer(self._speech(0.5, 0.0), turn)

        assert recognizer.enroll("ana") == 8

    def test_a_person_already_enrolled_gets_the_voice_added(self, tmp_path):
        speakers = {"ana": self._wav(tmp_path / "ana.wav", 8192)}
        recognizer, sherpa, _ = self._recognizer(speakers)
        self._enrolled(sherpa)
        recognizer(self._speech(0.5, 0.0), 1)

        assert recognizer.enroll("ana") == 1
        assert self._enrolled(sherpa) == (
            [("ana", [[0.25, 0.25], [0.5, 0.0]])],
            ["ana"],
        )

    def test_a_person_forgotten_is_removed(self, tmp_path):
        speakers = {"ana": self._wav(tmp_path / "ana.wav", 8192)}
        recognizer, sherpa, _ = self._recognizer(speakers)
        self._enrolled(sherpa)

        assert recognizer.forget("ana")
        assert self._enrolled(sherpa) == ([], ["ana"])
        assert not recognizer.forget("ana")

    def test_people_enrolled_while_running_are_kept_in_the_file(self, tmp_path):
        speakers = {"ana": self._wav(tmp_path / "ana.wav", 8192)}
        file = tmp_path / "speakers.json"
        recognizer, sherpa, _ = self._recognizer(speakers, speakers_file=str(file))
        assert not file.exists()
        recognizer(self._speech(0.0, 0.5), 1)
        recognizer.enroll("ben")

        # only they are, the people given come from their recordings
        assert json.loads(file.read_text()) == {"ben": [[0.0, 0.5]]}
        _, sherpa, _ = self._recognizer(speakers, speakers_file=str(file))
        assert self._enrolled(sherpa)[0] == [
            ("ana", [[0.25, 0.25]]),
            ("ben", [[0.0, 0.5]]),
        ]

        recognizer.forget("ben")
        assert json.loads(file.read_text()) == {}


class TestLoadModelArchive:
    def test_local_directory_returned_as_is(self, tmp_path):
        from agents.utils.utils import load_model_archive

        bundle = tmp_path / "kws"
        bundle.mkdir()
        assert load_model_archive("wakeword_kws", str(bundle)) == str(bundle)


class TestVoiceSignals:
    """The publisher and subscriber of voice signals that components share"""

    @pytest.fixture
    def node(self):
        node = MagicMock()
        node.get_clock.return_value.now.return_value.to_msg.return_value = Time(sec=5)
        return node

    def test_a_signal_is_published_with_the_time_of_the_node(self, node):
        VoiceSignals(node).publish(
            VoiceSignal.AGENT_STOPPED, 4, complete=False, text="I am on my"
        )

        (signal,) = [c.args[0] for c in node.create_publisher().publish.call_args_list]
        assert (signal.kind, signal.turn_id) == (VoiceSignal.AGENT_STOPPED, 4)
        assert (signal.text, signal.complete) == ("I am on my", False)
        assert signal.header.stamp == Time(sec=5)

    def test_the_signals_are_heard_only_with_a_callback(self, node):
        VoiceSignals(node)
        node.create_subscription.assert_not_called()

        heard = MagicMock()
        VoiceSignals(node, heard)
        assert node.create_subscription.call_args.args[2] is heard
        topics = [c.args[1] for c in node.create_publisher.call_args_list]
        assert topics == [VOICE_SIGNALS_TOPIC] * 2
        assert node.create_subscription.call_args.args[1] == VOICE_SIGNALS_TOPIC

    def test_closing_destroys_what_was_created(self, node):
        VoiceSignals(node).close()
        node.destroy_publisher.assert_called_once_with(node.create_publisher())
        node.destroy_subscription.assert_not_called()

        signals = VoiceSignals(node, MagicMock())
        signals.close()
        node.destroy_subscription.assert_called_once_with(node.create_subscription())


class TestVoiceSignalMessage:
    def test_a_signal_carries_its_kind_and_its_turn(self):
        msg = VoiceSignal.convert(VoiceSignal.USER_STARTED, turn_id=4)
        assert (msg.kind, msg.turn_id) == (VoiceSignal.USER_STARTED, 4)
        assert (msg.text, msg.complete) == ("", False)

    def test_a_reply_that_stopped_says_what_was_spoken(self):
        msg = VoiceSignal.convert(
            VoiceSignal.AGENT_STOPPED, turn_id=4, text="I am on my", complete=False
        )
        assert (msg.text, msg.complete) == ("I am on my", False)

    def test_the_kinds_are_those_of_the_message(self):
        message = VoiceSignal.get_ros_type()
        kinds = [
            "USER_STARTED",
            "TURN_ENDED",
            "TURN_CANCELLED",
            "INTERRUPTED",
            "AGENT_STARTED",
            "AGENT_STOPPED",
        ]
        values = [getattr(VoiceSignal, kind) for kind in kinds]
        assert values == [getattr(message, kind) for kind in kinds]
        assert len(set(values)) == len(kinds) and 0 not in values

    def test_event_conditions_read_the_kind(self):
        topic = Topic(name="voice", msg_type="VoiceSignal")
        condition = topic.msg.kind == VoiceSignal.INTERRUPTED
        assert condition.evaluate({
            "voice": VoiceSignal.convert(VoiceSignal.INTERRUPTED)
        })
        assert not condition.evaluate({
            "voice": VoiceSignal.convert(VoiceSignal.USER_STARTED)
        })

    def test_an_action_takes_the_turn_from_the_signal(self):
        topic = Topic(name="voice", msg_type="VoiceSignal")
        stopped = []

        def stop(turn_id: int):
            stopped.append(turn_id)
            return True, "stopped"

        action = Action(method=stop, kwargs={"turn_id": topic.msg.turn_id})
        action(
            topics={"voice": VoiceSignal.convert(VoiceSignal.INTERRUPTED, turn_id=9)}
        )
        assert stopped == [9]


class TestAudioMessage:
    def test_a_sound_file_is_a_whole_sound(self):
        clip = b"RIFF" + bytes(range(64))
        msg = Audio.convert(clip)
        assert bytes(msg.data) == clip
        assert (msg.stream, msg.done) == (False, True)
        assert (msg.sample_rate, msg.turn_id) == (0, 0)

    def test_a_piece_of_a_stream_carries_its_rate_and_its_turn(self):
        samples = np.arange(512, dtype=np.int16).tobytes()
        msg = Audio.convert(
            samples, sample_rate=16000, stream=True, done=False, turn_id=4
        )
        assert bytes(msg.data) == samples
        assert (msg.stream, msg.done) == (True, False)
        assert (msg.sample_rate, msg.channels, msg.turn_id) == (16000, 1, 4)

    def test_a_topic_of_audio_gets_the_type_of_this_package(self):
        topic = Topic(name="audio", msg_type="Audio")
        assert topic.msg_type is Audio
        assert Audio.get_ros_type().__module__.startswith("automatika_embodied_agents")
