"""Tests for TextToSpeech component — requires rclpy."""

import io
import json
import sys
import threading
import time
import wave

import pytest
from unittest.mock import MagicMock, patch
from rclpy.clock import Clock

from agents.clients import RoboMLWSClient
from agents.config import TextToSpeechConfig
from agents.ros import (
    ModelCall,
    MutuallyExclusiveCallbackGroup,
    StreamingString,
    Topic,
    VoiceSignal,
)
from agents.components.model_component import ModelComponent
from agents.components.texttospeech import TextToSpeech
from tests.conftest import mock_component_internals

# Imported before any test, as a module first imported while a fixture patches
# sys.modules is dropped from it afterwards
import agents.utils.local_tts


class TestTTSConstruction:
    def test_with_model_client(self, rclpy_init, mock_model_client):
        text = Topic(name="text", msg_type="String")
        audio = Topic(name="audio", msg_type="Audio")
        comp = TextToSpeech(
            inputs=[text],
            outputs=[audio],
            model_client=mock_model_client,
            config=TextToSpeechConfig(),
            trigger=text,
            component_name="test_tts",
        )
        assert comp.model_client is mock_model_client

    def test_with_local_model(self, rclpy_init):
        text = Topic(name="text", msg_type="String")
        comp = TextToSpeech(
            inputs=[text],
            config=TextToSpeechConfig(enable_local_model=True, stream=False),
            trigger=text,
            component_name="test_tts_local",
        )
        assert comp.config.enable_local_model is True

    def test_no_client_no_local_raises(self, rclpy_init):
        text = Topic(name="text", msg_type="String")
        with pytest.raises(TypeError):
            TextToSpeech(
                inputs=[text],
                config=TextToSpeechConfig(stream=False),
                trigger=text,
                component_name="test_tts_fail",
            )


class TestTTSCreateInput:
    @pytest.fixture
    def tts(self, rclpy_init, mock_model_client):
        text = Topic(name="text", msg_type="String")
        audio = Topic(name="audio", msg_type="Audio")
        comp = TextToSpeech(
            inputs=[text],
            outputs=[audio],
            model_client=mock_model_client,
            config=TextToSpeechConfig(),
            trigger=text,
            component_name="test_tts_input",
        )
        mock_component_internals(comp)
        return comp

    def test_from_trigger(self, tts):
        trigger = Topic(name="text", msg_type="String")
        mock_cb = MagicMock()
        mock_cb.get_output.return_value = "Hello world"
        tts.trig_callbacks = {"text": mock_cb}

        result = tts._create_input(topic=trigger)
        assert result is not None
        assert result["query"] == "Hello world"

    def test_from_text_kwarg(self, tts):
        result = tts._create_input(text="Direct text")
        assert result is not None
        assert result["query"] == "Direct text"

    def test_warmup_times_a_call_when_the_client_takes_the_text_out_of_its_input(
        self, tts, mock_model_client
    ):
        texts = []

        def inference(inference_input):
            texts.append(inference_input.pop("query"))
            return {"output": b""}

        mock_model_client.inference.side_effect = inference
        tts._warmup()
        assert len(texts) == 2
        assert texts[0] == texts[1]


def _wav(seconds=0.01, rate=24000):
    """A short silent WAV, as a model gives for a reply."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(bytes(2 * int(seconds * rate)))
    return buffer.getvalue()


def _wait_for(condition, timeout=2.0):
    """Wait for something a playback thread does."""
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.005)
    return condition()


class TestTTSPlayback:
    """Playing on a device, with the audio library replaced by a fake."""

    @pytest.fixture
    def pyaudio(self):
        pytest.importorskip("soundfile")
        fake = MagicMock()
        # A mock makes its parts when they are first asked for. The stream is
        # made here, or a test and the playback thread could each make their own
        fake.PyAudio.return_value.open.return_value.write.return_value = None
        with patch.dict(sys.modules, {"pyaudio": fake}):
            yield fake

    @pytest.fixture
    def speaker(self, rclpy_init, mock_model_client, pyaudio):
        text = Topic(name="text", msg_type="String")
        comp = TextToSpeech(
            inputs=[text],
            outputs=[Topic(name="audio", msg_type="Audio")],
            model_client=mock_model_client,
            config=TextToSpeechConfig(play_on_device=True),
            trigger=text,
            component_name="test_tts_playback",
        )
        mock_component_internals(comp)
        comp.create_publisher = MagicMock()
        comp.destroy_publisher = MagicMock()
        comp.create_subscription = MagicMock()
        comp.destroy_subscription = MagicMock()
        comp.get_clock = MagicMock(return_value=Clock())
        with patch.object(ModelComponent, "custom_on_configure"):
            comp.custom_on_configure()
        with patch.object(ModelComponent, "custom_on_activate"):
            comp.custom_on_activate()
        yield comp
        with patch.object(ModelComponent, "custom_on_deactivate"):
            comp.custom_on_deactivate()

    @staticmethod
    def _played(pyaudio):
        """How many blocks of audio were written to the device."""
        return pyaudio.PyAudio.return_value.open.return_value.write.call_count

    @staticmethod
    def _signals(speaker):
        """The voice signals the speaker sent, as (kind, turn, complete)."""
        return [
            (call.args[0].kind, call.args[0].turn_id, call.args[0].complete)
            for call in speaker.create_publisher.return_value.publish.call_args_list
        ]

    @staticmethod
    def _spoken(speaker):
        """The text on the last voice signal the speaker sent."""
        return speaker.create_publisher.return_value.publish.call_args.args[0].text

    @staticmethod
    def _receive(speaker, text, turn_id, **streaming):
        """A text of a turn arrives on the trigger topic of the speaker."""
        topic = Topic(name="text", msg_type="StreamingString")
        callback = topic.msg_type.callback(topic)
        callback.callback(StreamingString.convert(text, turn_id=turn_id, **streaming))
        speaker.trig_callbacks = {"text": callback}
        speaker._execution_step(topic=topic, msg=callback.msg)

    @staticmethod
    def _interrupt(speaker, turn_id):
        """The listener signals that the user interrupts with a turn."""
        speaker._voice_signal_callback(
            VoiceSignal.convert(VoiceSignal.INTERRUPTED, turn_id=turn_id)
        )

    @staticmethod
    def _hear(speaker, kind, turn_id):
        """A voice signal of the listener about a turn arrives."""
        speaker._voice_signal_callback(VoiceSignal.convert(kind, turn_id=turn_id))

    @staticmethod
    def _restart(speaker):
        """The speaker is deactivated and activated again."""
        with patch.object(ModelComponent, "custom_on_deactivate"):
            speaker.custom_on_deactivate()
        with patch.object(ModelComponent, "custom_on_activate"):
            speaker.custom_on_activate()

    def test_the_device_stays_open_between_replies(self, speaker, pyaudio):
        assert speaker.config.thread_shutdown_timeout is None
        speaker._play(_wav(), speaker._stops)
        assert _wait_for(lambda: self._played(pyaudio) == 1)
        time.sleep(0.05)
        speaker._play(_wav(), speaker._stops)
        assert _wait_for(lambda: self._played(pyaudio) == 2)
        assert speaker._playback_thread.is_alive()
        assert pyaudio.PyAudio.call_count == 1
        assert pyaudio.PyAudio.return_value.open.call_count == 1

    def test_the_device_is_released_after_the_time_set_without_audio(
        self, speaker, pyaudio
    ):
        speaker.config.thread_shutdown_timeout = 0.05
        speaker._play(_wav(), speaker._stops)
        assert _wait_for(lambda: not speaker._playback_thread.is_alive())
        pyaudio.PyAudio.return_value.terminate.assert_called_once()
        speaker._play(_wav(), speaker._stops)
        assert _wait_for(lambda: self._played(pyaudio) == 2)
        assert pyaudio.PyAudio.call_count == 2

    def test_stopping_drops_the_audio_made_so_far_and_keeps_the_device(
        self, speaker, pyaudio
    ):
        device_is_free = threading.Event()
        stream = pyaudio.PyAudio.return_value.open.return_value
        stream.write.side_effect = lambda _: device_is_free.wait(2)
        speaker._play(_wav(seconds=1.0), speaker._stops)  # several blocks
        speaker._play(_wav(), speaker._stops)
        assert _wait_for(lambda: self._played(pyaudio) == 1)
        # returns while the device is still busy with the first block
        assert speaker.stop_playback.__wrapped__(speaker)[0]
        device_is_free.set()
        speaker._play(_wav(), speaker._stops)
        assert _wait_for(lambda: self._played(pyaudio) == 2)
        time.sleep(0.05)
        assert self._played(pyaudio) == 2
        assert speaker._playback_thread.is_alive()
        # the stream was replaced, which drops what the device had not played
        stream.close.assert_called_once()
        assert pyaudio.PyAudio.return_value.open.call_count == 2
        pyaudio.PyAudio.return_value.terminate.assert_not_called()

    def test_audio_still_being_made_for_a_stopped_text_is_not_played(
        self, speaker, pyaudio, mock_model_client
    ):
        def answer():
            yield _wav()
            assert _wait_for(lambda: self._played(pyaudio) == 1)
            speaker.stop_playback.__wrapped__(speaker)
            yield _wav()

        mock_model_client.inference.return_value = {"output": answer()}
        speaker._execution_step(text="A long answer.")
        assert _wait_for(lambda: speaker._stops == 1)
        mock_model_client.inference.return_value = {"output": iter([_wav()])}
        speaker._execution_step(text="Another one.")
        assert _wait_for(lambda: self._played(pyaudio) == 2)
        time.sleep(0.05)
        assert self._played(pyaudio) == 2

    def test_texts_are_spoken_in_the_order_they_arrive(
        self, speaker, pyaudio, mock_model_client
    ):
        audio = {"A long first sentence.": _wav(0.02), "Short.": _wav(0.01)}

        def inference(inference_input):
            if inference_input["query"] == "A long first sentence.":
                time.sleep(0.05)  # takes longer to turn into audio
            return {"output": audio[inference_input["query"]]}

        mock_model_client.inference.side_effect = inference
        # triggers of the component never run at the same time
        assert isinstance(speaker.callback_group, MutuallyExclusiveCallbackGroup)
        first = threading.Thread(
            target=speaker._execution_step, kwargs={"text": "A long first sentence."}
        )
        first.start()
        time.sleep(0.01)
        speaker._execution_step(text="Short.")
        first.join()
        assert _wait_for(lambda: self._played(pyaudio) == 2)
        stream = pyaudio.PyAudio.return_value.open.return_value
        frames = [len(call.args[0]) // 4 for call in stream.write.call_args_list]
        assert frames == [480, 240]

    def test_stopping_drops_the_texts_waiting_to_be_spoken(
        self, speaker, pyaudio, mock_model_client
    ):
        being_made, finish = threading.Event(), threading.Event()

        def inference(_):
            being_made.set()
            finish.wait(2)
            return {"output": _wav()}

        mock_model_client.inference.side_effect = inference
        for text in ("One.", "Two.", "Three."):
            speaker._execution_step(text=text)
        assert being_made.wait(2)
        speaker.stop_playback.__wrapped__(speaker)
        finish.set()
        speaker._execution_step(text="Four.")
        assert _wait_for(lambda: self._played(pyaudio) == 1)
        time.sleep(0.05)
        assert self._played(pyaudio) == 1
        spoken = [
            call.args[0]["query"] for call in mock_model_client.inference.call_args_list
        ]
        assert spoken == ["One.", "Four."]

    def test_a_text_of_a_stopped_turn_that_arrives_late_is_not_spoken(
        self, speaker, pyaudio, mock_model_client
    ):
        mock_model_client.inference.side_effect = lambda _: {"output": _wav()}
        self._receive(speaker, "First sentence.", turn_id=7)
        assert _wait_for(lambda: self._played(pyaudio) == 1)
        speaker.stop_playback.__wrapped__(speaker)
        self._receive(speaker, "Second sentence.", turn_id=7)
        self._receive(speaker, "A new answer.", turn_id=8)
        assert _wait_for(lambda: self._played(pyaudio) == 2)
        time.sleep(0.05)
        assert self._played(pyaudio) == 2
        spoken = [
            call.args[0]["query"] for call in mock_model_client.inference.call_args_list
        ]
        assert spoken == ["First sentence.", "A new answer."]

    def test_an_interim_text_is_not_spoken(self, speaker, pyaudio, mock_model_client):
        mock_model_client.inference.side_effect = lambda _: {"output": _wav()}
        # the listener sends the words so far at a pause, then the whole turn
        self._receive(speaker, "What time", turn_id=7, done=False)
        self._receive(speaker, "What time is it?", turn_id=7)
        assert _wait_for(lambda: self._played(pyaudio) == 1)
        time.sleep(0.05)
        assert self._played(pyaudio) == 1
        spoken = [
            call.args[0]["query"] for call in mock_model_client.inference.call_args_list
        ]
        assert spoken == ["What time is it?"]

    def test_an_interruption_stops_the_reply(self, speaker, pyaudio, mock_model_client):
        mock_model_client.inference.side_effect = lambda _: {"output": _wav()}
        self._receive(speaker, "One.", turn_id=7, stream=True, done=False)
        assert _wait_for(lambda: self._played(pyaudio) == 1)
        self._interrupt(speaker, 8)
        assert self._signals(speaker)[-1] == (VoiceSignal.AGENT_STOPPED, 7, False)
        # the voice signals reach the speaker's own callback
        heard = speaker.create_subscription.call_args.args[2]
        assert heard == speaker._voice_signal_callback

    def test_a_reply_that_arrives_after_its_interruption_is_not_spoken(
        self, speaker, pyaudio, mock_model_client
    ):
        mock_model_client.inference.side_effect = lambda _: {"output": _wav()}
        # the user went on speaking before the reply to turn 7 arrived
        self._interrupt(speaker, 8)
        # and a stop wired in a recipe does not bring that reply back
        speaker.stop_playback.__wrapped__(speaker)
        self._receive(speaker, "A reply to the first part.", turn_id=7)
        self._receive(speaker, "A reply to all of it.", turn_id=8)
        assert _wait_for(lambda: self._played(pyaudio) == 1)
        time.sleep(0.05)
        assert self._played(pyaudio) == 1
        spoken = [
            call.args[0]["query"] for call in mock_model_client.inference.call_args_list
        ]
        assert spoken == ["A reply to all of it."]

    def test_a_reply_waits_while_the_user_speaks_over_it(
        self, speaker, pyaudio, mock_model_client
    ):
        # a reply of several blocks, the device busy with the first
        mock_model_client.inference.side_effect = lambda _: {
            "output": _wav(seconds=1.0)
        }
        device_is_free = threading.Event()
        stream = pyaudio.PyAudio.return_value.open.return_value
        stream.write.side_effect = lambda _: device_is_free.wait(2)
        self._receive(speaker, "One.", turn_id=7)
        assert _wait_for(lambda: self._played(pyaudio) == 1)
        self._hear(speaker, VoiceSignal.USER_STARTED, 8)
        device_is_free.set()
        time.sleep(0.05)
        assert self._played(pyaudio) == 1
        # their speech is dismissed and the reply goes on to its end
        self._hear(speaker, VoiceSignal.TURN_CANCELLED, 8)
        assert _wait_for(lambda: len(self._signals(speaker)) == 2)
        assert self._played(pyaudio) > 1
        assert self._signals(speaker) == [
            (VoiceSignal.AGENT_STARTED, 7, False),
            (VoiceSignal.AGENT_STOPPED, 7, True),
        ]

    def test_a_reply_that_waits_is_dropped_when_the_user_interrupts(
        self, speaker, pyaudio, mock_model_client
    ):
        mock_model_client.inference.side_effect = lambda _: {
            "output": _wav(seconds=1.0)
        }
        device_is_free = threading.Event()
        stream = pyaudio.PyAudio.return_value.open.return_value
        stream.write.side_effect = lambda _: device_is_free.wait(2)
        self._receive(speaker, "One.", turn_id=7)
        assert _wait_for(lambda: self._played(pyaudio) == 1)
        self._hear(speaker, VoiceSignal.USER_STARTED, 8)
        device_is_free.set()
        # the reply waits before its next block
        time.sleep(0.05)
        self._hear(speaker, VoiceSignal.INTERRUPTED, 8)
        assert self._signals(speaker)[-1] == (VoiceSignal.AGENT_STOPPED, 7, False)
        assert _wait_for(lambda: pyaudio.PyAudio.return_value.open.call_count == 2)
        assert self._played(pyaudio) == 1

    def test_a_reply_does_not_start_while_the_user_speaks(
        self, speaker, pyaudio, mock_model_client
    ):
        mock_model_client.inference.side_effect = lambda _: {"output": _wav()}
        self._hear(speaker, VoiceSignal.USER_STARTED, 8)
        self._receive(speaker, "A reply.", turn_id=7)
        # its audio is ready to be played
        assert _wait_for(lambda: pyaudio.PyAudio.return_value.open.call_count == 1)
        time.sleep(0.05)
        assert self._played(pyaudio) == 0
        assert self._signals(speaker) == []
        self._hear(speaker, VoiceSignal.TURN_CANCELLED, 8)
        assert _wait_for(lambda: self._played(pyaudio) == 1)
        assert self._signals(speaker)[0] == (VoiceSignal.AGENT_STARTED, 7, False)

    def test_the_reply_to_the_turn_the_user_speaks_does_not_wait(
        self, speaker, pyaudio, mock_model_client
    ):
        mock_model_client.inference.side_effect = lambda _: {"output": _wav()}
        self._hear(speaker, VoiceSignal.USER_STARTED, 8)
        self._receive(speaker, "A reply.", turn_id=8)
        assert _wait_for(lambda: self._played(pyaudio) == 1)
        # nor does a text that belongs to no turn
        speaker._execution_step(text="The battery is low.")
        assert _wait_for(lambda: self._played(pyaudio) == 2)

    def test_deactivating_ends_a_reply_that_waits(
        self, speaker, pyaudio, mock_model_client
    ):
        mock_model_client.inference.side_effect = lambda _: {"output": _wav()}
        self._hear(speaker, VoiceSignal.USER_STARTED, 8)
        self._receive(speaker, "A reply.", turn_id=7)
        assert _wait_for(lambda: pyaudio.PyAudio.return_value.open.call_count == 1)
        with patch.object(ModelComponent, "custom_on_deactivate"):
            speaker.custom_on_deactivate()
        assert _wait_for(lambda: not speaker._playback_thread.is_alive())
        assert self._played(pyaudio) == 0

    def test_deactivating_releases_the_device(self, speaker, pyaudio):
        speaker._play(_wav(), speaker._stops)
        assert _wait_for(lambda: self._played(pyaudio) == 1)
        with patch.object(ModelComponent, "custom_on_deactivate"):
            speaker.custom_on_deactivate()
        assert _wait_for(lambda: not speaker._playback_thread.is_alive())
        pyaudio.PyAudio.return_value.terminate.assert_called_once()

    def test_deactivating_while_audio_is_played_opens_no_new_stream(
        self, speaker, pyaudio
    ):
        device_is_free = threading.Event()
        stream = pyaudio.PyAudio.return_value.open.return_value
        stream.write.side_effect = lambda _: device_is_free.wait(2)
        speaker._play(_wav(seconds=1.0), speaker._stops)  # several blocks
        assert _wait_for(lambda: self._played(pyaudio) == 1)
        with patch.object(ModelComponent, "custom_on_deactivate"):
            speaker.custom_on_deactivate()
        device_is_free.set()
        assert _wait_for(lambda: not speaker._playback_thread.is_alive())
        assert pyaudio.PyAudio.return_value.open.call_count == 1

    def test_a_text_is_spoken_after_a_restart_before_any_text(
        self, speaker, pyaudio, mock_model_client
    ):
        mock_model_client.inference.side_effect = lambda _: {"output": _wav()}
        self._restart(speaker)
        speaker._execution_step(text="Hello.")
        assert _wait_for(lambda: self._played(pyaudio) == 1)

    def test_a_text_is_spoken_after_a_restart_in_the_middle_of_a_reply(
        self, speaker, pyaudio, mock_model_client
    ):
        being_made, finish = threading.Event(), threading.Event()

        def inference(inference_input):
            if inference_input["query"] == "Before the restart.":
                being_made.set()
                finish.wait(2)
            return {"output": _wav()}

        mock_model_client.inference.side_effect = inference
        speaker._execution_step(text="Before the restart.")
        assert being_made.wait(2)
        self._restart(speaker)
        speaker._execution_step(text="After the restart.")
        finish.set()
        assert _wait_for(lambda: self._played(pyaudio) == 1)
        time.sleep(0.05)
        assert self._played(pyaudio) == 1

    def test_a_reply_signals_its_start_and_its_end(self, speaker, mock_model_client):
        mock_model_client.inference.side_effect = lambda _: {"output": _wav()}
        self._receive(speaker, "Hello.", turn_id=7)
        assert _wait_for(lambda: len(self._signals(speaker)) == 2)
        assert self._signals(speaker) == [
            (VoiceSignal.AGENT_STARTED, 7, False),
            (VoiceSignal.AGENT_STOPPED, 7, True),
        ]

    def test_a_streamed_reply_signals_one_start_and_one_end(
        self, speaker, pyaudio, mock_model_client
    ):
        mock_model_client.inference.side_effect = lambda _: {"output": _wav()}
        for text in ("One.", "Two.", "Three."):
            self._receive(speaker, text, turn_id=7, stream=True, done=False)
        assert _wait_for(lambda: self._played(pyaudio) == 3)
        assert self._signals(speaker) == [(VoiceSignal.AGENT_STARTED, 7, False)]
        self._receive(speaker, "", turn_id=7, stream=True, done=True)
        assert _wait_for(lambda: len(self._signals(speaker)) == 2)
        assert self._signals(speaker)[-1] == (VoiceSignal.AGENT_STOPPED, 7, True)

    def test_a_stop_signals_the_end_of_an_unfinished_reply(
        self, speaker, pyaudio, mock_model_client
    ):
        mock_model_client.inference.side_effect = lambda _: {"output": _wav()}
        self._receive(speaker, "One.", turn_id=7, stream=True, done=False)
        assert _wait_for(lambda: self._played(pyaudio) == 1)
        speaker.stop_playback.__wrapped__(speaker)
        assert self._signals(speaker)[-1] == (VoiceSignal.AGENT_STOPPED, 7, False)
        # The rest of the stopped reply and another stop signal nothing
        self._receive(speaker, "", turn_id=7, stream=True, done=True)
        speaker.stop_playback.__wrapped__(speaker)
        time.sleep(0.05)
        assert len(self._signals(speaker)) == 2

    def test_a_stop_while_nothing_is_spoken_signals_nothing(self, speaker):
        speaker.stop_playback.__wrapped__(speaker)
        assert self._signals(speaker) == []

    def test_deactivating_signals_the_end_of_an_unfinished_reply(
        self, speaker, pyaudio, mock_model_client
    ):
        mock_model_client.inference.side_effect = lambda _: {"output": _wav()}
        self._receive(speaker, "One.", turn_id=7, stream=True, done=False)
        assert _wait_for(lambda: self._played(pyaudio) == 1)
        with patch.object(ModelComponent, "custom_on_deactivate"):
            speaker.custom_on_deactivate()
        assert self._signals(speaker)[-1] == (VoiceSignal.AGENT_STOPPED, 7, False)
        speaker.destroy_publisher.assert_called_once()

    def test_a_reply_is_spoken_when_the_client_takes_the_text_out_of_its_input(
        self, speaker, pyaudio, mock_model_client
    ):
        def inference(inference_input):
            inference_input.pop("query")
            return {"output": _wav()}

        mock_model_client.inference.side_effect = inference
        self._receive(speaker, "Hello.", turn_id=7)
        assert _wait_for(lambda: len(self._signals(speaker)) == 2)
        assert self._played(pyaudio) == 1
        assert self._spoken(speaker) == "Hello."

    def test_a_reply_spoken_to_its_end_signals_its_whole_text(
        self, speaker, mock_model_client
    ):
        mock_model_client.inference.side_effect = lambda _: {"output": _wav()}
        for text in ("One.", " Two.", " Three."):
            self._receive(speaker, text, turn_id=7, stream=True, done=False)
        self._receive(speaker, "", turn_id=7, stream=True, done=True)
        assert _wait_for(lambda: len(self._signals(speaker)) == 2)
        assert self._spoken(speaker) == "One. Two. Three."

    def test_a_stopped_reply_signals_the_part_that_was_spoken(
        self, speaker, pyaudio, mock_model_client
    ):
        mock_model_client.inference.side_effect = lambda _: {"output": _wav()}
        device_is_free = threading.Event()

        def write(_):
            # The device stays busy with the audio of the second text
            if self._played(pyaudio) == 2:
                device_is_free.wait(2)

        pyaudio.PyAudio.return_value.open.return_value.write.side_effect = write
        for text in ("One.", " Two.", " Three."):
            self._receive(speaker, text, turn_id=7, stream=True, done=False)
        assert _wait_for(lambda: self._played(pyaudio) == 2)
        speaker.stop_playback.__wrapped__(speaker)
        device_is_free.set()
        assert self._spoken(speaker) == "One. Two."

    def test_a_text_spoken_in_several_pieces_of_audio_is_signalled_once(
        self, speaker, mock_model_client
    ):
        mock_model_client.inference.return_value = {"output": iter([_wav(), _wav()])}
        self._receive(speaker, "Hello.", turn_id=7)
        assert _wait_for(lambda: len(self._signals(speaker)) == 2)
        assert self._spoken(speaker) == "Hello."

    def test_audio_streamed_from_a_websocket_server_gets_no_signals(self, speaker):
        speaker.model_client = MagicMock(spec=RoboMLWSClient)
        self._restart(speaker)
        assert speaker._signals is None


class TestTTSStreamOutput:
    """The audio sent to the output topic as a stream, such as to the web UI"""

    @staticmethod
    def _speaker(mock_model_client, name, **config):
        text = Topic(name="text", msg_type="String")
        comp = TextToSpeech(
            inputs=[text],
            outputs=[Topic(name="audio", msg_type="Audio")],
            model_client=mock_model_client,
            config=TextToSpeechConfig(stream_output=True, **config),
            trigger=text,
            component_name=name,
        )
        mock_component_internals(comp)
        comp.publishers_dict = {"audio": MagicMock()}
        comp.create_publisher = MagicMock()
        comp.destroy_publisher = MagicMock()
        comp.create_subscription = MagicMock()
        comp.destroy_subscription = MagicMock()
        comp.get_clock = MagicMock(return_value=Clock())
        with patch.object(ModelComponent, "custom_on_configure"):
            comp.custom_on_configure()
        with patch.object(ModelComponent, "custom_on_activate"):
            comp.custom_on_activate()
        return comp

    @pytest.fixture
    def speaker(self, rclpy_init, mock_model_client):
        pytest.importorskip("soundfile")
        # the device is not to be touched
        with patch.dict(sys.modules, {"pyaudio": None}):
            comp = self._speaker(mock_model_client, "test_tts_stream_output")
            yield comp
            with patch.object(ModelComponent, "custom_on_deactivate"):
                comp.custom_on_deactivate()

    @staticmethod
    def _pieces(speaker):
        """The pieces sent to the output topic, as (samples, fields)."""
        calls = speaker.publishers_dict["audio"].publish.call_args_list
        return [(call.args[0], call.kwargs) for call in calls]

    @staticmethod
    def _signals(speaker):
        """The voice signals the speaker sent, as (kind, turn, complete)."""
        return [
            (call.args[0].kind, call.args[0].turn_id, call.args[0].complete)
            for call in speaker.create_publisher.return_value.publish.call_args_list
        ]

    def test_a_sound_goes_out_as_pieces_of_a_stream(self, speaker):
        speaker._play(_wav(seconds=0.1), speaker._stops, turn=4, text="Hello.")
        speaker._play(None, speaker._stops, turn=4)
        assert _wait_for(lambda: len(self._signals(speaker)) == 2)

        *pieces, end = self._pieces(speaker)
        # 0.1 s at 24 kHz, as 16-bit samples
        assert sum(len(samples) for samples, _ in pieces) == 2 * 2400
        assert all(
            fields
            == {
                "sample_rate": 24000,
                "channels": 1,
                "stream": True,
                "done": False,
                "turn_id": 4,
            }
            for _, fields in pieces
        )
        # the stream ends with the reply
        assert end[0] == b"" and end[1]["done"] and end[1]["turn_id"] == 4
        assert self._signals(speaker) == [
            (VoiceSignal.AGENT_STARTED, 4, False),
            (VoiceSignal.AGENT_STOPPED, 4, True),
        ]

    def test_the_stream_is_sent_at_the_pace_it_is_played(self, speaker):
        started = time.monotonic()
        speaker._play(_wav(seconds=0.5), speaker._stops, turn=4, text="Hello.")
        speaker._play(None, speaker._stops, turn=4)
        assert _wait_for(lambda: len(self._signals(speaker)) == 2)

        # half a second of sound, sent at most 0.1 s ahead of its time
        taken = time.monotonic() - started
        assert 0.35 < taken < 0.9

    def test_a_stop_ends_the_stream(self, speaker):
        speaker._play(_wav(seconds=2.0), speaker._stops, turn=4, text="Hello.")
        assert _wait_for(lambda: len(self._pieces(speaker)) > 2)
        speaker._stop(before=5)
        assert _wait_for(lambda: len(self._signals(speaker)) == 2)
        time.sleep(0.2)

        *pieces, end = self._pieces(speaker)
        assert end[0] == b"" and end[1]["done"]
        # far less than the two seconds was sent
        assert sum(len(samples) for samples, _ in pieces) < 2 * 24000
        assert self._signals(speaker)[-1] == (VoiceSignal.AGENT_STOPPED, 4, False)

    def test_whole_sounds_are_not_published_beside_the_stream(self, speaker):
        speaker._call_inference = MagicMock(return_value={"output": _wav(0.05)})
        speaker._create_input = MagicMock(return_value={"query": "Hello."})
        speaker._execution_step(text="Hello.")
        assert _wait_for(lambda: len(self._signals(speaker)) == 2)

        assert all(fields.get("stream") for _, fields in self._pieces(speaker))

    @pytest.mark.parametrize("pieces", [1, 2])
    def test_a_recorded_call_is_answered_at_the_end_of_its_stream(
        self, speaker, mock_model_client, pieces
    ):
        sound = _wav(0.05)
        mock_model_client.inference.return_value = {
            "output": sound if pieces == 1 else iter([sound] * pieces)
        }
        mock_model_client.model_init_params = {}
        # Publish the model calls, as when a recipe records the component
        speaker._calls_publisher = MagicMock()
        speaker._create_input = MagicMock(return_value={"query": "Hello."})
        speaker._execution_step(text="Hello.")
        published = speaker._calls_publisher.publish.call_args_list
        assert _wait_for(lambda: len(published) == 2)

        request, answer = (call.args[0] for call in published)
        assert (request.kind, answer.kind) == (ModelCall.REQUEST, ModelCall.RESPONSE)
        assert request.call_id == answer.call_id == 1
        assert json.loads(answer.content) == {
            "output": f"<{len(sound) * pieces} bytes>"
        }

    def test_the_setting_is_not_used_when_playing_on_device(
        self, rclpy_init, mock_model_client
    ):
        with patch.dict(sys.modules, {"pyaudio": MagicMock()}):
            comp = self._speaker(
                mock_model_client, "test_tts_stream_device", play_on_device=True
            )
        assert comp._plays and not comp._streams


class TestTTSLocalModel:
    """The wrapper a local TextToSpeech loads for the files of its model"""

    @staticmethod
    def _deployed(model_dir, **config):
        """Gives the wrapper classes after a local model was deployed."""
        text = Topic(name="text", msg_type="String")
        comp = TextToSpeech(
            inputs=[text],
            outputs=[Topic(name="audio", msg_type="Audio")],
            config=TextToSpeechConfig(
                enable_local_model=True, local_model_path=str(model_dir), **config
            ),
            trigger=text,
            component_name="test_tts_local_model",
        )
        with (
            patch("agents.utils.local_tts.LocalTTS") as sherpa,
            patch("agents.utils.local_tts.LocalPhononTTS") as phonon,
        ):
            comp._deploy_local_model()
        return sherpa, phonon

    def test_a_phonon_model_runs_on_ptts(self, rclpy_init, tmp_path):
        for name in ("config.json", "tokenizer.json", "model.q8.gguf"):
            (tmp_path / name).touch()
        sherpa, phonon = self._deployed(
            tmp_path, ncpu_local_model=2, local_model_options={"voice": "Easton"}
        )

        phonon.assert_called_once_with(
            model_path=str(tmp_path),
            device="cuda",
            ncpu=2,
            speaker_id=0,
            stream=True,
            model_options={"voice": "Easton"},
        )
        sherpa.assert_not_called()

    def test_any_other_model_runs_on_sherpa_onnx(self, rclpy_init, tmp_path):
        for name in ("model.onnx", "voices.bin", "tokens.txt"):
            (tmp_path / name).touch()
        sherpa, phonon = self._deployed(tmp_path, device_local_model="cpu")

        sherpa.assert_called_once_with(
            model_path=str(tmp_path),
            device="cpu",
            ncpu=1,
            speaker_id=0,
            stream=True,
            model_options={},
        )
        phonon.assert_not_called()


class TestLocalTTSModelDetection:
    """Family detection from bundle contents — pure filesystem, no sherpa."""

    @staticmethod
    def _make_bundle(tmp_path, files, dirname="bundle"):
        bundle = tmp_path / dirname
        bundle.mkdir()
        for name in files:
            if name.endswith("/"):
                (bundle / name.rstrip("/")).mkdir()
            else:
                (bundle / name).touch()
        return str(bundle)

    def test_phonon_detected(self, tmp_path):
        from agents.utils.local_tts import detect_model_family

        bundle = self._make_bundle(
            tmp_path, ["config.json", "tokenizer.json", "model.q8.gguf"]
        )
        family, fields = detect_model_family(bundle)
        assert family == "phonon"
        assert fields["weights"].endswith("model.q8.gguf")

    def test_pocket_detected(self, tmp_path):
        from agents.utils.local_tts import detect_model_family

        bundle = self._make_bundle(
            tmp_path,
            [
                "lm_main.int8.onnx",
                "lm_flow.int8.onnx",
                "encoder.onnx",
                "decoder.int8.onnx",
                "text_conditioner.onnx",
                "vocab.json",
                "token_scores.json",
            ],
        )
        family, files = detect_model_family(bundle)
        assert family == "pocket"
        assert files["lm_main"].endswith("lm_main.int8.onnx")
        assert files["vocab_json"].endswith("vocab.json")

    def test_kokoro_detected(self, tmp_path):
        from agents.utils.local_tts import detect_model_family

        bundle = self._make_bundle(
            tmp_path,
            ["model.onnx", "voices.bin", "tokens.txt", "espeak-ng-data/"],
        )
        family, files = detect_model_family(bundle)
        assert family == "kokoro"
        assert files["data_dir"].endswith("espeak-ng-data")
        assert "lexicon" not in files

    def test_multilingual_kokoro_is_read_with_the_american_lexicon(self, tmp_path):
        from agents.utils.local_tts import detect_model_family

        bundle = self._make_bundle(
            tmp_path,
            [
                "model.onnx",
                "voices.bin",
                "tokens.txt",
                "espeak-ng-data/",
                "dict/",
                "lexicon-gb-en.txt",
                "lexicon-us-en.txt",
                "lexicon-zh.txt",
            ],
        )
        family, files = detect_model_family(bundle)
        assert family == "kokoro"
        assert files["lexicon"].endswith("lexicon-us-en.txt")
        assert files["dict_dir"].endswith("dict")

    def test_kitten_needs_name_hint(self, tmp_path):
        from agents.utils.local_tts import detect_model_family

        files = ["model.onnx", "voices.bin", "tokens.txt", "espeak-ng-data/"]
        # same layout as kokoro: kitten only wins on a name hint
        bundle = self._make_bundle(tmp_path, files, dirname="kitten-nano-en")
        family, _ = detect_model_family(bundle)
        assert family == "kitten"

    def test_model_type_override(self, tmp_path):
        from agents.utils.local_tts import detect_model_family

        bundle = self._make_bundle(tmp_path, ["model.onnx", "voices.bin", "tokens.txt"])
        family, _ = detect_model_family(bundle, model_type="kitten")
        assert family == "kitten"

    def test_vits_detected_without_voices(self, tmp_path):
        from agents.utils.local_tts import detect_model_family

        bundle = self._make_bundle(tmp_path, ["en_US-amy.onnx", "tokens.txt"])
        family, _ = detect_model_family(bundle)
        assert family == "vits"

    def test_undetectable_raises_with_hint(self, tmp_path):
        from agents.utils.local_tts import detect_model_family

        bundle = self._make_bundle(tmp_path, ["README.md"])
        with pytest.raises(ValueError, match="model_type"):
            detect_model_family(bundle)

    def test_unknown_model_type_raises(self, tmp_path):
        from agents.utils.local_tts import detect_model_family

        bundle = self._make_bundle(tmp_path, ["model.onnx", "tokens.txt"])
        with pytest.raises(ValueError, match="Unknown model_type"):
            detect_model_family(bundle, model_type="not_a_family")


class TestLocalTTSModelOptions:
    """Option splitting/validation against sherpa-onnx config fields."""

    def test_options_split_and_unknown_key(self):
        sherpa_onnx = pytest.importorskip("sherpa_onnx")
        from agents.utils.local_tts import split_model_options

        sub, top, generation = split_model_options(
            sherpa_onnx.OfflineTtsVitsModelConfig,
            {
                "noise_scale": 0.5,
                "length_scale": 1.2,
                "silence_scale": 0.1,
                "voice": "loona",
            },
        )
        assert sub == {"noise_scale": 0.5, "length_scale": 1.2}
        assert top == {"silence_scale": 0.1}
        assert generation == {"voice": "loona"}

        with pytest.raises(ValueError, match="Valid family options"):
            split_model_options(
                sherpa_onnx.OfflineTtsVitsModelConfig, {"not_a_real_option": 1}
            )

    def test_voice_resolution(self, tmp_path):
        from agents.utils.local_tts import resolve_voice_wav

        bundle = tmp_path / "bundle"
        (bundle / "test_wavs").mkdir(parents=True)
        (bundle / "test_wavs" / "bria.wav").touch()
        (bundle / "test_wavs" / "loona.wav").touch()

        # default: first bundle voice
        assert resolve_voice_wav(bundle, None).endswith("bria.wav")
        # by name
        assert resolve_voice_wav(bundle, "loona").endswith("loona.wav")
        # unknown name lists available voices
        with pytest.raises(ValueError, match="bria"):
            resolve_voice_wav(bundle, "not_a_voice")
        # no wavs in bundle
        empty = tmp_path / "empty"
        empty.mkdir()
        assert resolve_voice_wav(empty, None) is None
