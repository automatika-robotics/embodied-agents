"""Tests for SpeechToText component — requires rclpy."""

import sys

import pytest
from unittest.mock import MagicMock, patch

from agents.config import SpeechToTextConfig
from agents.ros import Action, Topic, VoiceSignal
from agents.components.speechtotext import SpeechToText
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

    def test_stream_without_ws_raises(self, rclpy_init, mock_model_client):
        audio = Topic(name="audio", msg_type="Audio")
        text = Topic(name="text", msg_type="String")
        with pytest.raises(TypeError):
            SpeechToText(
                inputs=[audio],
                outputs=[text],
                model_client=mock_model_client,
                config=SpeechToTextConfig(stream=True, enable_vad=True),
                trigger=audio,
                component_name="test_stt_stream",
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

    def test_empty_returns_none(self, stt):
        trigger = Topic(name="audio", msg_type="Audio")
        mock_cb = MagicMock()
        mock_cb.get_output.return_value = None
        stt.trig_callbacks = {"audio": mock_cb}

        result = stt._create_input(topic=trigger)
        assert result is None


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


class TestLoadModelArchive:
    def test_local_directory_returned_as_is(self, tmp_path):
        from agents.utils.utils import load_model_archive

        bundle = tmp_path / "kws"
        bundle.mkdir()
        assert load_model_archive("wakeword_kws", str(bundle)) == str(bundle)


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
            "USER_STOPPED",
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
