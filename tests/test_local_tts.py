"""Tests for the local TTS wrappers — no ROS needed."""

import io
import sys
import wave
import pytest
import numpy as np
from unittest.mock import MagicMock, call, patch

# Imported before any test, as a module first imported while a fixture patches
# sys.modules is dropped from it afterwards
import agents.utils.local_tts


@pytest.fixture
def mock_sherpa():
    """Mock sherpa_onnx before importing LocalTTS."""
    mock = MagicMock()
    with patch.dict(sys.modules, {"sherpa_onnx": mock}):
        yield mock


@pytest.fixture
def local_tts(mock_sherpa):
    from agents.utils.local_tts import LocalTTS

    tts = LocalTTS.__new__(LocalTTS)
    tts._tts = MagicMock()
    tts.device = "cpu"
    tts.ncpu = 1
    tts.speaker_id = 0
    tts.stream = False
    tts._generation_config = None
    return tts


class TestLocalTTSCall:
    def test_with_text(self, local_tts):
        samples = np.zeros(16000, dtype=np.float32)
        mock_audio = MagicMock()
        mock_audio.samples = samples
        mock_audio.sample_rate = 24000
        local_tts._tts.generate.return_value = mock_audio

        result = local_tts({"query": "Hello world"})
        assert isinstance(result["output"], bytes)
        assert len(result["output"]) > 0
        # Verify WAV header
        assert result["output"][:4] == b"RIFF"
        # terminal punctuation is appended before synthesis
        local_tts._tts.generate.assert_called_once_with(
            "Hello world.", sid=0, speed=1.0
        )

    def test_empty_text(self, local_tts):
        result = local_tts({"query": ""})
        assert result["output"] == b""

    def test_terminal_punctuation_added(self, local_tts):
        """Unpunctuated text destabilizes LM stop prediction (runaway
        babbling) — a terminal period must be appended before synthesis."""
        mock_audio = MagicMock()
        mock_audio.samples = np.zeros(100, dtype=np.float32)
        mock_audio.sample_rate = 24000
        local_tts._tts.generate.return_value = mock_audio

        local_tts({"query": "who are you"})
        local_tts._tts.generate.assert_called_once_with(
            "who are you.", sid=0, speed=1.0
        )
        local_tts._tts.generate.reset_mock()

        local_tts({"query": "who are you?  "})
        local_tts._tts.generate.assert_called_once_with(
            "who are you?", sid=0, speed=1.0
        )

    def test_speaker_id_passed_to_generate(self, local_tts):
        mock_audio = MagicMock()
        mock_audio.samples = np.zeros(100, dtype=np.float32)
        mock_audio.sample_rate = 24000
        local_tts._tts.generate.return_value = mock_audio
        local_tts.speaker_id = 3

        local_tts({"query": "Hello"})
        local_tts._tts.generate.assert_called_once_with("Hello.", sid=3, speed=1.0)


class TestLoadModelRepoLocalPath:
    def test_local_directory_returned_as_is(self, tmp_path):
        from agents.utils.utils import load_model_repo

        bundle = tmp_path / "my_bundle"
        bundle.mkdir()
        assert load_model_repo("local_tts", str(bundle)) == str(bundle)


class TestLocalTTSStreaming:
    def test_stream_yields_wav_chunks(self, local_tts):
        local_tts.stream = True
        local_tts._tts.sample_rate = 24000

        def fake_generate(text, sid=0, speed=1.0, callback=None):
            # emulate sherpa-onnx invoking the callback per synthesized chunk
            callback(np.zeros(1000, dtype=np.float32), 0.5)
            callback(np.full(500, 0.1, dtype=np.float32), 1.0)
            return MagicMock()

        local_tts._tts.generate.side_effect = fake_generate

        result = local_tts({"query": "Hello"})
        chunks = list(result["output"])
        assert len(chunks) == 2
        assert all(chunk[:4] == b"RIFF" for chunk in chunks)


@pytest.fixture
def mock_ptts():
    """Mock ptts before LocalPhononTTS imports it."""
    mock = MagicMock()
    mock.TTS.return_value.sample_rate = 24000
    with patch.dict(sys.modules, {"ptts": mock}):
        yield mock


def _frames(wav: bytes) -> int:
    """Frames of audio in a WAV file"""
    with wave.open(io.BytesIO(wav)) as f:
        return f.getnframes()


class FakePhononStream:
    """What ptts gives for a text being synthesized: a context of audio chunks"""

    sample_rate = 24000

    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True

    def __iter__(self):
        return iter(self.chunks)


class TestLocalPhononTTS:
    @staticmethod
    def _load(**kwargs):
        from agents.utils.local_tts import LocalPhononTTS

        return LocalPhononTTS("/models/phonon", **kwargs)

    def test_the_model_is_loaded_with_the_default_options(self, mock_ptts):
        self._load(ncpu=2)

        # the threads are set before the model is loaded
        assert mock_ptts.mock_calls[:2] == [
            call.set_num_threads(2),
            call.TTS("/models/phonon", quant="q8", lang="en"),
        ]

    def test_options_are_passed_on(self, mock_ptts):
        tts = self._load(
            stream=False,
            model_options={"quant": "q4k", "lang": "none", "voice": "Easton"},
        )
        tts._tts.synth.return_value = np.zeros(100, dtype=np.float32)
        tts({"query": "Hello."})

        mock_ptts.TTS.assert_called_once_with(
            "/models/phonon", quant="q4k", lang="none"
        )
        tts._tts.synth.assert_called_once_with("Hello.", voice="Easton")

    def test_the_family_can_be_forced(self, mock_ptts):
        self._load(model_options={"model_type": "phonon"})

        mock_ptts.TTS.assert_called_once_with("/models/phonon", quant="q8", lang="en")

    def test_another_device_than_the_cpu_warns(self, mock_ptts):
        with patch("agents.utils.local_tts.logging") as logging:
            warning = logging.getLogger.return_value.warning
            self._load(device="cpu")
            warning.assert_not_called()

            self._load(device="cuda")
            assert "device 'cuda' is ignored" in warning.call_args.args[0]

        # the model is loaded all the same
        assert mock_ptts.TTS.call_count == 2

    def test_an_unknown_option_raises(self, mock_ptts):
        with pytest.raises(ValueError, match="speed"):
            self._load(model_options={"speed": 2})

    def test_a_missing_ptts_raises(self):
        with patch.dict(sys.modules, {"ptts": None}):
            with pytest.raises(ImportError, match="pip install ptts"):
                self._load()

    def test_with_text(self, mock_ptts):
        tts = self._load(stream=False)
        tts._tts.synth.return_value = np.zeros(2400, dtype=np.float32)

        result = tts({"query": " Hello world. "})

        assert result["output"][:4] == b"RIFF"
        tts._tts.synth.assert_called_once_with("Hello world.", voice=None)

    def test_empty_text(self, mock_ptts):
        tts = self._load()

        assert tts({"query": ""})["output"] == b""
        tts._tts.stream.assert_not_called()

    def test_stream_yields_wav_chunks(self, mock_ptts):
        tts = self._load()
        stream = FakePhononStream([np.zeros(1920, dtype=np.float32)] * 3)
        tts._tts.stream.return_value = stream

        chunks = list(tts({"query": "Hello."})["output"])

        assert len(chunks) == 2
        assert all(chunk[:4] == b"RIFF" for chunk in chunks)
        tts._tts.stream.assert_called_once_with("Hello.", voice=None)
        assert stream.closed

    def test_synthesis_stops_when_the_stream_is_closed(self, mock_ptts):
        tts = self._load()
        stream = FakePhononStream([np.zeros(1920, dtype=np.float32)] * 3)
        tts._tts.stream.return_value = stream

        chunks = tts({"query": "Hello"})["output"]
        next(chunks)
        assert not stream.closed
        chunks.close()

        assert stream.closed

    def test_stream_gives_the_first_two_chunks_as_one(self, mock_ptts):
        tts = self._load()
        sizes = [1920, 1920, 7680, 19200]
        tts._tts.stream.return_value = FakePhononStream([
            np.zeros(size, dtype=np.float32) for size in sizes
        ])

        chunks = list(tts({"query": "Hello."})["output"])

        assert [_frames(chunk) for chunk in chunks] == [3840, 7680, 19200]
