"""Tests for the default local models — no ROS needed."""

import sys
from unittest.mock import MagicMock, patch

import pytest

from agents.utils.local_models import DEFAULT_LOCAL_MODELS, default_local_model


@pytest.fixture
def sherpa_version():
    """Set the version of the sherpa-onnx found installed."""
    mock = MagicMock()

    def set_version(version):
        mock.__version__ = version

    with patch.dict(sys.modules, {"sherpa_onnx": mock}):
        yield set_version


class TestDefaultLocalModel:
    def test_every_kind_has_a_model_for_each_device_of_its_config(self):
        devices = {kind: set(models) for kind, models in DEFAULT_LOCAL_MODELS.items()}
        assert devices == {
            "llm": {"cpu", "cuda"},
            "vlm": {"cpu", "cuda"},
            "stt": {"cpu", "cuda"},
            "tts": {"cpu", "cuda"},
            "classifier": {"cpu", "cuda", "tensorrt"},
        }

    def test_speech_to_text_is_full_precision_on_a_gpu(self, sherpa_version):
        sherpa_version("1.13.8+cuda")
        on_gpu = default_local_model("stt", "cuda", "test")
        assert default_local_model("stt", "cpu", "test") == f"{on_gpu}-int8"

    def test_text_to_speech_is_another_model_on_a_gpu(self, sherpa_version):
        sherpa_version("1.13.8+cuda")
        assert "kokoro" in default_local_model("tts", "cuda", "test")
        assert "pocket-tts" in default_local_model("tts", "cpu", "test")

    def test_without_gpu_support_the_model_is_the_one_for_the_cpu(self, sherpa_version):
        sherpa_version("1.12.34")
        for kind in ("stt", "tts"):
            assert default_local_model(kind, "cuda", "test") == default_local_model(
                kind, "cpu", "test"
            )

    def test_without_sherpa_onnx_a_speech_model_says_how_to_install_it(self):
        with patch.dict(sys.modules, {"sherpa_onnx": None}):
            with pytest.raises(ImportError, match="pip install sherpa-onnx"):
                default_local_model("stt", "cuda", "test")

    def test_other_kinds_do_not_need_sherpa_onnx(self):
        with patch.dict(sys.modules, {"sherpa_onnx": None}):
            assert default_local_model("llm", "cuda", "test")
            assert default_local_model("vlm", "cuda", "test")
            assert default_local_model("classifier", "tensorrt", "test")
            assert default_local_model("stt", "cpu", "test")
