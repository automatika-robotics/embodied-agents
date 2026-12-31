"""The local model each component loads when it is not given one."""

from typing import Dict

from rclpy.logging import get_logger

_DEIM = "https://github.com/automatika-robotics/embodied-agents/releases/download/0.3.3/deim_dfine_hgnetv2_n_coco_160e.onnx#sha256=d9e5a4aecfc923faeaaab96262444a489b635310fb397f1de8ac9f743cdcde68"

# kind of model -> device -> HuggingFace repository ID or URL
DEFAULT_LOCAL_MODELS: Dict[str, Dict[str, str]] = {
    "llm": {
        "cpu": "Qwen/Qwen3-0.6B-GGUF",
        "cuda": "Qwen/Qwen3-0.6B-GGUF",
    },
    "vlm": {
        "cpu": "ggml-org/Qwen3-VL-2B-Instruct-GGUF",
        "cuda": "ggml-org/Qwen3-VL-2B-Instruct-GGUF",
    },
    "stt": {
        "cpu": "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
        "cuda": "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2",
    },
    "tts": {
        "cpu": "csukuangfj2/sherpa-onnx-pocket-tts-int8-2026-01-26",
        "cuda": "csukuangfj/kokoro-multi-lang-v1_0",
    },
    "classifier": {"cpu": _DEIM, "cuda": _DEIM, "tensorrt": _DEIM},
}

# The kinds of model that run on sherpa-onnx
_SHERPA_ONNX_KINDS = ("stt", "tts")


def _sherpa_onnx_has_gpu() -> bool:
    """Whether the installed sherpa-onnx can run models on a GPU."""
    try:
        import sherpa_onnx
    except ImportError as e:
        raise ImportError(
            "Local STT and TTS model deployment requires sherpa-onnx. "
            "Install it with: pip install sherpa-onnx"
        ) from e

    return "cuda" in sherpa_onnx.__version__


def default_local_model(kind: str, device: str, logger_name: str) -> str:
    """Gives the model a component loads when its config does not name one.

    The model is the one suited to the device the component runs it on. When the
    runtime of the model cannot use that device, it is the one for the CPU.

    :param kind: Kind of model, one of the keys of ``DEFAULT_LOCAL_MODELS``
    :type kind: str
    :param device: Device asked for in the config of the component
    :type device: str
    :param logger_name: The name of the component to use for logging warnings
    :type logger_name: str
    :returns: HuggingFace repository ID or URL of the model
    :rtype: str
    """
    if device != "cpu" and kind in _SHERPA_ONNX_KINDS and not _sherpa_onnx_has_gpu():
        get_logger(logger_name).warning(
            f"sherpa-onnx is installed without GPU support, so the {kind} model runs "
            f"on the CPU and the default model for the CPU is used instead of the "
            f"one for '{device}'."
        )
        device = "cpu"
    return DEFAULT_LOCAL_MODELS[kind][device]
