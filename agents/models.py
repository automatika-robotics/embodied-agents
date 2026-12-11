"""
The following model specification classes are meant to define a comman interface for initialization parameters for ML models across supported model serving platforms.
"""

from typing import Optional, Dict, Any, Literal, List, Union
from attrs import Factory, define, field, validators
from .ros import BaseAttrs, base_validators
from .utils import build_lerobot_features_from_dataset_info, _LANGUAGE_CODES

__all__ = [
    "GenericLLM",
    "GenericMLLM",
    "GenericTTS",
    "GenericSTT",
    "GenericDecisionModel",
    "TransformersLLM",
    "TransformersMLLM",
    "OllamaModel",
    "Whisper",
    "TransformersTTS",
    "VisionModel",
    "RoboBrain2",
]


@define(kw_only=True)
class Model(BaseAttrs):
    """Model configuration base class"""

    name: str
    checkpoint: str
    init_timeout: Optional[int] = field(default=None)

    def get_init_params(self) -> Dict:
        """Get init params from models"""
        return self._get_init_params()

    def _get_init_params(self) -> Dict:
        raise NotImplementedError(
            "_get_init_params method needs to be implemented by model definition classes"
        )


@define(kw_only=True)
class LLM(Model):
    """LLM/MLLM model configurations base class.

    :param name: An arbitrary name given to the model.
    :type name: str
    :type quantization: str or None
    :param init_timeout: The timeout in seconds for the initialization process. Defaults to None.
    :type init_timeout: int, optional
    """

    quantization: Optional[str] = field(
        default="4bit", validator=base_validators.in_(["4bit", "8bit", None])
    )

    def _get_init_params(self) -> Dict:
        """Get init params for model initialization."""
        return {
            "checkpoint": self.checkpoint,
            "quantization": self.quantization,
        }


@define(kw_only=True)
class GenericLLM(Model):
    """
    A generic LLM configuration for OpenAI-compatible /v1/chat/completions APIs.

    This class supports any model served via an OpenAI-compatible endpoint (e.g., vLLM,
    LMDeploy, DeepSeek, Groq, or OpenAI itself).

    :param name: An arbitrary name given to the model.
    :type name: str
    :param checkpoint: The model identifier on the remote server (e.g., "gpt-4o", "meta-llama/Llama-3-70b").
               For OpenAI models, consult: https://platform.openai.com/docs/models
    :type checkpoint: str
    :param init_timeout: The timeout in seconds for the initialization process. Defaults to None.
    :type init_timeout: int, optional
    :param options: Optional dictionary to configure default inference behavior. Options that conflict with component config options such as (max_tokens and temperature) will be overridden if set in component config.
                    Supported keys match standard OpenAI API parameters:
                    - temperature (float): Sampling temperature (0-2).
                    - top_p (float): Nucleus sampling probability.
                    - max_tokens (int): Max tokens to generate.
                    - presence_penalty (float): Penalty for new tokens (-2.0 to 2.0).
                    - frequency_penalty (float): Penalty for frequent tokens (-2.0 to 2.0).
                    - stop (str or list): Stop sequences.
                    - seed (int): Random seed for deterministic sampling.
    :type options: dict, optional

    Example usage:
    ```python
    gpt4 = GenericLLM(
        name='gpt4',
        checkpoint="gpt-4o",
        options={"temperature": 0.7, "max_tokens": 500}
    )
    ```
    """

    checkpoint: str = field(default="gpt-4o")
    options: Optional[Dict[str, Any]] = field(default=None)

    @options.validator
    def _validate_options(self, _, value):
        if value is None:
            return
        allowed_keys = {
            "temperature": float,
            "top_p": float,
            "max_tokens": int,
            "presence_penalty": float,
            "frequency_penalty": float,
            "stop": List,
            "seed": int,
        }

        for key, val in value.items():
            if key not in allowed_keys:
                raise ValueError(f"Invalid key in options: {key}")
            expected_type = allowed_keys[key]
            if key == "stop":
                if not isinstance(val, list) or not all(
                    isinstance(item, str) for item in val
                ):
                    raise TypeError(f"Value for key '{key}' must be a list of strings")
            elif not isinstance(val, expected_type):
                raise TypeError(
                    f"Value for key '{key}' must be of type {expected_type.__name__}"
                )

    def _get_init_params(self) -> Dict:
        return {"checkpoint": self.checkpoint, "options": self.options}


@define(kw_only=True)
class GenericMLLM(GenericLLM):
    """
    A generic Multimodal LLM configuration for OpenAI-compatible APIs.

    Use this for models that accept image/audio inputs alongside text (e.g., GPT-4o,
    Claude 3.5 Sonnet via wrapper, Gemini via OpenAI adapter).

    :param name: An arbitrary name given to the model.
    :type name: str
    :param checkpoint: The model identifier. Consult provider documentation.
    :type checkpoint: str
    :param options: Optional dictionary for default inference parameters (see GenericLLM).
    :type options: dict, optional

    Example usage:
    ```python
    gpt4_vision = GenericMLLM(name='gpt4v', checkpoint="gpt-4o")
    ```
    """

    checkpoint: str = field(default="gpt-4o")


@define(kw_only=True)
class GenericTTS(Model):
    """
    A generic Text-to-Speech model for OpenAI-compatible /v1/audio/speech APIs.

    :param name: An arbitrary name given to the model.
    :type name: str
    :param checkpoint: The model identifier (e.g., "tts-1", "tts-1-hd").
                       For details: https://developers.openai.com/api/docs/models/tts-1
    :type checkpoint: str
    :param voice: The voice ID to use. OpenAI standard voices: 'alloy', 'echo', 'fable',
                  'onyx', 'nova', 'shimmer'. Other providers may have different IDs.
    :type voice: str
    :param speed: The speed of the generated audio. Select a value from 0.25 to 4.0. Default is 1.0.
    :type speed: float
    :param init_timeout: The timeout in seconds for the initialization process. Defaults to None.
    :type init_timeout: int, optional

    Example usage:
    ```python
    tts = GenericTTS(
        name='openai_tts',
        checkpoint="tts-1-hd",
        voice="nova",
        speed=1.2
    )
    ```
    """

    checkpoint: str = field(default="tts-1")
    voice: str = field(default="alloy")
    speed: float = field(
        default=1.0, validator=base_validators.in_range(min_value=0.25, max_value=4.0)
    )

    def _get_init_params(self) -> Dict:
        return {
            "checkpoint": self.checkpoint,
            "voice": self.voice,
            "speed": self.speed,
        }


@define(kw_only=True)
class GenericSTT(Model):
    """
    A generic Speech-to-Text model for OpenAI-compatible /v1/audio/transcriptions APIs.

    :param name: An arbitrary name given to the model.
    :type name: str
    :param checkpoint: The model identifier (e.g., "whisper-1").
                       For details: https://developers.openai.com/api/docs/models/whisper-1
    :type checkpoint: str
    :param language: The language of the input audio (ISO-639-1 format, e.g., 'en', 'fr').
                     Improves accuracy if known. Default is None (auto-detect).
    :type language: str, optional
    :param temperature: The sampling temperature (0-1). Lower values are more deterministic. Default is 0.
    :type temperature: float
    :param init_timeout: The timeout in seconds for the initialization process. Defaults to None.
    :type init_timeout: int, optional

    Example usage:
    ```python
    stt = GenericSTT(
        name='openai_stt',
        checkpoint="whisper-1",
        language="en",
        temperature=0.2
    )
    ```
    """

    checkpoint: str = field(default="whisper-1")
    temperature: float = field(default=0.0)
    language: Optional[str] = field(
        default=None,
        validator=validators.optional(base_validators.in_(_LANGUAGE_CODES)),
    )

    def _get_init_params(self) -> Dict:
        return {
            "checkpoint": self.checkpoint,
            "language": self.language,
            "temperature": self.temperature,
        }


@define(kw_only=True)
class GenericDecisionModel(Model):
    """
    A generic decision model for TypeSafe-compatible /v1/systemone APIs.

    A decision model answers typed questions about a state (choice, score or yes/no),
    each in one forward pass without generating text, and gives a probability for
    every answer.
    Find details [here](https://github.com/ggml-org/llama.cpp/tree/master/tools/server#post-v1systemone-typesafe-compatible-system-one-api)

    :param name: An arbitrary name given to the model.
    :type name: str
    :param checkpoint: The model identifier on the server, as listed by its /v1/models
                       endpoint. llama-server lists the model file name, or the name
                       given with --alias. In router mode, it uses it to pick the model.
    :type checkpoint: str
    :param init_timeout: The timeout in seconds for the initialization process. Defaults to None.
    :type init_timeout: int, optional

    Example usage:
    ```python
    # llama-server -m lev-Q8_0.gguf --alias lev
    lev = GenericDecisionModel(name="lev", checkpoint="lev")
    ```
    """

    def _get_init_params(self) -> Dict:
        return {"checkpoint": self.checkpoint}


@define(kw_only=True)
class OllamaModel(LLM):
    """An Ollama model that needs to be initialized with an ollama tag as checkpoint.

    :param name: An arbitrary name given to the model.
    :type name: str
    :param checkpoint: The name of the pre-trained model's checkpoint. For available checkpoints consult [Ollama Models](https://ollama.com/library)
    :type checkpoint: str
    :param init_timeout: The timeout in seconds for the initialization process. Defaults to None.
    :type init_timeout: int, optional
    :param think: Whether a thinking model thinks before it answers. None, the
        default, leaves it to the model's own default. False makes a planner or
        a tool-calling component answer much faster, and keeps a thinking model
        from using its whole token budget before it answers.
    :type think: bool, optional
    :param keep_alive: How long Ollama keeps the model in memory after a request, in seconds or as a duration string such as "10m". A negative value keeps it loaded until the component is deactivated. None leaves it to the setting of the Ollama server. Defaults to -1.
    :type keep_alive: float or str, optional
    :param options: Optional dictionary to configure generation behavior. Options that conflict with component config options such as (num_predict and temperature) will be overridden if set in component config. Only the following keys with their specified value types are allowed. For details check [Ollama api documentation](https://github.com/ollama/ollama/blob/main/docs/api.md#generate-request-with-options):
        - num_keep: int
        - seed: int
        - num_predict: int
        - top_k: int
        - top_p: float
        - min_p: float
        - typical_p: float
        - repeat_last_n: int
        - temperature: float
        - repeat_penalty: float
        - presence_penalty: float
        - frequency_penalty: float
        - penalize_newline: bool
        - stop: list of strings
        - numa: bool
        - num_ctx: int
        - num_batch: int
        - num_gpu: int
        - main_gpu: int
        - use_mmap: bool
        - num_thread: int
    :type options: dict, optional

     Example usage:
    ```python
    llm = OllamaModel(
        name='ollama1',
        checkpoint="gemma2:latest",
        options={"temperature": 0.7, "num_predict": 50}
    )
    ```"""

    checkpoint: str = field(default="llama3.2:3b")
    port: Optional[int] = field(default=11434)
    think: Optional[bool] = field(default=None)
    keep_alive: Optional[Union[float, str]] = field(default=-1)
    options: Optional[Dict[str, Any]] = field(default=None)

    @options.validator
    def _validate_options(self, _, value):
        if value is None:
            return

        allowed_keys = {
            "num_keep": int,
            "seed": int,
            "num_predict": int,
            "top_k": int,
            "top_p": float,
            "min_p": float,
            "typical_p": float,
            "repeat_last_n": int,
            "temperature": float,
            "repeat_penalty": float,
            "presence_penalty": float,
            "frequency_penalty": float,
            "penalize_newline": bool,
            "stop": List,
            "numa": bool,
            "num_ctx": int,
            "num_batch": int,
            "num_gpu": int,
            "main_gpu": int,
            "use_mmap": bool,
            "num_thread": int,
        }

        for key, val in value.items():
            if key not in allowed_keys:
                raise ValueError(f"Invalid key in options: {key}")
            expected_type = allowed_keys[key]
            if key == "stop":
                if not isinstance(val, list) or not all(
                    isinstance(item, str) for item in val
                ):
                    raise TypeError(f"Value for key '{key}' must be a list of strings")
            elif not isinstance(val, expected_type):
                raise TypeError(
                    f"Value for key '{key}' must be of type {expected_type.__name__}"
                )

    def _get_init_params(self) -> Dict:
        """Get init params for model initialization."""
        return {
            "checkpoint": self.checkpoint,
            "think": self.think,
            "keep_alive": self.keep_alive,
            "options": self.options,
        }


@define(kw_only=True)
class TransformersLLM(LLM):
    """An LLM model that needs to be initialized with any LLM checkpoint available on HuggingFace transformers. This model can be used with a roboml client.

    :param name: An arbitrary name given to the model.
    :type name: str
    :param checkpoint: The name of the pre-trained model's checkpoint. Default is "Qwen/Qwen3-0.6B". For available checkpoints consult [HuggingFace LLM Models](https://huggingface.co/models?other=LLM)
    :type checkpoint: str
    :param quantization: The quantization scheme used by the model. Can be one of "4bit", "8bit" or None (default is "4bit").
    :type quantization: str or None
    :param init_timeout: The timeout in seconds for the initialization process. Defaults to None.
    :type init_timeout: int, optional

    Example usage:
    ```python
    llm = TransformersLLM(name='llm', checkpoint="meta-llama/Meta-Llama-3.1-8B-Instruct")
    ```
    """

    checkpoint: str = field(default="Qwen/Qwen3-0.6B")


@define(kw_only=True)
class TransformersMLLM(TransformersLLM):
    """An MLLM model that needs to be initialized with any MLLM checkpoint available on HuggingFace transformers. This model can be used with a roboml client.

    :param name: An arbitrary name given to the model.
    :type name: str
    :param checkpoint: The name of the pre-trained model's checkpoint. Default is "Qwen/Qwen2.5-VL-3B-Instruct". For available checkpoints consult [HuggingFace Image-Text to Text Models](https://huggingface.co/models?pipeline_tag=image-text-to-text)
    :type checkpoint: str
    :param quantization: The quantization scheme used by the model. Can be one of "4bit", "8bit" or None (default is "4bit").
    :type quantization: str or None
    :param init_timeout: The timeout in seconds for the initialization process. Defaults to None.
    :type init_timeout: int, optional

    Example usage:
    ```python
    mllm = TransformersMLLM(name='mllm', checkpoint="gemma2:latest")
    ```
    """

    checkpoint: str = field(default="Qwen/Qwen2.5-VL-3B-Instruct")


@define(kw_only=True)
class RoboBrain2(Model):
    """[RoboBrain 2.0](https://github.com/FlagOpen/RoboBrain2.0) and [RoboBrain2.5](https://github.com/FlagOpen/RoboBrain2.5) models from BAAI; support interactive reasoning with long-horizon planning and closed-loop feedback, spatial perception for precise point and bbox prediction from complex instructions and temporal perception for future trajectory estimation.
            @article{RoboBrain2.0TechnicalReport,
            title={RoboBrain 2.0 Technical Report},
            author={BAAI RoboBrain Team},
            journal={arXiv preprint arXiv:2507.02029},
            year={2025}
        }
            @article{tan2026robobrain25depthsight,
      title={RoboBrain 2.5: Depth in Sight, Time in Mind},
      author={Tan, Huajie and Zhou, Enshen and Li, Zhiyu and Xu, Yijie and Ji, Yuheng and Chen, Xiansheng and Chi, Cheng and Wang, Pengwei and Jia, Huizhu and Ao, Yulong and Cao, Mingyu and Chen, Sixiang and Li, Zhe and Liu, Mengzhen and Wang, Zixiao and Rong, Shanyu and Lyu, Yaoxu and Zhao, Zhongxia and Co, Peterson and Li, Yibo and Han, Yi and Xie, Shaoxuan and Yao, Guocai and Wang, Songjing and Zhang, Leiduo and Yang, Xi and Jiao, Yance and Shi, Donghai and Xie, Kunchang and Nie, Shaokai and Men, Chunlei and Lin, Yonghua and Wang, Zhongyuan and Huang, Tiejun and Zhang, Shanghang},
      journal={arXiv preprint arXiv:2601.14352},
      year={2026}
    }
        :param name: An arbitrary name given to the model.
        :type name: str
        :param checkpoint: The name of the pre-trained model's checkpoint. Default is "BAAI/RoboBrain2.0-3B". For available checkpoints consult [RoboBrain2 and RoboBrain2.5 Model Collections](https://huggingface.co/collections/BAAI) on HuggingFace or ModelScope.
        :type checkpoint: str
        :param init_timeout: The timeout in seconds for the initialization process. Defaults to None.
        :type init_timeout: int, optional

        Example usage:
        ```python
        robobrain = RoboBrain2(name='robobrain', checkpoint="BAAI/RoboBrain2.0-7B")
        ```
    """

    checkpoint: str = field(default="BAAI/RoboBrain2.0-3B")

    def _get_init_params(self) -> Dict:
        """Get init params for model initialization."""
        return {
            "checkpoint": self.checkpoint,
        }


@define(kw_only=True)
class Whisper(Model):
    """Whisper is an automatic speech recognition (ASR) system by OpenAI trained on 680,000 hours of multilingual and multitask supervised data collected from the web. [Details](https://openai.com/index/whisper/)

    :param name: An arbitrary name given to the model.
    :type name: str
    :param checkpoint: Size of the model to use (tiny, tiny.en, base, base.en, small, small.en, distil-small.en, medium, medium.en, distil-medium.en, large-v1, large-v2, large-v3, large, distil-large-v2, distil-large-v3, large-v3-turbo, or turbo). For more information check [here](https://github.com/SYSTRAN/faster-whisper/blob/d3bfd0a305eb9d97c08047c82149c1998cc90fcb/faster_whisper/transcribe.py#L606)
    :type checkpoint: str
    :param compute_type: The compute type used by the model. Can be one of "int8", "fp16", "fp32", None (default is "int8").
    :type compute_type: str or None
    :param init_timeout: The timeout in seconds for the initialization process. Defaults to None.
    :type init_timeout: int, optional

    Example usage:
    ```python
    whisper = Whisper(name='s2t', checkpoint="small") # Initialize with a different checkpoint
    ```
    """

    checkpoint: str = field(default="small.en")
    compute_type: Optional[str] = field(
        default="int8",
        validator=base_validators.in_(["int8", "float16", "float32", None]),
    )

    def _get_init_params(self) -> Dict:
        """Get init params for model initialization."""
        return {"checkpoint": self.checkpoint, "compute_type": self.compute_type}


@define(kw_only=True)
class TransformersTTS(Model):
    """Generic text-to-speech model from [HuggingFace Transformers](https://huggingface.co/models?pipeline_tag=text-to-speech).

    Supports all TTS models registered in Transformers including Bark, VITS, SpeechT5, SeamlessM4T, and more.
    The model automatically detects whether to use generative inference (Bark, SpeechT5) or forward-only inference (VITS).

    :param name: An arbitrary name given to the model.
    :type name: str
    :param checkpoint: The HuggingFace model ID. Default is "facebook/mms-tts-eng" (VITS). Other examples: "suno/bark-small", "microsoft/speecht5_tts" (SpeechT5).
    :type checkpoint: str
    :param voice: Voice preset. For Bark, use presets like "v2/en_speaker_6". For other models, this may be unused. Default is "v2/en_speaker_6".
    :type voice: str, optional
    :param vocoder_checkpoint: Vocoder model ID for spectrogram models (e.g. SpeechT5). If not provided, defaults to "microsoft/speecht5_hifigan" when needed.
    :type vocoder_checkpoint: str, optional
    :param init_timeout: The timeout in seconds for the initialization process. Defaults to None.
    :type init_timeout: int, optional

    Example usage:
    ```python
    tts = TransformersTTS(name='t2s')  # Default Bark
    tts = TransformersTTS(name='t2s', checkpoint="facebook/mms-tts-eng", voice=None)  # VITS
    tts = TransformersTTS(name='t2s', checkpoint="microsoft/speecht5_tts", vocoder_checkpoint="microsoft/speecht5_hifigan")  # SpeechT5
    ```
    """

    checkpoint: str = field(default="facebook/mms-tts-eng")
    voice: Optional[str] = field(default="v2/en_speaker_6")
    vocoder_checkpoint: Optional[str] = field(default=None)

    def _get_init_params(self) -> Dict:
        """Get init params for model initialization."""
        return {
            "checkpoint": self.checkpoint,
            "voice": self.voice,
            "vocoder_checkpoint": self.vocoder_checkpoint,
        }


@define(kw_only=True)
class VisionModel(Model):
    """Object Detection Model with Optional Tracking.

    This vision model provides a flexible framework for object detection and tracking using [HuggingFace Transformers](https://huggingface.co/models?pipeline_tag=object-detection). It supports any HuggingFace detection model (RT-DETR, DETR, Grounding DINO, YOLOS, etc.) with optional ByteTrack tracking.

    :param name: An arbitrary name given to the model.
    :type name: str
    :param checkpoint: HuggingFace model ID for object detection. Default is "PekingU/rtdetr_r50vd_coco_o365". For available models see [HuggingFace Object Detection Models](https://huggingface.co/models?pipeline_tag=object-detection).
    :type checkpoint: str
    :param setup_trackers: Whether to set up ByteTrack trackers. Default is False.
    :type setup_trackers: bool
    :param tracking_distance_threshold: The IoU threshold (as percentage) for tracking association. Default is 30, with a minimum value of 1.
    :type tracking_distance_threshold: int
    :param _num_trackers: The number of trackers to use. This number depends on the number of input image streams being given to the component. It is set automatically if **setup_trackers** is True.
    :type _num_trackers: int
    :param init_timeout: The timeout in seconds for the initialization process. Defaults to None.
    :type init_timeout: int, optional

    Example usage:
    ```python
    model = VisionModel(name='detection1', setup_trackers=True, tracking_distance_threshold=20)
    ```
    """

    checkpoint: str = field(default="PekingU/rtdetr_r50vd_coco_o365")
    setup_trackers: bool = field(default=False)
    tracking_distance_threshold: int = field(
        default=30, validator=base_validators.gt(0)
    )
    _num_trackers: int = field(default=1, validator=base_validators.gt(0))

    def _get_init_params(self) -> Dict:
        """Get init params for model initialization."""
        return {
            "checkpoint": self.checkpoint,
            "setup_trackers": self.setup_trackers,
            "num_trackers": self._num_trackers,
            "tracking_distance_threshold": self.tracking_distance_threshold,
        }


@define(kw_only=True)
class LeRobotPolicy(Model):
    """LeRobot Policy Model for Vision-Language-Action Robotics.

    This model provides a high-level interface for loading and running **LeRobot** policies— vision-language-action (VLA) models trained for robotic manipulation tasks.

    It supports automatic extraction of feature and action specifications directly from dataset metadata, as well as flexible configuration of policy behavior.

    The policy can be instantiated from any compatible **LeRobot** checkpoint hosted on
    HuggingFace, making it easy to load pretrained models such as `smolvla_base` or others from LeRobot. Upon initialization, the wrapper downloads and parses the dataset
    metadata file to derive the feature schema and action space that the policy expects.

    :param checkpoint:
        The name or HuggingFace repository ID of the pretrained LeRobot checkpoint to load.
        Default: `"lerobot/smolvla_base"`.
    :type checkpoint: str
    :param policy_type:
    The type of LeRobot policy to load.
    Supported values (all policy types servable through the LeRobot Async Policy Server as of LeRobot 0.6.0) are:
    - `"smolvla"` — General VLA from HuggingFace
    - `"diffusion"` — Diffusion-based action generation policy
    - `"act"` — Action Chunk Transformer policy
    - `"pi0"` — General VLA from Physical Intelligence
    - `"pi05"` — General VLA from Physical Intelligence
    - `"groot"` — NVIDIA Isaac GR00T N1.7 cross-embodiment VLA (e.g. checkpoint `"nvidia/GR00T-N1.7-3B"`, requires LeRobot >= 0.6.0 on the server)
    - `"tdmpc"` — Temporal Difference MPC policy
    - `"vqbet"` — Vector-Quantized Behavior Transformer policy
    This field determines how the checkpoint is interpreted and which policy architecture is instantiated.
    Default: `"smolvla"`.
    :param dataset_info_file:
        URL or local path to the dataset metadata file (`info.json`).
        This file defines the input features and action structure that the policy must follow. Empty by default. If not provided, an attempt will be made by the VLA component to auto-generate it from the component config.
    :type dataset_info_file: str, optional
    :param policy_device:
    The device on which the server should initialize the policy.
    Supported values are:
    - `"cuda"` — NVIDIA GPU available on server
    - `"cpu"` — GPU not available on server
    Default: `"cuda"`.
    :param actions_per_chunk:
        The number of predicted actions produced per inference chunk. This is only applicable for certain policy types that implement Real Time Chunking (RTC) such as Pi0, and SmolVLA
        Default: `50`.
    :type actions_per_chunk: int
    :param rename_map:
        Advanced option, you normally do NOT need this — leave empty. Only needed when the checkpoint was trained with feature names different from those in your dataset metadata (e.g. a fine-tune of a generalist policy that expects `"observation.images.top"` while your dataset calls the same camera `"observation.images.front"`). This is unrelated to `joint_names_map`/`camera_inputs_map` in VLAConfig, which map your robot's joint names and topics to the dataset feature names and are always required.
        Default: `{}`.
    :type rename_map: Dict[str, str]
    :param init_timeout:
        Optional timeout (in seconds) for initialization.
        Default: `None`.
    :type init_timeout: int, optional

    ### Example
    ```python
    # Load a standard LeRobot policy
    policy = LeRobotPolicy(
        checkpoint="lerobot/smolvla_base",
        policy_type="smolvla"
    )

    # Load a policy with a different dataset specification
    policy = LeRobotPolicy(
        checkpoint="my_own/smolvla_finetuned",
        policy_type="smolvla"
        dataset_info_file="path/to/my_dataset/info.json",
        actions_per_chunk=25,
    )
    """

    checkpoint: str = field(default="lerobot/smolvla_base")
    policy_type: Literal[
        "smolvla", "diffusion", "act", "pi0", "pi05", "groot", "tdmpc", "vqbet"
    ] = field(
        default="smolvla",
        validator=base_validators.in_([
            "smolvla",
            "diffusion",
            "act",
            "pi0",
            "pi05",
            "groot",
            "tdmpc",
            "vqbet",
        ]),
    )
    actions_per_chunk: int = field(default=50)
    policy_device: Literal["cpu", "cuda"] = field(
        default="cuda", validator=base_validators.in_(["cpu", "cuda"])
    )
    dataset_info_file: Optional[str] = field(default=None)
    rename_map: Dict[str, str] = field(default=Factory(dict))
    _features: Dict = field(
        default=Factory(dict)
    )  # Created in the component if missing
    _actions: Optional[Dict] = field(default=None)
    _image_keys: Optional[List] = field(default=None)
    _joint_keys: Optional[List] = field(default=None)

    def __attrs_post_init__(self):
        if self.dataset_info_file:
            lerobot_features = build_lerobot_features_from_dataset_info(
                self.dataset_info_file
            )
            self._features = lerobot_features["features"]
            self._actions = lerobot_features["actions"]
            self._image_keys = lerobot_features["image_keys"]
            self._joint_keys = self._features["observation.state"]["names"]

    def _get_init_params(self):
        return {
            "checkpoint": self.checkpoint,
            "policy_type": self.policy_type,
            "features": self._features,
            "actions_per_chunk": self.actions_per_chunk,
            "device": self.policy_device,
            "rename_map": self.rename_map,
        }
