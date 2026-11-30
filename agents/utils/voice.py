from typing import Dict, Optional, List, Union
from typing import Callable
from collections import deque
import json
import logging
import threading
from pathlib import Path

import numpy as np
from .utils import VADStatus

try:
    import onnxruntime as ort
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        """enable_vad and enable_wakeword in SpeechToText component requires onnxruntime to be installed. Please install them with `pip install onnxruntime` or `pip install onnxruntime-gpu` for cpu or gpu based deployment.

        For Jetson devices you can download the pre-built ONNX runtime wheels corresponding to your Jetpack version at https://elinux.org/Jetson_Zoo#ONNX_Runtime"""
    ) from e


def _get_onnx_providers(device: str, model: str) -> List[str]:
    """Check for available providers"""
    available = ort.get_available_providers()
    logger = logging.getLogger(model)

    if device == "cuda":
        if "CUDAExecutionProvider" not in available:
            logger.warning(
                f"CUDA is not available for {model}. Ensure the correct CUDA/cuDNN versions are installed and install ONNX Runtime with `pip install onnxruntime-gpu`. Switching to CPU runtime."
            )
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    if device == "tensorrt":
        if "TensorrtExecutionProvider" not in available:
            logger.warning(
                f"Tensorrt is not available for {model}. Ensure the correct CUDA/cuDNN versions are installed and install ONNX Runtime with TensorRT support. Switching to CPU runtime."
            )
        return [
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]

    return ["CPUExecutionProvider"]


class VADIterator:
    """Adapted from https://github.com/snakers4/silero-vad/blob/master/src/silero_vad/utils_vad.py
    Check out https://github.com/snakers4/silero-vad
    Citation:
        @misc{Silero VAD,
          author = {Silero Team},
          title = {Silero VAD: pre-trained enterprise-grade Voice Activity Detector (VAD), Number Detector and Language Classifier},
          year = {2024},
          publisher = {GitHub},
          journal = {GitHub repository},
          howpublished = {https://github.com/snakers4/silero-vad},
          commit = {insert_some_commit_here},
          email = {hello@silero.ai}
        }

    """

    def __init__(
        self,
        model_path: str,
        threshold: float = 0.5,
        sample_rate: int = 16000,
        min_silence_duration_ms: int = 1000,
        pause_duration_ms: int = 200,
        max_silence_duration_ms: Optional[int] = None,
        speech_pad_ms: int = 30,
        ncpu: int = 1,
        device: str = "cpu",
        mute_while_agent_speaks: bool = False,
    ):
        self.threshold = threshold

        self.sample_rate = np.array(sample_rate).astype(np.int64)

        # Initialize the ONNX model
        sessionOptions = ort.SessionOptions()
        sessionOptions.intra_op_num_threads = ncpu
        sessionOptions.inter_op_num_threads = 1

        providers = _get_onnx_providers(device, "VAD")
        self.model = ort.InferenceSession(
            model_path, sess_options=sessionOptions, providers=providers
        )

        # State variable required by vad model
        self._state = np.zeros((2, 1, 128)).astype("float32")
        # The model takes each block with the 64 samples before it (at 16 kHz)
        self._context = np.zeros((1, 64), dtype=np.float32)

        self.min_silence_samples = sample_rate * min_silence_duration_ms / 1000
        self.pause_samples = sample_rate * pause_duration_ms / 1000
        # speech ends after max silence, or after min silence once turn detected
        # Both are the same if no max silence is given
        self.max_silence_samples = (
            sample_rate * (max_silence_duration_ms or min_silence_duration_ms) / 1000
        )
        self.speech_pad_samples = sample_rate * speech_pad_ms / 1000

        # Manage echo cancellation
        self.agent_speaking = False  # flag marking that agent started speaking
        # keep the last seconds of agent's speech to check max dB of it
        self._own_voice: deque = deque(maxlen=15 * sample_rate // 512)
        # fallback flag, when set, no speech starts while the agent speaks
        self.mute_while_agent_speaks = mute_while_agent_speaks

        self.reset_states()

    def reset_states(self):
        self.triggered = False
        self.paused = False
        self.turn_over = False
        self.speech_end = 0
        self.current_sample = 0

    def __call__(self, x_np_32: np.ndarray) -> Optional[VADStatus]:
        """
        :param x_np_32: A block of 32 ms of audio (512 samples at 16 kHz), as
            int16-scale float32 samples
        """
        block = np.concatenate([self._context, x_np_32[None,] / 32768], axis=1)
        self._context = block[:, -self._context.shape[1] :]
        self.current_sample += x_np_32.shape[0]

        ort_inputs = {
            "input": block,
            "state": self._state,
            "sr": self.sample_rate,
        }
        out, self._state = self.model.run(None, ort_inputs)
        speech_prob = out.squeeze()

        # Check whether the incoming speech is the user's of agents own echo
        if self.agent_speaking and not self.triggered:
            speech = speech_prob >= self.threshold
            level = np.sqrt(np.mean(x_np_32**2))
            # unless muted, user speech must be 3 dB louder than the agent's own
            # voice, of which at least a second (32 blocks) must have been heard
            if not (
                speech
                and not self.mute_while_agent_speaks
                and len(self._own_voice) >= 32
                and level >= 1.41 * max(self._own_voice)
            ):
                # otherwise the block is the agent's own voice, remember its level
                self._own_voice.append(level if speech else 0.0)
                return None

        if speech_prob >= self.threshold:
            # Silence is counted from the end of the last block of speech
            self.speech_end = self.current_sample
            if not self.triggered:
                self.triggered = True
                return VADStatus.START
            if self.paused:
                self.paused = self.turn_over = False
                return VADStatus.RESUME

        elif (speech_prob < self.threshold - 0.15) and self.triggered:
            silence = self.current_sample - self.speech_end
            if silence >= (
                self.min_silence_samples if self.turn_over else self.max_silence_samples
            ):
                self.triggered = self.paused = self.turn_over = False
                return VADStatus.END
            # when the silence reaches its length, report a pause
            if silence >= self.pause_samples and not self.paused:
                self.paused = True
                return VADStatus.PAUSE
            return VADStatus.ONGOING

        return None


class TurnDetector:
    """Tells from the sound of the user's speech whether their turn is over, with
    the Smart Turn model. Check out https://github.com/pipecat-ai/smart-turn
    """

    def __init__(self, model_path: str):
        sessionOptions = ort.SessionOptions()
        sessionOptions.intra_op_num_threads = 1
        sessionOptions.inter_op_num_threads = 1
        self.model = ort.InferenceSession(
            model_path, sess_options=sessionOptions, providers=["CPUExecutionProvider"]
        )

        # The model takes the log-mel features of Whisper for 8 seconds at 16 kHz:
        # 25 ms windows every 10 ms through 80 mel filters on the Slaney scale
        self._samples = 8 * 16000
        self._window = np.hanning(401)[:-1]
        mel = np.linspace(0, 15 + 27 * np.log(8) / np.log(6.4), 82)
        edges = np.where(
            mel < 15, 200 * mel / 3, 1000 * np.exp(np.log(6.4) / 27 * (mel - 15))
        )
        slopes = edges[None, :] - np.linspace(0, 8000, 201)[:, None]
        widths = np.diff(edges)
        self._filters = np.maximum(
            0, np.minimum(-slopes[:, :-2] / widths[:-1], slopes[:, 2:] / widths[1:])
        ) * (2 / (edges[2:] - edges[:-2]))

    def __call__(self, speech: np.ndarray) -> bool:
        """
        :param speech: The user's turn up to now at 16 kHz, as int16-scale
            float32 samples
        """
        # The end of the speech, after silence if it is shorter than the model takes
        audio = np.zeros(self._samples, dtype=np.float32)
        speech = speech[-self._samples :] / 32768
        audio[self._samples - len(speech) :] = speech
        audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)

        frames = np.lib.stride_tricks.sliding_window_view(
            np.pad(audio.astype(np.float64), 200, mode="reflect"), 400
        )[:-1:160]
        power = np.abs(np.fft.rfft(frames * self._window)) ** 2
        features = np.log10(np.maximum(power @ self._filters, 1e-10))
        features = (np.maximum(features, features.max() - 8) + 4) / 4

        probability = self.model.run(
            None, {"input_features": features.T[None].astype(np.float32)}
        )[0]
        return bool(np.asarray(probability).squeeze() > 0.5)


class WakeWordSpotter:
    """
    Open-vocabulary wake word detection using sherpa-onnx's streaming
    KeywordSpotter (default, a small zipformer transducer).

    The wake phrase is plain text, encoded into the bundle's BPE tokens at
    load time, so it can be changed in the config without training a
    per-phrase classifier. Audio is fed block by block (same int16-scale
    float convention as VADIterator) and a detection returns the phrase.
    """

    def __init__(
        self,
        model_path: str,
        phrase: Union[str, List[str]] = "ok robot",
        threshold: float = 0.25,
        score: float = 2.0,
        sample_rate: int = 16000,
        ncpu: int = 1,
        device: str = "cpu",
    ):
        try:
            import sherpa_onnx
            import sentencepiece  # noqa: F401 — used when encoding the phrase
        except ImportError as e:
            raise ImportError(
                "Wake word detection requires sherpa-onnx and sentencepiece. "
                "Install them with: pip install sherpa-onnx sentencepiece"
            ) from e

        model_dir = Path(model_path)

        def find(patterns: List[str]) -> Optional[str]:
            for pattern in patterns:
                for match in sorted(model_dir.glob(pattern)):
                    return str(match)
            return None

        encoder = find(["encoder*.onnx", "*encoder*.onnx"])
        decoder = find(["decoder*.onnx", "*decoder*.onnx"])
        joiner = find(["joiner*.onnx", "*joiner*.onnx"])
        tokens = find(["tokens.txt"])
        if not all([encoder, decoder, joiner, tokens]):
            raise FileNotFoundError(
                f"Could not find a sherpa-onnx keyword spotting bundle in "
                f"'{model_path}'. Expected encoder/decoder/joiner onnx files "
                "and tokens.txt (e.g. sherpa-onnx-kws-zipformer-gigaspeech-3.3M)."
            )

        phrases = [phrase] if isinstance(phrase, str) else list(phrase)
        keywords_file = self._build_keywords_file(model_dir, phrases)

        self._sample_rate = sample_rate
        self._spotter = sherpa_onnx.KeywordSpotter(
            tokens=tokens,
            encoder=encoder,
            decoder=decoder,
            joiner=joiner,
            keywords_file=keywords_file,
            keywords_threshold=threshold,
            keywords_score=score,
            num_threads=ncpu,
            provider="cuda" if device == "cuda" else "cpu",
        )
        self._stream = self._spotter.create_stream()

    @staticmethod
    def _build_keywords_file(model_dir: Path, phrases: List[str]) -> str:
        """Encode wake phrases into the bundle's BPE tokens and write the
        keywords file sherpa expects (one line per phrase: tokens @phrase)."""
        bpe_model = None
        for match in sorted(model_dir.glob("*.model")):
            bpe_model = str(match)
            break
        if bpe_model is None:
            raise FileNotFoundError(
                f"No BPE model (bpe.model) found in '{model_dir}' — required "
                "to encode custom wake phrases for this bundle."
            )
        try:
            import sentencepiece as spm
        except ImportError as e:
            raise ImportError(
                "Encoding wake phrases requires sentencepiece. "
                "Install it with: pip install sentencepiece"
            ) from e

        sp = spm.SentencePieceProcessor()
        sp.load(bpe_model)

        # read the token vocabulary to verify the casing convention
        vocab = set()
        with open(model_dir / "tokens.txt", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if parts:
                    vocab.add(parts[0])

        lines = []
        for phrase in phrases:
            pieces = None
            for candidate in (phrase.upper(), phrase, phrase.lower()):
                encoded = sp.encode_as_pieces(candidate)
                if encoded and all(p in vocab for p in encoded):
                    pieces = encoded
                    break
            if pieces is None:
                raise ValueError(
                    f"The wake phrase '{phrase}' cannot be encoded with this "
                    "bundle's tokens — check that the phrase language matches "
                    "the keyword spotting model."
                )
            # NOTE: sherpa's keywords parser splits on whitespace. The display
            # label after @ must not contain spaces
            label = phrase.replace(" ", "_")
            lines.append(f"{' '.join(pieces)} @{label}")

        keywords_file = model_dir / "agents_keywords.txt"
        keywords_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return str(keywords_file)

    def process(self, x_np_32: np.ndarray) -> Optional[str]:
        """Feed an audio block and return the detected wake phrase, if any.

        :param x_np_32: int16-scale float32 samples (same convention as
            VADIterator)
        """
        self._stream.accept_waveform(self._sample_rate, x_np_32 / 32768.0)
        detected = None
        while self._spotter.is_ready(self._stream):
            self._spotter.decode_stream(self._stream)
            result = self._spotter.get_result(self._stream)
            if result:
                detected = result
                # reset so the same stream can detect again later
                self._spotter.reset_stream(self._stream)
        return detected

    def reset(self):
        """Start a fresh detection stream (e.g. at the end of a speech
        segment) so stale audio does not linger in the decoder state."""
        self._stream = self._spotter.create_stream()


class SpeakerRecognizer:
    """
    Tells who is speaking from their voice, among the people enrolled, with a
    sherpa-onnx speaker embedding model (default, NVIDIA's TitaNet small).

    A person is enrolled from recordings of their voice, or from the turns they
    just spoke. Speech gets the name of the enrolled person its voice is most
    like, if it is alike enough.
    """

    def __init__(
        self,
        model_path: str,
        speakers: Dict[str, Union[str, List[str]]],
        speakers_file: Optional[str] = None,
        threshold: float = 0.35,
        sample_rate: int = 16000,
        ncpu: int = 1,
        device: str = "cpu",
    ):
        try:
            import sherpa_onnx
        except ImportError as e:
            raise ImportError(
                "Speaker recognition requires sherpa-onnx. "
                "Install it with: pip install sherpa-onnx"
            ) from e
        from .local_tts import _load_voice_wav

        self._sample_rate = sample_rate
        self._threshold = threshold
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=model_path, num_threads=ncpu, provider=device
            )
        )
        self._enrolled = sherpa_onnx.SpeakerEmbeddingManager(self._extractor.dim)
        # people are enrolled and forgotten while speech is recognized
        self._lock = threading.Lock()
        # the voices of the last turns heard, by turn
        self._heard: Dict[int, List[float]] = {}
        self._enrolled_turn = 0  # last turn somebody was enrolled from

        # the voices of the people given at the start and those enrolled at runtime
        self._given: Dict[str, List[List[float]]] = {}
        for name, recordings in speakers.items():
            if isinstance(recordings, str):
                recordings = [recordings]
            self._given[name] = [
                self._embed(*_load_voice_wav(path)) for path in recordings
            ]
        self._file = speakers_file
        self._learned: Dict[str, List[List[float]]] = {}
        if speakers_file and Path(speakers_file).exists():
            self._learned = json.loads(Path(speakers_file).read_text())
        for name in {**self._given, **self._learned}:
            self._enroll(name)

    def _embed(self, samples: np.ndarray, sample_rate: int) -> List[float]:
        """The embedding of the voice in the samples (float32 in [-1, 1])"""
        stream = self._extractor.create_stream()
        stream.accept_waveform(sample_rate, samples)
        stream.input_finished()
        return self._extractor.compute(stream)

    def _enroll(self, name: str) -> None:
        """Enroll a person from all their voices, in place of what was enrolled
        under their name, or only remove them when they have none left"""
        voices = self._given.get(name, []) + self._learned.get(name, [])
        with self._lock:
            self._enrolled.remove(name)
            if voices:
                self._enrolled.add(name, voices)

    def _save(self) -> None:
        """Keep the people enrolled while running in the file, if one is given"""
        if self._file:
            Path(self._file).write_text(json.dumps(self._learned))

    def __call__(self, speech: np.ndarray, turn: int) -> str:
        """
        :param speech: The user's speech as int16-scale float32 samples (same
            convention as VADIterator)
        :param turn: The id of the user's turn the speech is of
        :returns: The name of the speaker, empty when the voice is not alike
            enough to that of an enrolled person
        """
        voice = self._embed(speech / 32768, self._sample_rate)
        with self._lock:
            # Keep voice for enrolling the speaker
            self._heard[turn] = voice
            if len(self._heard) > 8:  # only keep last 8 turns
                del self._heard[min(self._heard)]
            return self._enrolled.search(voice, self._threshold)

    def enroll(self, name: str) -> int:
        """Enroll the speaker of the last turn heard, from that turn and the
        turns before it that are in the same voice. A person already enrolled
        under the name gets these voices added to theirs.

        :returns: The number of turns enrolled from, 0 when nobody has spoken
            since the last enrollment
        """
        with self._lock:
            # NOTE: Somebody must have spoken since the last enrollment
            if max(self._heard, default=0) <= self._enrolled_turn:
                return 0
            self._enrolled_turn = max(self._heard)
            voices = {
                turn: np.asarray(voice) / np.linalg.norm(voice)
                for turn, voice in self._heard.items()
            }
            last = voices[self._enrolled_turn]
            same = [t for t, voice in voices.items() if voice @ last >= self._threshold]
            self._learned.setdefault(name, []).extend(
                self._heard.pop(turn) for turn in same
            )
        self._enroll(name)
        self._save()
        return len(same)

    def forget(self, name: str) -> bool:
        """
        :returns: Whether the person was enrolled
        """
        voices = self._given.pop(name, []) + self._learned.pop(name, [])
        self._enroll(name)
        self._save()
        return bool(voices)
