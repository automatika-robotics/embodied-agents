import queue
import re
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from math import ceil
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from ..clients.model_base import ModelClient
from ..config import SpeechToTextConfig
from ..ros import (
    ActionReturnType,
    Audio,
    MutuallyExclusiveCallbackGroup,
    StreamingString,
    String,
    Topic,
    VoiceSignal,
    component_action,
)
from ..utils import (
    VADStatus,
    load_model,
    load_model_archive,
    load_model_repo,
    validate_func_args,
)
from ..utils.local_models import default_local_model
from ..utils.voice_signals import VoiceSignals
from .component_base import ComponentRunType
from .model_component import ModelComponent


class SpeechToText(ModelComponent):
    """
    This component takes in audio input and outputs a text representation of the audio using Speech-to-Text models (e.g. Whisper). With VAD enabled, the start and the end of each turn of the user are published as `VoiceSignal` messages on the `voice_signals` topic.

    :param inputs: The input topics for the STT.
        This should be a list of Topic objects, limited to Audio type.
    :type inputs: list[Topic]
    :param outputs: The output topics for the STT.
        This should be a list of Topic objects, String and StreamingString types are
        handled automatically. A StreamingString carries the id of the user's turn,
        the time its speech ended and, with speaker recognition, the speaker's name.
    :type outputs: list[Topic]
    :param model_client: The model client for the STT.
        This should be an instance of ModelClient. Optional if ``enable_local_model`` is set to True in the config.
    :type model_client: Optional[ModelClient]
    :param config: The configuration for the STT.
        This should be an instance of SpeechToTextConfig. If not provided, defaults to SpeechToTextConfig().
    :type config: Optional[SpeechToTextConfig]
    :param trigger: The trigger value or topic for the STT.
        This can be a single Topic object, a list of Topic objects.
    :type trigger: Union[Topic, list[Topic], float]
    :param component_name: The name of the STT component. This should be a string.
    :type component_name: str

    Example usage:
    ```python
    audio_topic = Topic(name="audio", msg_type="Audio")
    text_topic = Topic(name="text", msg_type="String")
    config = SpeechToTextConfig(enable_vad=True)
    model = Whisper(name="whisper")
    model_client = ModelClient(model=model)
    stt_component = SpeechToText(
        inputs=[audio_topic],
        outputs=[text_topic],
        model_client=model_client,
        config=config,
        component_name='stt_component'
    )
    ```

    Example usage with local model:
    ```python
    audio_topic = Topic(name="audio", msg_type="Audio")
    text_topic = Topic(name="text", msg_type="String")
    config = SpeechToTextConfig(enable_local_model=True, enable_vad=True)
    stt_component = SpeechToText(
        inputs=[audio_topic],
        outputs=[text_topic],
        config=config,
        trigger=audio_topic,
        component_name='local_stt'
    )
    ```
    """

    @validate_func_args
    def __init__(
        self,
        *,
        inputs: List[Topic],
        outputs: List[Topic],
        model_client: Optional[ModelClient] = None,
        config: Optional[SpeechToTextConfig] = None,
        trigger: Union[Topic, List[Topic]],
        component_name: str,
        **kwargs,
    ):
        self.config: SpeechToTextConfig = config or SpeechToTextConfig()
        self.allowed_inputs = {"Required": [Audio]}
        self.handled_outputs = [String, StreamingString]

        if isinstance(trigger, float):
            raise TypeError(
                "SpeechToText component cannot be started as a timed component"
            )

        if not model_client and not self.config.enable_local_model:
            raise TypeError(
                "SpeechToText component requires a model_client or enable_local_model=True in SpeechToTextConfig."
            )

        self.model_client = model_client
        self._turn = 0  # id of the last turn heard
        self._signals: Optional[VoiceSignals] = None  # voice signals sent and heard
        self._replying = False  # from the end of a turn until its reply stops
        self._speaking = False  # while the speaker says it is speaking a reply
        self._undecided = 0  # turn started over a reply and not yet judged
        self._before_reply = False  # whether it started before the reply was spoken
        self._speech_start = 0  # sample at which the speech being heard started
        self._frames = b""  # audio of a stream that is not yet a whole block
        # the last voice check of speech over a reply (turn, second check)
        self._voice_checked = (0, False)
        self.speaker_recognizer = None  # loaded at activation, if enabled

        super().__init__(
            inputs,
            outputs,
            model_client,
            self.config,
            trigger,
            component_name,
            **kwargs,
        )
        # Run triggers one at a time to hear the pieces of a stream in order
        self.callback_group = MutuallyExclusiveCallbackGroup()

    def custom_on_configure(self):
        """Custom configuration"""
        # deploy local STT if enabled
        if not self.model_client and self.config.enable_local_model:
            self._deploy_local_model()

        super().custom_on_configure()

    def custom_on_activate(self):
        """Custom activation"""
        # Start turn ids  from the clock, so they do not repeat after a restart
        self._turn = int(time.time())
        self._frames = b""

        # Activate component
        super().custom_on_activate()

        # If VAD is enabled, start a listening stream on a separate thread
        if self.config.enable_vad:
            from ..utils.voice import VADIterator

            self.event = threading.Event()
            self.queue = queue.Queue()
            self.vad_iterator = VADIterator(
                model_path=load_model("silero_vad", self.config.vad_model_path),
                threshold=self.config.vad_threshold,
                sample_rate=self.config._sample_rate,
                min_silence_duration_ms=self.config.min_silence_duration_ms,
                pause_duration_ms=self.config.pause_duration_ms,
                # with turn model, short silnces are turn checked
                max_silence_duration_ms=self.config.max_silence_duration_ms
                if self.config.enable_turn_detection
                else None,
                speech_pad_ms=self.config.speech_pad_ms,
                ncpu=self.config.ncpu_vad,
                device=self.config.device_vad,
                mute_while_agent_speaks=self.config.mute_while_agent_speaks,
            )
            self.speech_buffer = deque(
                maxlen=int(
                    self.config._sample_rate
                    * self.config.speech_buffer_max_len
                    / (1000 * self.config._block_size)
                )
            )
            if self.config.enable_wakeword:
                from ..utils.voice import WakeWordSpotter

                wakeword_model_path = (
                    load_model_archive("wakeword_kws", self.config.wakeword_model_path)
                    if self.config.wakeword_model_path.startswith((
                        "http://",
                        "https://",
                    ))
                    else load_model_repo(
                        "wakeword_kws", self.config.wakeword_model_path
                    )
                )

                self.wake_word = WakeWordSpotter(
                    model_path=wakeword_model_path,
                    phrase=self.config.wakeword_phrase,
                    threshold=self.config.wakeword_threshold,
                    sample_rate=self.config._sample_rate,
                    ncpu=self.config.ncpu_wakeword,
                    device=self.config.device_wakeword,
                )
                self.wake_word_triggered = False
            else:
                # Buffer for audio just before the start of speech
                self.lead_buffer = deque(
                    maxlen=ceil(
                        self.config._sample_rate
                        * self.config.speech_pad_ms
                        / (1000 * self.config._block_size)
                    )
                )

            # start transcription on a different thread
            self.utterances = queue.Queue()
            self.paused_speech = None  # the speech up to the user's last pause
            self.turn_detector = None
            if self.config.enable_turn_detection:
                from ..utils.voice import TurnDetector

                self.turn_detector = TurnDetector(
                    load_model("smart_turn", self.config.turn_model_path)
                )
            # start speaker recognition if enabled
            if self.config.enable_speaker_recognition:
                from ..utils.voice import SpeakerRecognizer

                self.speaker_recognizer = SpeakerRecognizer(
                    model_path=load_model(
                        "speaker_embedding", self.config.speaker_model_path
                    ),
                    speakers=self.config.speakers,
                    speakers_file=self.config.speakers_file,
                    threshold=self.config.speaker_threshold,
                    sample_rate=self.config._sample_rate,
                    ncpu=self.config.ncpu_speaker,
                    device=self.config.device_speaker,
                )
            self.transcription_thread = threading.Thread(
                target=self._transcribe_utterances, daemon=True
            )
            self.transcription_thread.start()

            # for signalling when the user starts speaking and hearing when the
            # agent reply starts and stops
            self._signals = VoiceSignals(self, self._voice_signal_callback)

            # start listening thread
            self.listening_thread = threading.Thread(
                target=self._process_audio, daemon=True
            )
            self.listening_thread.start()

    def custom_on_deactivate(self):
        # If VAD is enabled, stop the listening stream thread
        if self.config.enable_vad:
            self.event.set()
            self.queue.put(None)  # wake the listening thread
            if self.listening_thread:
                self.listening_thread.join()
            self.utterances.put(None)
            self.transcription_thread.join()
            if self._signals:
                self._signals.close()
                self._signals = None

        # Deactivate component
        super().custom_on_deactivate()

    def _deploy_local_model(self):
        """Deploy local STT model on demand."""
        if self.local_model is not None:
            return  # already deployed
        from ..utils.local_stt import LocalSTT

        self.local_model = LocalSTT(
            model_path=load_model_repo(
                "local_stt",
                self.config.local_model_path
                or default_local_model(
                    "stt",
                    self.config.device_local_model,
                    logger_name=self.node_name,
                ),
            ),
            device=self.config.device_local_model,
            ncpu=self.config.ncpu_local_model,
            sample_rate=self.config._sample_rate,
            language=self.config.language or "en",
            model_options=self.config.local_model_options,
        )

    def __stream_callback(
        self, indata: bytes, frames: int, _, status
    ) -> Tuple[bytes, int]:
        """Stream callback function for processing audio

        :param indata:
        :type indata: np.ndarray
        :param frames:
        :type frames: int
        :param _:
        :param status:
        :type status: sd.CallbackFlags
        :rtype: None
        """
        assert frames == self.config._block_size
        if status:
            self.get_logger().warning(f"Status: {status}")
        try:
            import pyaudio
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                "enable_vad configuration for SpeechToText component requires pyaudio module to be installed. Please install it with `pip install pyaudio`"
            ) from e
        self._hear_block(indata)
        return indata, pyaudio.paContinue

    def _hear_block(self, indata: bytes) -> None:
        """Take a block of audio into the listening pipeline, from the device or
        from a stream on the input topic

        :param indata: A block of `_block_size` 16-bit samples
        """
        np_frames = np.frombuffer(indata, dtype=np.int16).astype(np.float32)
        vad_output = self.vad_iterator(np_frames)

        # Speech longer than `interrupt_after_ms` interrupts a reply without
        # waiting for its words
        if vad_output is VADStatus.START:
            self._speech_start = self.vad_iterator.current_sample
        length = self.vad_iterator.speech_end - self._speech_start
        longest = self.config.interrupt_after_ms * self.config._sample_rate / 1000
        if self._undecided and length > longest:
            self._judge_by_length(self._undecided)

        # if wake word is enabled then store speech when its triggered
        if self.config.enable_wakeword:
            # feed the keyword spotter until the wake phrase is detected
            if not self.wake_word_triggered:
                if detected := self.wake_word.process(np_frames):
                    self.get_logger().debug(f"Wake phrase detected: {detected}")
                    self.wake_word_triggered = True
                    self._signal_user_started()
            if self.wake_word_triggered:
                self.speech_buffer.append(indata)

        # otherwise store speech when vad is triggered
        elif self.vad_iterator.triggered:
            # The speech starts with the audio kept in lead buffer
            self.speech_buffer.extend(self.lead_buffer)
            self.lead_buffer.clear()
            self.speech_buffer.append(indata)

        # or keep the last audio while nobody speaks
        else:
            self.lead_buffer.append(indata)

        # add vad status outputs to queue
        if vad_output:
            self.queue.put_nowait(vad_output)

    def _process_audio(self) -> None:
        """Process the audio heard on the device, or as a stream on the input topic"""

        # clear event and queue
        self.queue.queue.clear()
        self.event.clear()

        stream = audio_interface = None
        # Open the microphone, unless the audio comes on the input topic
        if self.config.listen_on_device:
            try:
                import pyaudio
            except ModuleNotFoundError as e:
                raise ModuleNotFoundError(
                    "enable_vad configuration for SpeechToText component requires pyaudio module to be installed. Please install it with `pip install pyaudio`"
                ) from e
            # Create an interface to PortAudio
            audio_interface = pyaudio.PyAudio()

            stream = audio_interface.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.config._sample_rate,
                frames_per_buffer=self.config._block_size,
                input=True,
                start=True,
                input_device_index=self.config.device_audio,
                stream_callback=self.__stream_callback,  # type: ignore
            )

        while True:
            vad_output = self.queue.get()
            self.__process_vad_output(vad_output)
            if self.event.is_set():
                if stream and audio_interface:
                    stream.stop_stream()
                    stream.close()
                    audio_interface.terminate()
                break
        self.event.wait()

    def __process_vad_output(self, vad_output: VADStatus):
        """Process VAD Status"""
        if vad_output is VADStatus.START:
            self.get_logger().debug("Speech started")
            self._turn += 1
            if not self.config.enable_wakeword:
                self._signal_user_started()
        elif vad_output is VADStatus.ONGOING:
            self.get_logger().debug("Speech ongoing")
        elif vad_output is VADStatus.PAUSE:
            # start transcription at a pause (in case the turn ends there)
            if self.speech_buffer:
                self.paused_speech = self.speech_buffer.copy()
                self.utterances.put((self.paused_speech, self._turn, None))
                self._detect_turn_end(self.paused_speech)
        elif vad_output is VADStatus.RESUME:
            # The user went on so ignore pause as turn includes more speech
            self.paused_speech = None
        elif vad_output is VADStatus.END:
            # Send audio when speech finishes
            self.get_logger().debug("Speech ended")
            if self.config.enable_wakeword:
                self.wake_word_triggered = False
                # fresh spotter stream so stale audio does not linger
                self.wake_word.reset()
            # Only send to STT if there is buffered speech
            if self.speech_buffer:
                self._replying = True
                # Hand the speech over with a new buffer for the next speech
                speech = self.speech_buffer
                self.speech_buffer = deque(maxlen=speech.maxlen)
                # speech upto last pause if pause was a turn
                self.utterances.put((
                    self.paused_speech or speech,
                    self._turn,
                    self.get_ros_time(),
                ))
                self.paused_speech = None
                # The turn is over
                if self._signals:
                    self._signals.publish(VoiceSignal.TURN_ENDED, self._turn)

    def _detect_turn_end(self, speech: deque) -> None:
        """Ask the turn model whether the user's turn is over at this pause"""
        if not self.turn_detector:
            return
        samples = np.frombuffer(b"".join(speech), dtype=np.int16)
        over = self.turn_detector(samples.astype(np.float32))
        # The user may have gone on speaking while the model ran
        if over and self.vad_iterator.paused:
            self.vad_iterator.turn_over = True

    def _signal_user_started(self) -> None:
        """Publish that the user started speaking. If the reply to their last
        turn is awaited they interrupt it. If it is being spoken, whether they
        do is judged from the length of their speech or from its words. With
        `ignore_unknown_speakers` they interrupt an awaited reply only once
        their voice is known"""
        if not self._signals:
            return
        self._signals.publish(VoiceSignal.USER_STARTED, self._turn)
        if not self._replying:
            return
        # check if only known voices need to be gated on
        gated = self.config.ignore_unknown_speakers and self.speaker_recognizer
        # Interrupt after the wake phrase, or when reply not spoken yet or
        # known voices gate doesnt apply
        if self.config.enable_wakeword or not (self._speaking or gated):
            self._signals.publish(VoiceSignal.INTERRUPTED, self._turn)
        else:
            self._undecided = self._turn
            self._before_reply = not self._speaking

    def _signal_decision(self, turn: int, dismissed: bool) -> None:
        """Publish, once, that a turn the user started over a reply interrupts
        it, or that it is dismissed and the reply goes on.

        :param turn: The turn judged
        :param dismissed: Whether the turn is a non-interrupting phrase
        """
        if turn != self._undecided or not self._signals:
            return
        self._undecided = 0
        self._signals.publish(
            VoiceSignal.TURN_CANCELLED if dismissed else VoiceSignal.INTERRUPTED, turn
        )

    def _judge_by_length(self, turn: int) -> None:
        """Judge a turn whose speech over a reply is longer than
        `interrupt_after_ms`: it interrupts the reply. With
        `ignore_unknown_speakers` it does so only if its voice is known, and a
        voice still not known after two seconds of speech no longer holds the
        reply back.

        :param turn: The turn judged
        """
        recognizer = self.speaker_recognizer
        if not self.config.ignore_unknown_speakers or recognizer is None:
            self._signal_decision(turn, dismissed=False)
            return
        # NOTE: The voice of the speech so far is checked twice. Now and once
        # more after two seconds of speech
        spoken = self.vad_iterator.speech_end - self._speech_start
        waited = spoken > 2 * self.config._sample_rate  # check for 2 seconds
        if self._voice_checked == (turn, waited):
            return
        # 2 seconds have elapsed
        self._voice_checked = (turn, waited)
        speech = np.frombuffer(b"".join(self.speech_buffer), dtype=np.int16)

        def check():
            if recognizer(speech.astype(np.float32), turn):
                self._signal_decision(turn, dismissed=False)
            # The turn is judged again when it ends
            elif waited and self._signals:
                self._signals.publish(VoiceSignal.TURN_CANCELLED, turn)

        # run check in a seperate thread to not block the callback
        threading.Thread(target=check, daemon=True).start()

    def _voice_signal_callback(self, msg) -> None:
        """Keep track of whether a reply is awaited or being spoken"""
        if msg.kind == VoiceSignal.AGENT_STARTED:
            self._replying = self._speaking = True
        elif msg.kind == VoiceSignal.AGENT_STOPPED:
            self._speaking = False
            # A reply cut short by a later turn leaves that turn's reply awaited
            self._replying = not msg.complete and 0 < msg.turn_id < self._turn
        self.vad_iterator.agent_speaking = self._speaking

    def _transcribe_utterances(self) -> None:
        """Transcribes the user's speech at a pause and at the end of a turn, one at
        a time and in order, and publishes the transcript when the turn has ended or
        at a pause."""
        heard, transcript, speaker = None, None, ""
        recognition = ThreadPoolExecutor(max_workers=1)
        # A turn made up only of non-interrupting phrases
        phrases = [
            phrase.strip().lower().rstrip(".!?,;:")
            for phrase in self.config.non_interrupting_phrases
            if phrase.strip()
        ]
        only_phrases = re.compile(
            rf"(?:(?:{'|'.join(map(re.escape, phrases))})(?:[\s.,!?;:]+|$))+"
        )
        while (utterance := self.utterances.get()) is not None:
            speech, turn, ended = utterance
            # Speech that was transcribed at its pause is not transcribed again
            if speech is not heard:
                heard, transcript = speech, None
                # The speaker is recognized while their speech is transcribed
                recognized = self.speaker_recognizer and recognition.submit(
                    self.speaker_recognizer,
                    np.frombuffer(b"".join(speech), dtype=np.int16).astype(np.float32),
                    turn,
                )
                if inference_input := self._create_input(speech=speech):
                    transcript = self._call_inference(inference_input)
                speaker = recognized.result() if recognized else ""
            # get any unknown speakers if they are set to be ignored
            unknown = (
                self.config.ignore_unknown_speakers
                and self.speaker_recognizer is not None
                and not speaker
            )
            # NOTE: An undecided turn is judged at its end, or at a pause if it
            # started before the reply was spoken and its voice is known
            if turn == self._undecided and (
                ended or (self._before_reply and not unknown)
            ):
                # leave the reply alone with non-interrupting phrases
                said = (transcript or {}).get("output") or ""
                dismissed = unknown or (
                    not self._before_reply
                    and bool(phrases and only_phrases.fullmatch(said.strip().lower()))
                )
                self._signal_decision(turn, dismissed)
                if dismissed:
                    continue
            if ended and transcript and not unknown:
                self._publish(transcript, turn_id=turn, stamp=ended, speaker=speaker)
            # At a pause send the text so far, unless the user has gone on or
            # the turn is yet to be judged
            elif (
                self.config.interim_transcripts
                and transcript
                and transcript["output"]
                and speech is self.paused_speech
                and turn != self._undecided
                and not unknown
            ):
                for publisher in self.publishers_dict.values():
                    if publisher.output_topic.msg_type is StreamingString:
                        publisher.publish(
                            transcript["output"],
                            done=False,
                            turn_id=turn,
                            speaker=speaker,
                        )
        recognition.shutdown()

    @component_action(
        description={
            "type": "function",
            "function": {
                "name": "enroll_speaker",
                "description": (
                    "Remember the voice of the person who spoke last under a name, "
                    "so that they are recognized when they speak again. Use it when "
                    "someone gives their name and asks to be remembered."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "The person's name"}
                    },
                    "required": ["name"],
                },
            },
        }
    )
    def enroll_speaker(self, name: str) -> ActionReturnType:
        """Enroll the person who spoke the last turn under a name, from that turn
        and the turns before it in the same voice. Enrolling them again, after they
        have spoken more, adds to what is known of their voice. Kept in
        `speakers_file` if it is set.

        :param name: The person's name
        :return: Whether they were enrolled, and a message
        :rtype: ActionReturnType
        """
        if not self.speaker_recognizer:
            return False, "Speaker recognition is not enabled"
        if not (turns := self.speaker_recognizer.enroll(name)):
            return False, "Nobody has spoken since the last enrollment"
        return True, f"Enrolled {name} from {turns} turn(s) of their speech"

    @component_action(
        description={
            "type": "function",
            "function": {
                "name": "forget_speaker",
                "description": (
                    "Forget the voice of a person, so that they are no longer "
                    "recognized when they speak."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "The person's name"}
                    },
                    "required": ["name"],
                },
            },
        }
    )
    def forget_speaker(self, name: str) -> ActionReturnType:
        """Forget a person who was enrolled. One given in `speakers` is enrolled
        again at the next start.

        :param name: The person's name
        :return: Whether they were forgotten, and a message
        :rtype: ActionReturnType
        """
        if not self.speaker_recognizer:
            return False, "Speaker recognition is not enabled"
        if not self.speaker_recognizer.forget(name):
            return False, f"Nobody is enrolled as {name}"
        return True, f"Forgot {name}"

    def _handle_websocket_streaming(self):
        """Not used -- audio is not streamed to the model."""
        pass

    def _create_input(self, *_, **kwargs) -> Optional[Dict[str, Any]]:
        """Create inference input for SpeechToText models
        :param args:
        :param kwargs:
        :rtype: dict[str, Any]
        """

        if self.config.enable_vad and (speech := kwargs.get("speech")) is not None:
            query = b"".join(speech)
        elif trigger := kwargs.get("topic"):
            query = self.trig_callbacks[trigger.name].get_output()
            if query is None or len(query) == 0:
                return None
            # Keep the topic and msg of the sound for data recording when enabled
            self._call_inputs = [(trigger.name, self.trig_callbacks[trigger.name].msg)]
        else:
            self.get_logger().error(
                "Trigger topic not found. SpeechToText component needs to be given a valid trigger topic."
            )
            return None

        return {
            "query": query,
            **self.inference_params,
        }

    def _execution_step(self, *args, **kwargs):
        """_execution_step.

        :param args:
        :param kwargs:
        """
        # Handle streaming audio topics (similar to stream from device)
        msg = kwargs.get("msg")
        if msg is not None and msg.stream:
            if not self.config.enable_vad or self.config.listen_on_device:
                self.log_once(
                    "stream_not_heard",
                    "A stream on the input topic is only heard with `enable_vad` "
                    "set to True and `listen_on_device` set to False",
                )
                return
            # Drop audio that arrives while stt is not active
            if not self._signals:
                return
            if (msg.sample_rate, msg.channels) != (self.config._sample_rate, 1):
                self.log_once(
                    "stream_format",
                    f"A stream of {msg.sample_rate} Hz with {msg.channels} channels "
                    f"is not heard, it has to be {self.config._sample_rate} Hz mono",
                    level="error",
                )
                return
            # Cut the stream into blocks (as coming from device)
            frames = self._frames + msg.data.tobytes()
            size = 2 * self.config._block_size
            while len(frames) >= size:
                self._hear_block(frames[:size])
                frames = frames[size:]
            # the rest waits for the next piece, unless the stream ends here
            self._frames = b"" if msg.done else frames
            return

        # Handle non streaming audio from topics
        if self.run_type is ComponentRunType.EVENT and (trigger := kwargs.get("topic")):
            self.get_logger().debug(f"Received trigger on topic {trigger.name}")
            # Increase turn id as audio from a topic is a turn of its own
            self._turn += 1
            kwargs["turn_id"] = self._turn
        else:
            return None

        # create inference input
        inference_input = self._create_input(*args, **kwargs)
        if not inference_input:
            self.get_logger().warning("Input not received, not calling model inference")
            return

        # call model inference
        result = self._call_inference(inference_input)
        if result:
            # publish inference result
            self._publish(
                result, turn_id=kwargs.get("turn_id", 0), stamp=kwargs.get("stamp")
            )

    def _warmup(self):
        """Warm up and stat check"""
        from pathlib import Path

        with open(
            str(Path(__file__).parents[1] / Path("resources/test.wav")), "rb"
        ) as file:
            file_bytes = file.read()

        inference_input = {"query": file_bytes, **self.inference_params}

        # Run inference once to warm up and once to measure time
        if self.model_client:
            self.model_client.inference({**inference_input})
        elif hasattr(self, "local_model"):
            self.local_model(inference_input)

        start_time = time.time()
        if self.model_client:
            result = self.model_client.inference(inference_input)
        elif hasattr(self, "local_model"):
            result = self.local_model(inference_input)
        else:
            result = None
        elapsed_time = time.time() - start_time

        if result:
            self.get_logger().warning(f"Model Output: {result['output']}")
            self.get_logger().warning(
                f"Approximate Inference time: {elapsed_time} seconds"
            )
            self.get_logger().warning(
                f"RTF: {elapsed_time / 2}"  # audio length, 2 seconds
            )
        else:
            self.get_logger().error("Model inference failed during warmup.")
