import base64
import queue
import socket
import threading
import time
from collections.abc import Iterator
from io import BytesIO
from typing import Any, Dict, List, Optional, Union

from ..clients import RoboMLRESPClient, RoboMLWSClient
from ..clients.model_base import ModelClient
from ..config import TextToSpeechConfig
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
from ..utils import load_model_repo, validate_func_args
from ..utils.local_models import default_local_model
from ..utils.voice_signals import VoiceSignals
from .component_base import ComponentRunType
from .model_component import ModelComponent


class TextToSpeech(ModelComponent):
    """
    This component takes in text input and outputs an audio representation of the text using TTS models (e.g. TransformersTTS). The generated audio can be played using any audio playback device available on the agent. When it is, the start and end of each reply are published as `VoiceSignal` messages on the `voice_signals` topic.

    :param inputs: The input topics for the TTS.
        This should be a list of Topic objects, limited to String type.
    :type inputs: list[Topic]
    :param outputs: Optional output topics for the TTS.
        This should be a list of Topic objects, Audio type is handled automatically.
    :type outputs: list[Topic]
    :param model_client: The model client for the TTS.
        This should be an instance of ModelClient. Optional if ``enable_local_model`` is set to True in the config.
    :type model_client: Optional[ModelClient]
    :param config: The configuration for the TTS.
        This should be an instance of TextToSpeechConfig. If not provided, it defaults to TextToSpeechConfig()
    :type config: Optional[TextToSpeechConfig]
    :param trigger: The trigger value or topic for the TTS.
        This can be a single Topic object or a list of Topic objects.
    :type trigger: Union[Topic, list[Topic]]
    :param component_name: The name of the TTS component. This should be a string.
    :type component_name: str

    Example usage:
    ```python
    text_topic = Topic(name="text", msg_type="String")
    audio_topic = Topic(name="audio", msg_type="Audio")
    config = TextToSpeechConfig(play_on_device=True)
    model_client = ModelClient(model=TransformersTTS(name="tts"))
    tts_component = TextToSpeech(
        inputs=[text_topic],
        outputs=[audio_topic],
        model_client=model_client,
        config=config,
        component_name='tts_component'
    )
    ```

    Example usage with local model:
    ```python
    text_topic = Topic(name="text", msg_type="String")
    config = TextToSpeechConfig(enable_local_model=True, play_on_device=True)
    tts_component = TextToSpeech(
        inputs=[text_topic],
        config=config,
        trigger=text_topic,
        component_name='local_tts'
    )
    ```
    """

    @validate_func_args
    def __init__(
        self,
        *,
        inputs: List[Topic],
        outputs: Optional[List[Topic]] = None,
        model_client: Optional[ModelClient] = None,
        config: Optional[TextToSpeechConfig] = None,
        trigger: Union[Topic, List[Topic]],
        component_name: str,
        **kwargs,
    ):
        self.config: TextToSpeechConfig = config or TextToSpeechConfig()
        self.allowed_inputs = {"Required": [[String, StreamingString]]}
        self.handled_outputs = [Audio]

        if isinstance(trigger, float):
            raise TypeError(
                "TextToSpeech component cannot be started as a timed component"
            )

        if not model_client and not self.config.enable_local_model:
            raise TypeError(
                "TextToSpeech component requires a model_client or enable_local_model=True in TextToSpeechConfig."
            )

        self.model_client = model_client

        super().__init__(
            inputs,
            outputs,
            model_client,
            self.config,
            trigger,
            component_name,
            **kwargs,
        )
        # Run triggers one at a time to process texts in order
        self.callback_group = MutuallyExclusiveCallbackGroup()

    def custom_on_configure(self):
        # deploy local TTS if enabled
        if not self.model_client and self.config.enable_local_model:
            self._deploy_local_model()
        # Configure component
        super().custom_on_configure()

        # Setup separate thread for turning texts to audio
        self._texts = queue.Queue()
        self._synthesis_thread: Optional[threading.Thread] = None
        self._thread_lock = threading.Lock()
        self._stops = 0  # times stop playback was called
        self._turn = 0  # turn of the last text received
        self._stopped_before = 0  # texts of turns before this one are dropped
        self._held_before = 0  # turn the user is speaking, earlier replies wait
        self._resume = threading.Event()  # set when a waiting reply may go on

        self._signals: Optional[VoiceSignals] = None  # for sending voice signals
        self._reply_turn: Optional[int] = None  # turn of the reply being spoken
        self._reply_text = ""  # the part of that reply spoken so far
        self._reply_lock = threading.Lock()

        # If play_on_device is enabled, start a playing stream on a separate thread
        if self.config.play_on_device:
            self._incoming_queue = queue.Queue()
            self._stop_event = threading.Event()
            self._playback_thread: Optional[threading.Thread] = None

            if self.config.stream_to_ip and self.config.stream_to_port:
                self.get_logger().info(
                    f"""UDP streaming configured for target {self.config.stream_to_ip}:{self.config.stream_to_port}. Stream can be played at the target machine with gstreamer or ffmpeg, audio format example with gstreamer is shown below:
        gst-launch-1.0 -v udpsrc port={self.config.stream_to_port} caps="audio/x-raw,format=F32LE,channels=1,rate=16000" ! queue ! audioconvert ! audioresample ! alsasink
        """
                )

        # Get bytes as output from server if using appropriate client
        if isinstance(self.model_client, (RoboMLWSClient, RoboMLRESPClient)):
            self.inference_params["get_bytes"] = True

    def custom_on_activate(self):
        # Empty the queues if last deactivation left anything in them
        queues = [self._texts]
        if self.config.play_on_device:
            queues.append(self._incoming_queue)
        for items in queues:
            with items.mutex:
                items.queue.clear()

        # Signal the start and end of the replies played on this device
        self._reply_turn = None
        streamed = isinstance(self.model_client, RoboMLWSClient) and self.config.stream
        # Only create the signals topic when playing on device
        if self.config.play_on_device and not (self.config.stream_to_ip or streamed):
            self._signals = VoiceSignals(self, self._voice_signal_callback)

        # Activate component
        super().custom_on_activate()

    def custom_on_deactivate(self):
        # Stop the synthesis thread
        self._stops += 1
        self._reply_stopped(complete=False)
        # Destroy the signals publisher
        with self._reply_lock:
            if self._signals:
                self._signals.close()
                self._signals = None
        self._texts.put(None)

        if self.config.play_on_device:
            # If play_on_device is enabled, stop the playing stream thread
            self._stop_event.set()
            self._resume.set()
            self._incoming_queue.put(None)

        # Deactivate component
        super().custom_on_deactivate()

    def _deploy_local_model(self):
        """Deploy local TTS model on demand."""
        if self.local_model is not None:
            return  # already deployed
        from ..utils.local_tts import LocalPhononTTS, LocalTTS, detect_model_family

        model_path = load_model_repo(
            "local_tts",
            self.config.local_model_path
            or default_local_model(
                "tts",
                self.config.device_local_model,
                logger_name=self.node_name,
            ),
        )
        options = self.config.local_model_options
        wrapper = (
            LocalPhononTTS
            if detect_model_family(model_path, options.get("model_type"))[0] == "phonon"
            else LocalTTS
        )
        self.local_model = wrapper(
            model_path=model_path,
            device=self.config.device_local_model,
            ncpu=self.config.ncpu_local_model,
            speaker_id=self.config.speaker_id,
            stream=self.config.stream,
            model_options=options,
        )
        self.inference_params = self.config.get_inference_params()

    def __get_audio_bytes(self, chunk: Union[bytes, str]) -> bytes:
        """Get audio bytes"""
        if isinstance(chunk, str):
            try:
                return base64.b64decode(chunk)
            except Exception as e:
                self.get_logger().error(f"Failed to decode base64 string: {e}")
                return b""
        else:
            return chunk

    def _signal(self, kind: int, turn: int, complete: bool = False, text: str = ""):
        """Publish a voice signal, called with the reply lock held.

        :param kind: Kind of signal, one of the kinds of VoiceSignal
        :param turn: The user's turn the reply belongs to
        :param complete: For AGENT_STOPPED, whether the reply was spoken to its end
        :param text: For AGENT_STOPPED, the part of the reply that was spoken
        """
        if self._signals:
            self._signals.publish(kind, turn, complete, text)

    def _reply_stopped(self, complete: bool):
        """Signal that the reply being spoken stopped, if one was being spoken.

        :param complete: Whether the reply was spoken to its end
        """
        with self._reply_lock:
            if self._reply_turn is not None:
                self._signal(
                    VoiceSignal.AGENT_STOPPED,
                    self._reply_turn,
                    complete,
                    self._reply_text,
                )
                self._reply_turn = None

    def _stream_audio_udp(self):
        """Streams audio chunks to a target IP and port over UDP."""
        # import package
        try:
            from soundfile import SoundFile
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                "UDP streaming for TextToSpeech component requires the soundfile module to be installed. Please install it with `pip install soundfile`"
            ) from e

        sock = None
        try:
            # Create socket
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

            while not self._stop_event.is_set():
                try:
                    # Wait for a new chunk with a timeout.
                    item = self._incoming_queue.get(
                        timeout=self.config.thread_shutdown_timeout
                    )
                    if item is None:
                        break
                except queue.Empty:
                    self.get_logger().debug(
                        f"No new audio for {self.config.thread_shutdown_timeout}s. "
                        "Gracefully shutting down UDP streaming thread."
                    )
                    break

                chunk, stops, *_ = item
                # skip chunks if new stop playback was called
                if stops != self._stops:
                    continue

                # change str to bytes if output is str
                output_bytes = self.__get_audio_bytes(chunk)
                if not output_bytes:
                    continue

                try:
                    with SoundFile(BytesIO(output_bytes)) as f:
                        # request float32 from soundfile
                        blocks = f.blocks(
                            self.config.block_size, dtype="float32", always_2d=True
                        )
                        for block in blocks:
                            if self._stop_event.is_set() or stops != self._stops:
                                break
                            # Convert to raw bytes (float32 LE)
                            byte_block = block.tobytes()
                            sock.sendto(
                                byte_block,
                                (self.config.stream_to_ip, self.config.stream_to_port),
                            )
                except Exception as e:
                    self.get_logger().error(
                        f"Error processing of streaming audio chunk: {e}"
                    )
                    continue
        finally:
            self.get_logger().debug("Cleaning up UDP streaming resources.")
            if sock:
                sock.close()
            self.get_logger().debug("UDP streaming thread has finished.")

    def _playback_audio_local(self):
        """Play audio on local device using blocking writes.

        Uses PyAudio in blocking output mode — ``stream.write()`` blocks
        until the hardware is ready, providing natural back-pressure
        """
        try:
            import pyaudio
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                "play_on_device local device configuration for TextToSpeech "
                "component requires soundfile and pyaudio modules to be "
                "installed. Please install them with `pip install soundfile pyaudio`"
            ) from e

        audio_interface = pyaudio.PyAudio()
        stream = None
        fmt = (0, 0)
        try:
            while not self._stop_event.is_set():
                try:
                    item = self._incoming_queue.get(
                        timeout=self.config.thread_shutdown_timeout
                    )
                    if item is None:
                        break
                except queue.Empty:
                    self.get_logger().debug(
                        f"No new audio for {self.config.thread_shutdown_timeout}s. "
                        "Gracefully shutting down playback thread."
                    )
                    break

                chunk, stops, turn, text = item
                # skip chunks if new stop playback was called
                if stops != self._stops:
                    continue

                # The reply was spoken to its end
                if chunk is None:
                    self._reply_stopped(complete=True)
                    continue

                output_bytes = self.__get_audio_bytes(chunk)
                try:
                    stream, fmt = self.__play_chunk(
                        output_bytes, audio_interface, stream, fmt, stops, turn, text
                    )
                except Exception as e:
                    self.get_logger().error(f"Error processing audio chunk: {e}")
        finally:
            self.__cleanup_audio(stream, audio_interface)

    def __play_chunk(
        self, audio_bytes, audio_interface, stream, fmt, stops, turn, text
    ):
        """Decode an audio chunk and write it to the PyAudio stream.

        Opens or recreates the stream if the audio format changed.

        :param audio_bytes: Raw audio file bytes (e.g. WAV)
        :param audio_interface: PyAudio instance
        :param stream: Current PyAudio stream or None
        :param fmt: Tuple of (sample_rate, channels) of the current stream
        :param stops: Times playback had been stopped when the audio was made
        :param turn: The user's turn the audio belongs to
        :param text: The text the audio starts to speak, empty for the rest of it
        :returns: Tuple of (stream, fmt) for reuse by the caller
        """
        from soundfile import SoundFile

        with SoundFile(BytesIO(audio_bytes)) as f:
            new_fmt = (f.samplerate, f.channels)
            if stream is None or new_fmt != fmt:
                if stream is not None:
                    stream.stop_stream()
                    stream.close()
                stream = self.__open_stream(audio_interface, new_fmt)
                fmt = new_fmt

            # Dont start a reply while the user speaks
            self.__wait_while_held(stops, turn)

            # The first sound of a reply, unless playback was stopped since
            with self._reply_lock:
                if stops != self._stops:
                    return stream, fmt
                if self._reply_turn is None:
                    self._reply_turn = turn
                    self._reply_text = ""
                    self._signal(VoiceSignal.AGENT_STARTED, turn)
                self._reply_text += text

            for block in f.blocks(
                self.config.block_size, dtype="float32", always_2d=True
            ):
                self.__wait_while_held(stops, turn)
                if self._stop_event.is_set():
                    break
                if stops != self._stops:
                    # Close the stream to drop the audio the device has not played
                    stream.close()
                    # Open a new one for the next reply
                    stream = self.__open_stream(audio_interface, fmt)
                    break
                stream.write(block.tobytes())

        return stream, fmt

    def __wait_while_held(self, stops: int, turn: int) -> None:
        """Wait while the user speaks over the reply to an earlier turn, until
        their speech is dismissed, they interrupt or playback is stopped.

        :param stops: Times playback had been stopped when the audio was made
        :param turn: The user's turn the audio belongs to
        """
        while (
            0 < turn < self._held_before
            and stops == self._stops
            and not self._stop_event.is_set()
        ):
            self._resume.wait()

    def __open_stream(self, audio_interface, fmt):
        """Open a PyAudio stream for playing audio of a sample rate and channels."""
        import pyaudio

        return audio_interface.open(
            format=pyaudio.paFloat32,
            channels=fmt[1],
            rate=fmt[0],
            output=True,
            frames_per_buffer=self.config.block_size,
            output_device_index=self.config.device,
        )

    @staticmethod
    def __cleanup_audio(stream, audio_interface):
        """Close PyAudio stream and terminate the audio interface."""
        if stream:
            try:
                stream.stop_stream()
                stream.close()
            except Exception:
                pass
        if audio_interface:
            try:
                audio_interface.terminate()
            except Exception:
                pass

    def _play(
        self,
        audio_chunk: Union[bytes, str, None],
        stops: int,
        turn: int = 0,
        text: str = "",
    ):
        """
        Adds a chunk of audio data to the playback queue. If the playback thread is not running, it will be started automatically.

        :param audio_chunk: Audio to play, or None for the end of a reply
        :param stops: Times playback had been stopped when the text of the audio
            arrived. The audio is dropped if playback was stopped since
        :param turn: The user's turn the audio belongs to
        :param text: The text the audio starts to speak, empty for the rest of it
        """
        self._incoming_queue.put((audio_chunk, stops, turn, text))

        # If the playback thread doesn't exist or isn't alive, start it.
        with self._thread_lock:
            if self._playback_thread is None or not self._playback_thread.is_alive():
                self.get_logger().debug(
                    "Playback thread is not active. Starting a new one."
                )
                self._stop_event.clear()
                # Decide which worker to start based on config
                is_streaming_configured = (
                    self.config.stream_to_ip and self.config.stream_to_port
                )
                if is_streaming_configured:
                    target_func = self._stream_audio_udp
                    thread_name = "TTS-UDP-Streamer"
                    self.get_logger().debug(
                        "Playback thread is not active. Starting a new UDP streaming thread."
                    )
                else:
                    target_func = self._playback_audio_local
                    thread_name = "TTS-Local-Playback"
                    self.get_logger().debug(
                        "Playback thread is not active. Starting a new local playback thread."
                    )

                # Create and start thread
                self._playback_thread = threading.Thread(
                    target=target_func, name=thread_name, daemon=True
                )
                self._playback_thread.start()

    @component_action(
        description={
            "type": "function",
            "function": {
                "name": "stop_playback",
                "description": "Stop audio playback and clear any pending audio.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }
    )
    def stop_playback(self) -> ActionReturnType:
        """
        Stops the audio being played and drops the audio waiting to be played,
        including what is still being made for a text that already arrived.
        Can be used to interrupt the audio playback through an event.
        """
        self.get_logger().info("Stop requested. Dropping the audio made so far.")
        self._stop(before=self._turn + 1)
        return True, "Playback stopped and pending audio cleared"

    def _stop(self, before: int) -> None:
        """Stop the audio being played and drop the audio and texts waiting.

        :param before: Texts of turns before this one that still arrive are dropped
        """
        self._stops += 1
        self._stopped_before = max(self._stopped_before, before)
        self._reply_stopped(complete=False)
        self._resume.set()

    def _voice_signal_callback(self, msg) -> None:
        """Hold the reply while the user speaks over it, go on if their speech
        is dismissed and stop when they interrupt"""
        if msg.kind == VoiceSignal.USER_STARTED:
            self._resume.clear()
            self._held_before = msg.turn_id
        elif msg.kind == VoiceSignal.TURN_CANCELLED:
            self._held_before = 0
            self._resume.set()
        elif msg.kind == VoiceSignal.INTERRUPTED:
            self._stop(before=msg.turn_id)

    @component_action(
        description={
            "type": "function",
            "function": {
                "name": "say",
                "description": "Convert text to speech and play it on the robot's speaker to say something out loud.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "The text to be spoken aloud.",
                        },
                    },
                    "required": ["text"],
                },
            },
        }
    )
    def say(self, text: str) -> ActionReturnType:
        """
            Say the input text.

            This method converts the input text to speech and plays the speech on device if play_on_device is set to True and publishes to Audio topics if any publishers have been provided to the component. Any current playback is stopped.

            The method can be invoked as an action consequence of an event. For example, the robot can say 'I am low on battery" when a low battery event gets triggered.

        :param text: The text to be spoken out loud.
        :type text: str
        """
        # Stop current playback if active, so new speech isn't queued
        # behind stale audio
        if (
            hasattr(self, "_playback_thread")
            and self._playback_thread
            and self._playback_thread.is_alive()
        ):
            self.stop_playback()
        self._execution_step(text=text)
        return True, "Text sent to speech"

    def _handle_websocket_streaming(self) -> Optional[List]:
        """Handle streaming output from a websocket client"""
        # TODO: Tie the audio to its text and send voice signals for it, once
        # a websocket server streams the audio of speech models and marks its end
        try:
            tokens = self.resp_queue.get(block=True)
            if self.config.play_on_device:
                self._play(tokens, self._stops)
            self._publish({"output": tokens})
        except Exception as e:
            self.get_logger().error(str(e))
            # raise a fallback trigger via health status
            self.health_status.set_fail_component()

    def _create_input(self, *_, **kwargs) -> Optional[Dict[str, Any]]:
        """Create inference input for TextToSpeech models
        :param args:
        :param kwargs:
        :rtype: dict[str, Any]
        """

        # set query as trigger
        if trigger := kwargs.get("topic"):
            query = self.trig_callbacks[trigger.name].get_output()
            if not query:
                return None
        elif text := kwargs.get("text"):
            query = text
        else:
            self.get_logger().error(
                "Trigger topic not found. TextToSpeech component needs to be given a valid trigger topic."
            )
            return None
        return {"query": query, **self.inference_params}

    def _execution_step(self, *args, **kwargs):
        """_execution_step.

        :param args:
        :param kwargs:
        """
        if self.run_type is ComponentRunType.EVENT and (trigger := kwargs.get("topic")):
            self.get_logger().debug(f"Received trigger on topic {trigger.name}")
        elif text := kwargs.get("text"):
            self.get_logger().debug(f"Received text: {text}")
        else:
            return None

        # Drop text of a turn that was stopped or interrupted
        msg = kwargs.get("msg")
        turn = getattr(msg, "turn_id", 0)
        if turn and turn < self._stopped_before:
            return
        self._turn = turn

        # A streamed reply ends at its text marked done
        done = getattr(msg, "done", True)

        # create inference input
        inference_input = self._create_input(*args, **kwargs)
        # An empty text marked done is the end of a streamed reply
        if not inference_input and not (getattr(msg, "stream", False) and done):
            self.get_logger().warning("Input not received, not calling model inference")
            return

        # Queue the text for audio synthesis, and the end of the reply after it
        if inference_input:
            self._texts.put((inference_input, self._stops, turn))
        if done:
            self._texts.put((None, self._stops, turn))
        with self._thread_lock:
            if self._synthesis_thread is None or not self._synthesis_thread.is_alive():
                self._synthesis_thread = threading.Thread(
                    target=self._synthesize_texts, name="TTS-Synthesis", daemon=True
                )
                self._synthesis_thread.start()

    def _synthesize_texts(self):
        """Turn the queued texts into audio, one at a time in the order they arrived."""
        while True:
            item = self._texts.get()
            if item is None:
                break
            inference_input, stops, turn = item
            if stops != self._stops:
                continue

            # The end of the reply follows its audio to playback
            if inference_input is None:
                if self.config.play_on_device:
                    self._play(None, stops, turn)
                continue

            # call model inference
            result = self._call_inference(inference_input)
            if result:
                output = result["output"]
                # Get text to send to playback with the first audio made for it
                text = inference_input["query"]
                # handle streaming local model generator of audio chunks
                if isinstance(output, Iterator):
                    for chunk in output:
                        if self.config.play_on_device:
                            self._play(chunk, stops, turn, text)
                            text = ""
                        self._publish({"output": chunk})
                else:
                    if self.config.play_on_device:
                        self._play(output, stops, turn, text)

                    # publish result
                    self._publish(result)

    def _warmup(self):
        """Warm up and stat check"""

        inference_input = {
            "query": "Add the sum to the product of these three.",
            **self.inference_params,
        }

        def _drain(result):
            # Consume streaming model generator
            if result and isinstance(result.get("output"), Iterator):
                for _ in result["output"]:
                    pass

        # Run inference once to warm up and once to measure time
        if self.model_client:
            self.model_client.inference(inference_input)
        elif hasattr(self, "local_model"):
            _drain(self.local_model(inference_input))

        start_time = time.time()
        if self.model_client:
            self.model_client.inference(inference_input)
        elif hasattr(self, "local_model"):
            _drain(self.local_model(inference_input))
        elapsed_time = time.time() - start_time

        self.get_logger().warning(f"Approximate Inference time: {elapsed_time} seconds")
        self.get_logger().warning(
            f"RTF: {elapsed_time / 2}"  # approx audio length, 2 seconds
        )
