"""A voice agent that sees, to talk with in real time from the web UI.

It hears the microphone of the browser, answers with a vision-language model that
gets the camera's picture with every question, and speaks in the browser. The
speech models run on this machine and the components run in their own processes.

- Open the web UI and press the talk button of the audio input. Its card shows the
  talk and its texts, next to the camera.
- The person can talk over the agent. Short words such as "okay" or "mm-hmm"
  leave it talking, anything else stops it.

It needs an Ollama server with the model named below, the ``ptts`` package for
the voice model (``pip install ptts``) and a camera that publishes on
``image_raw``. To talk on the robot's own microphone and loudspeaker instead, see
``realtime_voice_conversation.py``.

Usage:
    python3 examples/conversational_agent_with_audio.py
"""

from agents.clients import OllamaClient
from agents.components import MLLM, SpeechToText, TextToSpeech
from agents.config import MLLMConfig, SpeechToTextConfig, TextToSpeechConfig
from agents.models import OllamaModel
from agents.ros import (
    VOICE_SIGNALS_TOPIC,
    Action,
    Event,
    Launcher,
    Topic,
    VoiceSignal,
)

audio = Topic(name="audio0", msg_type="Audio")
camera = Topic(name="image_raw", msg_type="Image")
# What the person said and what the agent answers, with the turn they belong to
speech = Topic(name="speech", msg_type="StreamingString")
reply = Topic(name="reply", msg_type="StreamingString")
# The agent's voice, as a stream for the browser
voice_out = Topic(name="voice_out", msg_type="Audio")

# Hears the microphone of the browser as a stream on its topic, a local model
# turns the speech into text
listener = SpeechToText(
    inputs=[audio],
    outputs=[speech],
    config=SpeechToTextConfig(
        enable_local_model=True,
        enable_vad=True,
        listen_on_device=False,
        # The text so far is published at every pause of this length
        interim_transcripts=True,
        pause_duration_ms=96,
    ),
    trigger=audio,
    component_name="listener",
)

# Answers about what the camera sees, sentence by sentence, and keeps the conversation
assistant = MLLM(
    inputs=[speech, camera],
    outputs=[reply],
    model_client=OllamaClient(
        OllamaModel(name="assistant_model", checkpoint="gemma4:latest", think=False)
    ),
    config=MLLMConfig(
        stream=True,
        chat_history=True,
        # The answer is prepared from the text at a pause, and spoken when the
        # turn ends with that text
        interim_generation=True,
    ),
    trigger=speech,
    component_name="assistant",
)
assistant.set_system_prompt(
    "You are a helpful robot talking with a person. The picture is what your "
    "camera sees right now. Your answers are spoken aloud, so reply in one or two "
    "short plain sentences, with no lists, symbols or emoji. If the person only "
    "tells you to stop, wait or be quiet, reply with just 'Okay.'"
)

# Speaks in the browser. The small Phonon model runs on one CPU core
voice = TextToSpeech(
    inputs=[reply],
    outputs=[voice_out],
    config=TextToSpeechConfig(
        enable_local_model=True,
        device_local_model="cpu",
        local_model_path="gradium/phonon-31m-en",
        play_on_device=False,
        stream_output=True,
    ),
    trigger=reply,
    component_name="voice",
)

# The speaker stops when the listener says that the person interrupts
signals = Topic(name=VOICE_SIGNALS_TOPIC, msg_type="VoiceSignal")
stop_speaking = Action(method=voice.stop_playback)

launcher = Launcher()
launcher.add_pkg(
    components=[listener, assistant, voice],
    package_name="automatika_embodied_agents",
    multiprocessing=True,
    events_actions={Event(signals.msg.kind == VoiceSignal.INTERRUPTED): stop_speaking},
)
# The page shows the camera, the talk with its texts, and takes the microphone
launcher.enable_ui(inputs=[audio], outputs=[camera, voice_out, speech, reply])
launcher.bringup()
