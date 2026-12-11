"""A voice agent to talk with in real time.

It listens on the microphone, answers with an LLM and speaks on the loudspeaker.
The speech models run on this machine and the three components run in their own
processes.

- The listener publishes the text so far at every short pause and the LLM
  prepares its answer from it, so the answer starts right after the person
  stops speaking.
- The person can talk over the agent. Short words such as "okay" or "mm-hmm"
  leave it talking, anything else stops it, and the answer that was cut is
  remembered only as far as it was spoken.
- "Stop" or "wait" gets no more than an "Okay.", which the system prompt asks for.

It needs an Ollama server with the model named below, the ``ptts`` package for
the voice model (``pip install ptts``), a microphone and a loudspeaker. If the
agent hears itself and stops its own answers, set ``mute_while_agent_speaks`` in
the listener's config.

Usage:
    python3 examples/realtime_voice_conversation.py
"""

from agents.clients import OllamaClient
from agents.components import LLM, SpeechToText, TextToSpeech
from agents.config import LLMConfig, SpeechToTextConfig, TextToSpeechConfig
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
# What the person said and what the agent answers, with the turn they belong to
speech = Topic(name="speech", msg_type="StreamingString")
reply = Topic(name="reply", msg_type="StreamingString")

# Listens on the default microphone, a local model turns the speech into text
listener = SpeechToText(
    inputs=[audio],
    outputs=[speech],
    config=SpeechToTextConfig(
        enable_local_model=True,
        enable_vad=True,
        # The text so far is published at every pause of this length
        interim_transcripts=True,
        pause_duration_ms=96,
        # The words that leave the agent talking: the default ones and a few more
        non_interrupting_phrases=[
            *SpeechToTextConfig().non_interrupting_phrases,
            "hmm",
            "mm",
            "oh",
        ],
    ),
    trigger=audio,
    component_name="listener",
)

# Answers sentence by sentence and keeps the conversation
assistant = LLM(
    inputs=[speech],
    outputs=[reply],
    model_client=OllamaClient(
        OllamaModel(name="assistant_model", checkpoint="gemma4:latest", think=False)
    ),
    config=LLMConfig(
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
    "You are a helpful robot talking with a person. Your answers are spoken "
    "aloud, so reply in one or two short plain sentences, with no lists, "
    "symbols or emoji. When asked for a story or an explanation, tell it in "
    "about eight sentences. If the person only tells you to stop, wait or be "
    "quiet, reply with just 'Okay.'"
)

# Speaks on the default loudspeaker. The small Phonon model runs on one CPU core
voice = TextToSpeech(
    inputs=[reply],
    outputs=[],
    config=TextToSpeechConfig(
        enable_local_model=True,
        device_local_model="cpu",
        local_model_path="gradium/phonon-31m-en",
        play_on_device=True,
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
launcher.bringup()
