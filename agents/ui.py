"""What this package adds to the web UI of sugarcoat: the elements of its message
types in the browser, and its own routes in the API. The scripts of the elements
are in the `static` folder."""

import asyncio
import json
import struct
from functools import partial
from typing import Any, Dict, List, cast

from .ros import (
    Audio,
    Decision,
    Detections,
    Detections3D,
    DetectionsMultiSource,
    PointsOfInterest,
    RGBD,
    StreamingString,
    String,
    Trackings,
    Video,
)
from .utils.voice_signals import VoiceSignals

try:
    from ros_sugar.ui_node.elements import (
        _out_image_element,
        _log_text_element,
        replace_text_in_logging_card,
    )
except ModuleNotFoundError:
    # The browser UI is an optional install. Without it the elements are not
    # used, only the routes, which the API serves on its own
    _out_image_element = _log_text_element = replace_text_in_logging_card = cast(
        Any, None
    )


def _log_streaming_string_element(logging_card, output: Dict, data_src: str):
    """Render StreamingString output in the logging card.

    ``output["data"]`` is the full text of the current stream, so the open
    entry's text is replaced on each update rather than appended. A done stream
    closes its entry, so the next stream starts a new one.
    """
    if getattr(logging_card.children[-1], "id", None) == "streaming-text":
        replace_text_in_logging_card(
            logging_card, output["data"], target_id="streaming-text"
        )
    elif output["data"]:
        _log_text_element(logging_card, output["data"], data_src, id="streaming-text")
    else:
        return logging_card  # an empty stream has nothing to show
    if output["done"]:
        logging_card.children[-1].id = "text"
    return logging_card


OUTPUT_ELEMENTS = {
    StreamingString: _log_streaming_string_element,
    Detections: _out_image_element,
    Trackings: _out_image_element,
    DetectionsMultiSource: _out_image_element,
    PointsOfInterest: _out_image_element,
    RGBD: _out_image_element,
    Video: _out_image_element,
    # 3D detections dont have an image; displayed as text
    Detections3D: _log_text_element,
    # an answer is displayed as text
    Decision: _log_text_element,
}


def _in_audio_element(topic_name: str, **_):
    """The input of an `Audio` topic. A button to send a recording, and one to talk
    with the robot in real time"""
    from fasthtml.common import Button, P
    from monsterui.all import AT, DivCentered, DivHStacked, UkIcon

    return DivCentered(
        DivHStacked(
            P("Send audio: "),
            Button(
                UkIcon(icon="mic"),
                id=topic_name,
                onclick="startAudioRecording(this)",  # in the UI's audio_manager.js
                cls=f"{AT.primary} uk-icon-button",
                uk_tooltip="title: Record; pos: left",
            ),
            Button(
                UkIcon(icon="audio-lines"),
                onclick="agentsVoice.start(this)",  # in static/voice.js
                cls=f"{AT.primary} uk-icon-button",
                title="Talk",
            ),
        ),
        cls="no-drag agents-voice-input",
    )


INPUT_ELEMENTS = {Audio: _in_audio_element}


async def _send_frames(websocket, outbox: asyncio.Queue) -> None:
    """Send the frames queued for a client of the voice websocket, as they come.

    :param websocket: The websocket of the client
    :param outbox: The frames to send, each as the message the websocket takes
    """
    while True:
        await websocket.send(await outbox.get())


async def _publish_frames(inbox: asyncio.Queue, publisher, **stream) -> None:
    """Publish the audio of the client that has the microphone, as it comes.

    Frames that come together are published as one piece to not saturate the queue

    :param inbox: The frames received from the client
    :param publisher: The publisher of the `Audio` input of the UI
    :param stream: The format of the stream, as the publisher takes it
    """
    while True:
        piece = await inbox.get()
        while not inbox.empty():
            piece += inbox.get_nowait()
        publisher.publish(piece, done=False, **stream)
        # Half the time between two frames
        await asyncio.sleep(0.016)


def _send_to_all(outboxes: Dict, **message) -> None:
    """Queue a message for every client of the voice websocket.

    :param outboxes: Of each client, its event loop and the frames to send it
    :param message: The message, sent as JSON
    """
    text = json.dumps(message)
    for loop, outbox in list(outboxes.values()):
        loop.call_soon_threadsafe(
            outbox.put_nowait, {"type": "websocket.send", "text": text}
        )


def _send_text(ui_node, outboxes: Dict, name: str, source: str) -> None:
    """Send the latest text of an output of the UI to every client of the voice
    websocket, as a caption of the talk.

    :param ui_node: The UI node
    :param outboxes: Of each client, its event loop and the frames to send it
    :param name: The name of the topic of the text
    :param source: The name of the component the text is from
    """
    content = ui_node.get_latest_output(name)
    # A streamed text comes with whether it is done
    text, done = (
        (content["data"], content["done"])
        if isinstance(content, dict)
        else (content, True)
    )
    if text:
        _send_to_all(outboxes, topic=name, source=source, text=text, done=done)


def voice_routes(ui_node) -> List:
    """The routes this package adds to the API of the UI node: a websocket to talk
    with the robot in real time, served at ``/api/agents/voice``.

    One client talks at a time: the one that asks for the microphone with
    ``?talk=1`` while it is free. Its audio goes to the `Audio` input of the UI,
    and it gets the audio of the `Audio` output of the UI. Every client gets the
    voice signals, and the texts of the outputs of the UI as captions.

    :param ui_node: The UI node
    :return: The routes, none when the UI has no `Audio` topic
    """
    from starlette.routing import WebSocketRoute

    # The audio topics given to the UI
    microphone, speaker = (
        next((topic.name for topic in topics or [] if topic.msg_type is Audio), None)
        for topics in (ui_node.out_topics, ui_node.in_topics)
    )
    # Without audio in the UI there is nothing to talk over
    if microphone is None and speaker is None:
        return []

    outboxes: Dict = {}  # of each client, its event loop and the frames to send it
    talker = None  # the client that has the microphone

    def on_signal(msg) -> None:
        _send_to_all(
            outboxes,
            kind=msg.kind,
            turn_id=msg.turn_id,
            complete=msg.complete,
            text=msg.text,
        )

    VoiceSignals(ui_node, on_signal)
    # Send the texts given to the UI as the captions of the talk
    components = (ui_node.system_info or {}).get("components", {})
    for name in (
        topic.name
        for topic in ui_node.in_topics or []
        if topic.msg_type in (String, StreamingString)
    ):
        source = next(
            (
                component
                for component, info in components.items()
                if name in (topic["name"] for topic in info["out_topics"])
            ),
            name,
        )
        ui_node.add_output_listener(
            name, partial(_send_text, ui_node, outboxes, name, source)
        )

    async def voice(websocket) -> None:
        nonlocal talker
        await websocket.accept()
        loop = asyncio.get_running_loop()
        outbox: asyncio.Queue = asyncio.Queue()
        # Only a client that asks for the microphone while it is free gets it
        asks = websocket.query_params.get("talk") == "1" and talker is None
        publisher = ui_node.publishers_dict.get(microphone) if asks else None

        def on_piece() -> None:
            msg = ui_node.callbacks[speaker].msg
            # A whole sound is not part of the conversation
            if msg.stream:
                header = struct.pack(
                    "<IIBBxx", msg.sample_rate, msg.turn_id, msg.channels, msg.done
                )
                loop.call_soon_threadsafe(
                    outbox.put_nowait,
                    {"type": "websocket.send", "bytes": header + msg.data.tobytes()},
                )

        if publisher:
            talker = websocket
            ui_node.add_output_listener(speaker, on_piece)
        # The first frame, ahead of any signal
        first = json.dumps({"talker": publisher is not None})
        outbox.put_nowait({"type": "websocket.send", "text": first})
        outboxes[websocket] = (loop, outbox)
        sender = asyncio.create_task(_send_frames(websocket, outbox))
        stream = {"sample_rate": 16000, "channels": 1, "stream": True}
        inbox: asyncio.Queue = asyncio.Queue()
        publishing = asyncio.create_task(_publish_frames(inbox, publisher, **stream))
        try:
            async for frame in websocket.iter_bytes():
                if publisher:
                    inbox.put_nowait(frame)
        finally:
            sender.cancel()
            publishing.cancel()
            del outboxes[websocket]
            if publisher:
                talker = None
                ui_node.remove_output_listener(speaker, on_piece)
                # The stream of the microphone ends when the talker leaves
                rest = b"".join(inbox.get_nowait() for _ in range(inbox.qsize()))
                publisher.publish(rest, done=True, **stream)

    return [WebSocketRoute("/voice", voice)]
