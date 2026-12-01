"""What this package adds to the web UI of sugarcoat: the elements of its message
types in the browser, and its own routes in the API."""

import asyncio
import json
import struct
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

INPUT_ELEMENTS = {}


async def _send_frames(websocket, outbox: asyncio.Queue) -> None:
    """Send the frames queued for a client of the voice websocket, as they come.

    :param websocket: The websocket of the client
    :param outbox: The frames to send, each as the message the websocket takes
    """
    while True:
        await websocket.send(await outbox.get())


def voice_routes(ui_node) -> List:
    """The routes this package adds to the API of the UI node: a websocket to talk
    with the robot in real time, served at ``/api/agents/voice``.

    One client talks at a time: the one that asks for the microphone with
    ``?talk=1`` while it is free. Its audio goes to the `Audio` input of the UI,
    and it gets the audio of the `Audio` output of the UI. Every client gets the
    voice signals.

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
        text = json.dumps({
            "kind": msg.kind,
            "turn_id": msg.turn_id,
            "complete": msg.complete,
            "text": msg.text,
        })
        for loop, outbox in list(outboxes.values()):
            loop.call_soon_threadsafe(
                outbox.put_nowait, {"type": "websocket.send", "text": text}
            )

    VoiceSignals(ui_node, on_signal)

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
        try:
            async for frame in websocket.iter_bytes():
                if publisher:
                    publisher.publish(frame, done=False, **stream)
        finally:
            sender.cancel()
            del outboxes[websocket]
            if publisher:
                talker = None
                ui_node.remove_output_listener(speaker, on_piece)
                # The stream of the microphone ends when the talker leaves
                publisher.publish(b"", done=True, **stream)

    return [WebSocketRoute("/voice", voice)]
