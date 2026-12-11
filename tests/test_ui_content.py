"""Tests for the content the UI serves for agents types."""

import asyncio
import base64
import importlib
import json
import struct
import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from agents.ros import Topic


def test_video_ui_content_is_the_last_frame_as_jpeg():
    """A client shows a video like an image, so it gets the last frame"""
    from agents.callbacks import VideoCallback
    from agents.ros import Video

    red = np.zeros((8, 8, 3), dtype=np.uint8)
    red[..., 0] = 255
    blue = np.zeros((8, 8, 3), dtype=np.uint8)
    blue[..., 2] = 255
    callback = VideoCallback(Topic(name="video", msg_type="Video"))
    callback.msg = Video.convert([red, blue])

    content = callback._get_ui_content()

    json.dumps(content)  # served as JSON by the UI API
    jpeg = np.frombuffer(base64.b64decode(content), dtype=np.uint8)
    frame = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)  # BGR
    assert frame[4, 4, 0] > 200 and frame[4, 4, 2] < 50


def test_trackings_ui_content_labels_each_box_with_its_track_id():
    """Tracks are shown on their image like detections, told apart by id"""
    from unittest.mock import patch

    from agents import callbacks
    from agents.callbacks import TrackingsCallback
    from agents.ros import Trackings

    image = np.zeros((32, 48, 3), dtype=np.uint8)
    callback = TrackingsCallback(Topic(name="tracks", msg_type="Trackings"))
    callback.msg = Trackings.convert(
        {
            "ids": [3, 7],
            "tracked_labels": ["person", "person"],
            "tracked_bboxes": [[1, 1, 10, 10], [20, 5, 30, 20]],
        },
        images=image,
    )

    with patch.object(
        callbacks,
        "draw_detection_bounding_boxes",
        wraps=callbacks.draw_detection_bounding_boxes,
    ) as draw:
        content = callback._get_ui_content()

    assert draw.call_args.args[2] == ["person #3", "person #7"]
    frame = cv2.imdecode(
        np.frombuffer(base64.b64decode(content), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    assert frame.shape == image.shape


def test_joint_state_ui_content_is_json_with_names():
    """Positions stay where Sugarcoat's JointState payload has them"""
    from sensor_msgs.msg import JointState as JointStateROS

    from agents.callbacks import JointStateCallback

    callback = JointStateCallback(Topic(name="joints", msg_type="JointState"))
    callback.msg = JointStateROS(
        name=["shoulder", "elbow"], position=[0.1, 0.2], velocity=[0.5, 0.0]
    )

    content = callback._get_ui_content()

    json.dumps(content)  # served as JSON by the UI API
    assert content == {
        "data": [0.1, 0.2],
        "names": ["shoulder", "elbow"],
        "velocities": [0.5, 0.0],
        "efforts": [],
    }


def test_audio_ui_content_is_the_sound_as_base64():
    """A client plays what it gets as a sound file"""
    from agents.callbacks import AudioCallback
    from agents.ros import Audio

    clip = b"RIFF" + bytes(range(64))
    callback = AudioCallback(Topic(name="voice", msg_type="Audio"))
    callback.callback(Audio.convert(clip))

    assert callback.get_output() == clip
    assert base64.b64decode(callback._get_ui_content()) == clip


def test_a_piece_of_a_stream_is_not_shown_as_a_sound_to_play():
    """The log would fill with players of a fraction of a second each"""
    from agents.callbacks import AudioCallback
    from agents.ros import Audio

    callback = AudioCallback(Topic(name="voice", msg_type="Audio"))
    callback.callback(Audio.convert(bytes(64), sample_rate=24000, stream=True))

    # the UI logs no empty content
    assert callback._get_ui_content() == ""


def test_a_recording_from_the_ui_becomes_a_whole_sound():
    """The UI sends a recording as a base64 string"""
    from agents.ros import Audio

    clip = b"RIFF" + bytes(range(64))
    msg = Audio.convert(base64.b64encode(clip).decode())

    assert bytes(msg.data) == clip
    assert not msg.stream and msg.done


def _chunk(text, done):
    from agents.ros import StreamingString

    return StreamingString.convert(text, stream=True, done=done)


def test_streaming_string_ui_content_says_when_the_stream_is_done():
    """A client can only tell a finished answer from a pause with the flag"""
    from agents.callbacks import StreamingStringCallback

    callback = StreamingStringCallback(Topic(name="answer", msg_type="StreamingString"))

    callback.callback(_chunk("Hello", done=False))
    assert callback._get_ui_content() == {"data": "Hello", "done": False}
    callback.callback(_chunk(" world", done=False))
    callback.callback(_chunk("", done=True))
    assert callback._get_ui_content() == {"data": "Hello world", "done": True}
    callback.callback(_chunk("Bye", done=False))
    assert callback._get_ui_content() == {"data": "Bye", "done": False}


def test_a_text_that_is_not_streamed_replaces_an_unfinished_one():
    """An interim transcript is whole, the text after it is not appended to it"""
    from agents.callbacks import StreamingStringCallback
    from agents.ros import StreamingString

    callback = StreamingStringCallback(Topic(name="heard", msg_type="StreamingString"))

    callback.callback(StreamingString.convert("Turn on", done=False))
    callback.callback(StreamingString.convert("Turn on the", done=False))
    assert callback._get_ui_content() == {"data": "Turn on the", "done": False}
    callback.callback(StreamingString.convert("Turn on the light.", done=True))
    assert callback._get_output(whole=True) == "Turn on the light."


def test_log_starts_a_new_entry_for_each_stream():
    """Streams that follow each other stay separate entries in the log"""
    pytest.importorskip("fasthtml")
    pytest.importorskip("monsterui")
    from fasthtml.common import to_xml
    from ros_sugar.ui_node.elements import initial_logging_card

    from agents.ui import _log_streaming_string_element

    card = initial_logging_card()
    for content in (
        {"data": "Hel", "done": False},
        {"data": "Hello", "done": True},
        {"data": "", "done": True},  # an empty stream
        {"data": "Bye", "done": True},
    ):
        card = _log_streaming_string_element(card, content, data_src="robot")

    log = to_xml(card)
    assert log.count('id="inner-text"') == 2
    assert "</strong>Hello</span>" in log and "</strong>Bye</span>" in log


def test_an_audio_input_can_be_recorded_or_talked_over():
    pytest.importorskip("fasthtml")
    pytest.importorskip("monsterui")
    from fasthtml.common import to_xml

    from agents.ros import Audio
    from agents.ui import INPUT_ELEMENTS

    element = to_xml(INPUT_ELEMENTS[Audio]("mic"))

    # the recording of the UI itself, sent to this topic
    assert 'id="mic"' in element and "startAudioRecording(this)" in element
    # the view of the talk opens in this element
    assert "agentsVoice.start(this)" in element and "agents-voice-input" in element


def test_the_scripts_of_the_voice_element_are_given_to_the_ui():
    from ros_sugar import UI_STATIC

    import agents.ros  # noqa: F401

    folder, scripts = UI_STATIC["agents"]
    assert scripts == ["voice.js", "voice_view.js"]
    # the page loads these two, which fetch the others
    for name in (*scripts, "voice_worklet.js", "voice.css"):
        assert (folder / name).is_file()
    assert "ext/agents/voice_worklet.js" in (folder / "voice.js").read_text()
    assert "ext/agents/voice.css" in (folder / "voice_view.js").read_text()


# ---------------------------------------------------------------------------
# The websocket to talk with the robot
# ---------------------------------------------------------------------------
class _UINode:
    """A fake UI node, with what the voice websocket uses of it"""

    def __init__(self, microphone=True):
        self.out_topics = [Topic(name="mic", msg_type="Audio")] if microphone else []
        self.in_topics = [
            Topic(name="answer", msg_type="String"),
            Topic(name="reply", msg_type="StreamingString"),
            Topic(name="voice", msg_type="Audio"),
        ]
        self.publishers_dict = {topic.name: MagicMock() for topic in self.out_topics}
        self.callbacks = {"voice": SimpleNamespace(msg=None)}
        self.listeners = {topic.name: [] for topic in self.in_topics}
        self.latest = {}  # of each text output, its content for the UI
        # the components of the recipe, as the launcher gives them to the UI node
        self.system_info = {
            "components": {
                "assistant": {"out_topics": [{"name": "reply"}]},
                "listener": {"out_topics": [{"name": "speech"}]},
            }
        }
        self.create_publisher = MagicMock()
        self.create_subscription = MagicMock()

    def add_output_listener(self, name, listener):
        self.listeners[name].append(listener)
        return True

    def remove_output_listener(self, name, listener):
        self.listeners[name].remove(listener)

    def get_latest_output(self, name):
        return self.latest.get(name)

    def speak(self, data, **fields):
        """The speaker publishes on the audio output of the UI"""
        from agents.ros import Audio

        self.callbacks["voice"].msg = Audio.convert(data, **fields)
        for listener in list(self.listeners["voice"]):
            listener()

    def write(self, name, content):
        """A text arrives on an output of the UI"""
        self.latest[name] = content
        for listener in list(self.listeners[name]):
            listener()

    def signal(self, kind, **fields):
        """A voice signal arrives"""
        from agents.ros import VoiceSignal

        hear = self.create_subscription.call_args.args[2]
        hear(VoiceSignal.convert(kind, **fields))

    @property
    def heard(self):
        """What was published on the audio input of the UI, as (data, fields)"""
        calls = self.publishers_dict["mic"].publish.call_args_list
        return [(call.args[0], call.kwargs) for call in calls]


def _voice_client(node):
    pytest.importorskip("httpx")
    pytest.importorskip("starlette")
    from starlette.applications import Starlette
    from starlette.testclient import TestClient

    from agents.ui import voice_routes

    return TestClient(Starlette(routes=voice_routes(node)))


def _wait_for(condition, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.005)
    return condition()


def test_the_talker_is_heard_as_a_stream_that_ends_when_they_leave():
    node = _UINode()
    samples = bytes(range(256)) * 4

    with _voice_client(node).websocket_connect("/voice?talk=1") as ws:
        assert ws.receive_json() == {"talker": True}
        ws.send_bytes(samples)

    stream = {"sample_rate": 16000, "channels": 1, "stream": True}
    assert _wait_for(lambda: node.heard and node.heard[-1][1]["done"])
    *pieces, last = node.heard
    # all of the audio, also what was not published yet when they left
    assert b"".join(data for data, _ in node.heard) == samples
    assert all(fields == {**stream, "done": False} for _, fields in pieces)
    assert last[1] == {**stream, "done": True}


def test_frames_that_come_together_are_published_as_one_piece():
    """A burst of pieces, as after a stall of the connection, would overflow the
    queue of the topic"""
    from agents.ui import _publish_frames

    publisher = MagicMock()
    burst = [bytes([n]) * 4 for n in range(40)]

    async def talk():
        inbox = asyncio.Queue()
        for frame in burst:
            inbox.put_nowait(frame)
        task = asyncio.create_task(_publish_frames(inbox, publisher, stream=True))
        await asyncio.sleep(0.005)
        # a frame right after a piece waits for what else may come
        inbox.put_nowait(b"next")
        assert publisher.publish.call_count == 1
        await asyncio.sleep(0.05)
        task.cancel()

    asyncio.run(talk())

    assert [call.args[0] for call in publisher.publish.call_args_list] == [
        b"".join(burst),
        b"next",
    ]
    assert publisher.publish.call_args.kwargs == {"stream": True, "done": False}


def test_every_piece_the_robot_says_reaches_the_talker_in_order():
    node = _UINode()
    stream = {"sample_rate": 24000, "stream": True, "turn_id": 4}

    with _voice_client(node).websocket_connect("/voice?talk=1") as ws:
        ws.receive_json()
        # pieces that come at once, as when a reply starts, and the end of the reply
        node.speak(b"\x01\x00", done=False, **stream)
        node.speak(b"a whole sound")
        node.speak(b"\x02\x00", done=False, **stream)
        node.speak(b"", done=True, **stream)
        frames = [ws.receive_bytes() for _ in range(3)]

    # the sample rate, the turn, the channels and the end mark, then the samples
    assert [(struct.unpack("<IIBBxx", f[:12]), f[12:]) for f in frames] == [
        ((24000, 4, 1, 0), b"\x01\x00"),
        ((24000, 4, 1, 0), b"\x02\x00"),
        ((24000, 4, 1, 1), b""),
    ]


def test_one_client_talks_and_every_client_gets_the_signals():
    from agents.ros import VoiceSignal

    node = _UINode()
    client = _voice_client(node)

    with client.websocket_connect("/voice?talk=1") as talker:
        assert talker.receive_json() == {"talker": True}
        with client.websocket_connect("/voice?talk=1") as watcher:
            assert watcher.receive_json() == {"talker": False}
            node.signal(
                VoiceSignal.AGENT_STOPPED, turn_id=4, text="Hello", complete=False
            )
            for ws in (talker, watcher):
                assert ws.receive_json() == {
                    "kind": VoiceSignal.AGENT_STOPPED,
                    "turn_id": 4,
                    "complete": False,
                    "text": "Hello",
                }
            # the one without the microphone is not heard
            watcher.send_bytes(b"\x01\x00")
    # the microphone is free again when the talker has left
    with client.websocket_connect("/voice?talk=1") as next_talker:
        assert next_talker.receive_json() == {"talker": True}

    assert _wait_for(lambda: len(node.heard) == 2)
    assert all(data == b"" for data, _ in node.heard)


def test_the_texts_given_to_the_ui_reach_every_client_as_captions():
    node = _UINode()
    client = _voice_client(node)

    with client.websocket_connect("/voice?talk=1") as talker:
        talker.receive_json()
        with client.websocket_connect("/voice") as watcher:
            watcher.receive_json()
            node.write("answer", "I see a red mug.")
            # a streamed text, as far as it is written
            node.write("reply", {"data": "I am", "done": False})
            node.write("reply", {"data": "", "done": True})
            node.write("reply", {"data": "I am well.", "done": True})
            for ws in (talker, watcher):
                # each under the component it is from, or its topic when none is
                assert [ws.receive_json() for _ in range(3)] == [
                    {
                        "topic": "answer",
                        "source": "answer",
                        "text": "I see a red mug.",
                        "done": True,
                    },
                    {
                        "topic": "reply",
                        "source": "assistant",
                        "text": "I am",
                        "done": False,
                    },
                    {
                        "topic": "reply",
                        "source": "assistant",
                        "text": "I am well.",
                        "done": True,
                    },
                ]


def test_nobody_gets_the_microphone_without_an_audio_input():
    node = _UINode(microphone=False)

    with _voice_client(node).websocket_connect("/voice?talk=1") as ws:
        assert ws.receive_json() == {"talker": False}


def test_there_is_no_voice_websocket_without_audio_in_the_ui():
    pytest.importorskip("starlette")
    from agents.ui import voice_routes

    node = _UINode(microphone=False)
    node.in_topics = [Topic(name="answer", msg_type="String")]

    assert voice_routes(node) == []
    # and the voice signals are not listened to
    node.create_subscription.assert_not_called()


def test_the_voice_websocket_is_registered_with_the_ui():
    pytest.importorskip("starlette")
    from ros_sugar import UI_ROUTES

    import agents.ros  # noqa: F401

    routes = UI_ROUTES["agents"](_UINode())
    assert [route.path for route in routes] == ["/voice"]


def test_the_routes_are_there_without_the_browser_ui(monkeypatch):
    """A robot that serves only the API may not have the packages of the browser UI"""
    pytest.importorskip("starlette")
    import agents.ui

    monkeypatch.setitem(sys.modules, "ros_sugar.ui_node.elements", None)
    try:
        without_browser = importlib.reload(agents.ui)
        assert [r.path for r in without_browser.voice_routes(_UINode())] == ["/voice"]
    finally:
        monkeypatch.undo()
        importlib.reload(agents.ui)
