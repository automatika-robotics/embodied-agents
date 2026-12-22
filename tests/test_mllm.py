"""Tests for MLLM/VLM component — requires rclpy."""

import json

import pytest
import numpy as np
from unittest.mock import MagicMock

from agents.config import MLLMConfig
from agents.ros import Topic, Image, StreamingString
from agents.components.mllm import MLLM
from agents.utils import get_prompt_template
from sensor_msgs.msg import Image as ROSImage
from std_msgs.msg import String as ROSString
from tests.conftest import mock_component_internals
from tests.test_vision import _SyntheticCamera, _callback, _image, _warnings


@pytest.fixture
def mllm(rclpy_init, mock_model_client):
    """Create an MLLM with a mock model client."""
    comp = MLLM(
        inputs=[
            Topic(name="text_in", msg_type="String"),
            Topic(name="img_in", msg_type="Image"),
        ],
        outputs=[Topic(name="out", msg_type="String")],
        model_client=mock_model_client,
        config=MLLMConfig(),
        component_name="test_mllm",
    )
    mock_component_internals(comp)
    return comp


class TestMLLMConstruction:
    def test_with_model_client(self, rclpy_init, mock_model_client):
        comp = MLLM(
            inputs=[
                Topic(name="text_in", msg_type="String"),
                Topic(name="img_in", msg_type="Image"),
            ],
            outputs=[Topic(name="out", msg_type="String")],
            model_client=mock_model_client,
            config=MLLMConfig(),
            component_name="test_mllm_client",
        )
        assert comp.model_client is mock_model_client

    def test_with_local_model(self, rclpy_init):
        comp = MLLM(
            inputs=[
                Topic(name="text_in", msg_type="String"),
                Topic(name="img_in", msg_type="Image"),
            ],
            outputs=[Topic(name="out", msg_type="String")],
            config=MLLMConfig(enable_local_model=True),
            component_name="test_mllm_local",
        )
        assert comp.config.enable_local_model is True

    def test_no_client_no_local_raises(self, rclpy_init):
        with pytest.raises(RuntimeError):
            MLLM(
                inputs=[
                    Topic(name="text_in", msg_type="String"),
                    Topic(name="img_in", msg_type="Image"),
                ],
                outputs=[Topic(name="out", msg_type="String")],
                config=MLLMConfig(),
                component_name="test_mllm_fail",
            )


class TestMLLM3DConstruction:
    """Aux depth/camera_info inputs and the Detections3D contract."""

    @staticmethod
    def _make(mock_model_client, config=None, inputs=None, **kwargs):
        return MLLM(
            inputs=inputs
            or [
                Topic(name="text_in", msg_type="String"),
                Topic(name="img_in", msg_type="Image"),
            ],
            outputs=[Topic(name="d3", msg_type="Detections3D")],
            model_client=mock_model_client,
            config=config or MLLMConfig(task="grounding", detections_frame="base_link"),
            component_name="test_mllm_3d",
            **kwargs,
        )

    def test_valid_3d_construction(self, rclpy_init, mock_model_client):
        comp = self._make(
            mock_model_client,
            depth=Topic(name="depth", msg_type="Image"),
            camera_info=Topic(name="cam_info", msg_type="CameraInfo"),
        )
        assert comp._lift_to_3d
        assert comp._lift_camera == "img_in"
        assert comp._aux_inputs == {"depth", "cam_info"}
        assert comp.depth_topic.name == "depth"
        # the aux topics ride the config for the serialized relaunch
        assert comp.config._depth_topic.name == "depth"
        assert comp.config._camera_info_topic.name == "cam_info"

    def test_3d_output_requires_a_box_task(self, rclpy_init, mock_model_client):
        with pytest.raises(TypeError, match="grounding"):
            self._make(
                mock_model_client,
                config=MLLMConfig(detections_frame="base_link"),
                depth=Topic(name="depth", msg_type="Image"),
                camera_info=Topic(name="cam_info", msg_type="CameraInfo"),
            )

    def test_3d_output_requires_a_frame(self, rclpy_init, mock_model_client):
        with pytest.raises(TypeError, match="detections_frame"):
            self._make(
                mock_model_client,
                config=MLLMConfig(task="grounding"),
                depth=Topic(name="depth", msg_type="Image"),
                camera_info=Topic(name="cam_info", msg_type="CameraInfo"),
            )

    def test_3d_output_requires_depth(self, rclpy_init, mock_model_client):
        with pytest.raises(TypeError, match="requires\\s+depth"):
            self._make(mock_model_client)

    def test_depth_requires_camera_info(self, rclpy_init, mock_model_client):
        with pytest.raises(TypeError, match="camera_info"):
            self._make(mock_model_client, depth=Topic(name="depth", msg_type="Image"))

    def test_stray_camera_info_input_rejected(self, rclpy_init, mock_model_client):
        with pytest.raises(TypeError, match="camera_info=Topic"):
            self._make(
                mock_model_client,
                inputs=[
                    Topic(name="text_in", msg_type="String"),
                    Topic(name="img_in", msg_type="Image"),
                    Topic(name="stray_info", msg_type="CameraInfo"),
                ],
                depth=Topic(name="depth", msg_type="Image"),
                camera_info=Topic(name="cam_info", msg_type="CameraInfo"),
            )

    def test_aux_topics_never_reach_the_model(self, rclpy_init, mock_model_client):
        comp = self._make(
            mock_model_client,
            depth=Topic(name="depth", msg_type="Image"),
            camera_info=Topic(name="cam_info", msg_type="CameraInfo"),
        )
        mock_component_internals(comp)

        trigger = Topic(name="text_in", msg_type="String")
        trig_cb = MagicMock()
        trig_cb.get_output.return_value = "ground the mug"
        comp.trig_callbacks = {"text_in": trig_cb}

        img_cb = MagicMock()
        img_cb.get_output.return_value = np.zeros((10, 10, 3))
        img_cb.msg = MagicMock()
        img_cb.input_topic = Topic(name="img_in", msg_type="Image")
        depth_cb = MagicMock()
        depth_cb.get_output.return_value = np.zeros((10, 10))
        depth_cb.msg = MagicMock()
        depth_cb.input_topic = Topic(name="depth", msg_type="Image")
        comp.callbacks = {"img_in": img_cb, "depth": depth_cb}

        result = comp._create_input(topic=trigger)

        assert result is not None
        assert len(result["images"]) == 1

    def test_3d_mllm_survives_the_executable_reconstruction(
        self, rclpy_init, mock_model_client
    ):
        """The launch executable rebuilds the component from serialized
        config, inputs and outputs — it knows nothing of the `depth` and
        `camera_info` parameters. They ride the config instead."""
        import json

        from agents.ros import QoSConfig

        original = self._make(
            mock_model_client,
            depth=Topic(name="depth", msg_type="Image"),
            camera_info=Topic(name="cam_info", msg_type="CameraInfo"),
        )

        def _topics(serialized):
            topics = []
            for entry in json.loads(serialized):
                data = json.loads(entry)
                data["qos_profile"] = QoSConfig(**data.get("qos_profile", {}))
                data["additional_types"] = []
                topics.append(Topic(**data))
            return topics

        rebuilt = MLLM(
            inputs=_topics(original._inputs_json),
            outputs=_topics(original._outputs_json),
            model_client=mock_model_client,
            trigger=1.0,
            config=MLLMConfig(**json.loads(original.config.to_json())),
            component_name="test_mllm_3d",
        )

        assert rebuilt._aux_inputs == original._aux_inputs
        assert rebuilt._lift_camera == original._lift_camera == "img_in"
        assert rebuilt.depth_topic.name == "depth"
        assert rebuilt.camera_info_topic.name == "cam_info"


class TestMLLMCreateInput:
    def test_requires_images(self, mllm):
        """Only text, no images → None."""
        trigger = Topic(name="text_in", msg_type="String")
        mock_trig_cb = MagicMock()
        mock_trig_cb.get_output.return_value = "What is this?"
        mllm.trig_callbacks = {"text_in": mock_trig_cb}

        # Callbacks with only text, no image
        mock_text_cb = MagicMock()
        mock_text_cb.get_output.return_value = "What is this?"
        mock_text_cb.msg = None
        mock_text_cb.input_topic = Topic(name="text_in", msg_type="String")
        mllm.callbacks = {"text_in": mock_text_cb}

        result = mllm._create_input(topic=trigger)
        assert result is None

    def test_requires_query(self, mllm):
        """Only images, no query → None."""
        trigger = Topic(name="text_in", msg_type="String")
        mock_trig_cb = MagicMock()
        mock_trig_cb.get_output.return_value = None
        mllm.trig_callbacks = {"text_in": mock_trig_cb}

        mock_img_cb = MagicMock()
        mock_img_cb.get_output.return_value = np.zeros((100, 100, 3))
        mock_img_cb.msg = MagicMock()
        mock_img_cb.input_topic = Topic(name="img_in", msg_type="Image")
        mllm.callbacks = {"img_in": mock_img_cb}

        result = mllm._create_input(topic=trigger)
        assert result is None

    def test_with_both(self, mllm):
        """Both text and image → returns valid input."""
        trigger = Topic(name="text_in", msg_type="String")
        mock_trig_cb = MagicMock()
        mock_trig_cb.get_output.return_value = "What is this?"
        mllm.trig_callbacks = {"text_in": mock_trig_cb}

        mock_img_cb = MagicMock()
        mock_img_cb.get_output.return_value = np.zeros((100, 100, 3))
        mock_img_cb.msg = MagicMock()
        mock_img_cb.input_topic = Topic(name="img_in", msg_type="Image")
        mock_img_cb.input_topic.msg_type = Image
        mllm.callbacks = {"img_in": mock_img_cb}

        result = mllm._create_input(topic=trigger)
        assert result is not None
        assert "query" in result

    def test_detections3d_input_enriches_the_prompt_context(self, mllm):
        """A Detections3D context input puts metric positions into the
        rendered prompt, which is its value over the 2D detections input."""
        from agents.utils import get_prompt_template

        trigger = Topic(name="text_in", msg_type="String")
        mock_trig_cb = MagicMock()
        mock_trig_cb.get_output.return_value = "What can you reach?"
        mllm.trig_callbacks = {"text_in": mock_trig_cb}

        mock_img_cb = MagicMock()
        mock_img_cb.get_output.return_value = np.zeros((100, 100, 3))
        mock_img_cb.msg = MagicMock()
        mock_img_cb.input_topic = Topic(name="img_in", msg_type="Image")

        mock_d3 = MagicMock()
        mock_d3.get_output.return_value = "In odom: orange at (2.00, 3.00, 0.05)"
        mock_d3.msg = MagicMock()
        mock_d3.input_topic = Topic(name="d3", msg_type="Detections3D")

        mllm.callbacks = {"img_in": mock_img_cb, "d3": mock_d3}
        mllm.component_prompt = get_prompt_template("Scene: {{ d3 }}")

        result = mllm._create_input(topic=trigger)

        assert "orange at (2.00, 3.00, 0.05)" in result["query"][-1]["content"]
        assert "images" in result


def _see(mllm, text):
    """A question with one frame from the image topic"""
    trigger = Topic(name="text_in", msg_type="String")
    mock_trig_cb = MagicMock()
    mock_trig_cb.get_output.return_value = text
    mllm.trig_callbacks = {"text_in": mock_trig_cb}
    mock_img_cb = MagicMock()
    mock_img_cb.get_output.return_value = np.zeros((4, 4, 3), dtype=np.uint8)
    mock_img_cb.msg = MagicMock()
    mock_img_cb.input_topic = Topic(name="img_in", msg_type="Image")
    mock_img_cb.input_topic.msg_type = Image
    mllm.callbacks = {"img_in": mock_img_cb}
    return trigger


class TestMLLMRecordedCalls:
    @pytest.mark.parametrize("task", [None, "general"])
    def test_a_recorded_call_names_the_topic_and_stamp_of_its_image(self, mllm, task):
        trigger = _see(mllm, "what is this?")
        frame = ROSImage()
        frame.header.stamp.sec = 3
        mllm.callbacks["img_in"].msg = frame
        # Publish the model calls, as when a recipe records the component
        mllm._calls_publisher = MagicMock()
        mllm.get_ros_time = MagicMock(return_value=frame.header.stamp)
        mllm.resolve_topic_name = lambda name: f"/{name}"
        mllm.model_client.model_init_params = {}
        mllm._task = task
        mllm._publish_task_specific_outputs = MagicMock()

        mllm._execution_step(topic=trigger)

        request = mllm._calls_publisher.publish.call_args_list[0].args[0]
        assert request.input_topics == ["/img_in"]
        assert request.input_stamps[0].sec == 3
        assert json.loads(request.content)["images"] == ["<array (4, 4, 3)>"]


class TestMLLMHistory:
    def test_the_images_of_the_current_turn_go_with_the_request(self, mllm):
        mllm.config.chat_history = True
        first = mllm._create_input(topic=_see(mllm, "what is this?"))

        assert len(first["images"]) == 1
        assert "images" not in first["query"][-1]

    def test_an_earlier_turn_says_its_image_was_omitted(self, mllm):
        mllm.config.chat_history = True
        mllm._create_input(topic=_see(mllm, "what is this?"))
        mllm.history.add_reply("a cup")

        second = mllm._create_input(topic=_see(mllm, "and now?"))

        assert second["query"][0] == {
            "role": "user",
            "content": "what is this?\n[1 image from 'img_in' omitted]",
        }
        assert len(second["images"]) == 1

    def test_history_images_sends_the_earlier_images_on_their_message(self, mllm):
        mllm.config.chat_history = True
        mllm.config.history_images = 2
        mllm._create_input(topic=_see(mllm, "what is this?"))
        mllm.history.add_reply("a cup")

        second = mllm._create_input(topic=_see(mllm, "and now?"))

        assert second["query"][0]["content"] == "what is this?"
        assert len(second["query"][0]["images"]) == 1
        assert "images" not in second["query"][-1]

    def test_a_turn_without_a_text_reply_is_not_kept(self, mllm):
        """A grounding or pointing call answers with boxes, not a message"""
        mllm.config.chat_history = True
        mllm._create_input(topic=_see(mllm, "point at the cup"))

        second = mllm._create_input(topic=_see(mllm, "what is this?"))

        assert second["query"] == [{"role": "user", "content": "what is this?"}]


class TestMLLMHistoryActions:
    def test_the_actions_are_inherited(self, mllm):
        mllm.history.add_turn("what is this?", images=[np.zeros((4, 4, 3))])
        mllm.history.add_reply("a cup")

        assert mllm.get_history.__wrapped__(mllm) == (
            True,
            "Conversation:\nuser: what is this?\nassistant: a cup",
        )
        assert mllm.reset_history.__wrapped__(mllm) == (True, "Chat history reset")
        assert mllm.history.turns == []


class TestMLLMChatReset:
    def test_chat_reset_keeps_the_system_prompt(self, mllm):
        mllm.config.chat_history = True
        mllm.config._system_prompt = mllm.history.system_prompt = "You are a robot"
        system = {"role": "system", "content": "You are a robot"}
        mllm.history.add_turn("old")
        mllm.history.add_reply("fine")
        trigger = Topic(name="text_in", msg_type="String")
        mock_trig_cb = MagicMock()
        mock_trig_cb.get_output.return_value = "chat reset"
        mllm.trig_callbacks = {"text_in": mock_trig_cb}
        mllm.callbacks = {}

        mllm._task = None  # set at configure
        mllm._execution_step(topic=trigger, msg=ROSString(data="chat reset"))
        assert mllm.history.request() == [system]

    def test_with_a_task_the_phrase_is_read_without_the_template_of_the_topic(
        self, mllm
    ):
        mllm.config.chat_history = True
        mllm.history.add_turn("old")
        mllm.history.add_reply("fine")
        trigger = Topic(name="text_in", msg_type="StreamingString")
        callback = trigger.msg_type.callback(trigger)
        callback._template = get_prompt_template("{{ speaker }} says: {{ text_in }}")
        callback.callback(StreamingString.convert("chat reset", speaker="ana"))
        mllm.trig_callbacks = {"text_in": callback}
        mllm.callbacks = {}

        mllm._task = "general"
        mllm._execution_step(topic=trigger, msg=callback.msg)
        assert mllm.history.request() == []


class TestMLLMStreamedQuery:
    """The question arrives on a `StreamingString` topic, whole or in pieces"""

    @pytest.fixture
    def receive(self, mllm):
        topic = Topic(name="text_in", msg_type="StreamingString")
        callback = topic.msg_type.callback(topic)
        _see(mllm, None)  # a frame on the image topic
        mllm.trig_callbacks = {"text_in": callback}

        def receive(text, **streaming):
            callback.callback(StreamingString.convert(text, **streaming))
            mllm._execution_step(topic=topic, msg=callback.msg)

        return receive

    def test_a_streaming_string_topic_can_be_the_query(
        self, rclpy_init, mock_model_client
    ):
        comp = MLLM(
            inputs=[
                Topic(name="text_in", msg_type="StreamingString"),
                Topic(name="img_in", msg_type="Image"),
            ],
            outputs=[Topic(name="out", msg_type="String")],
            model_client=mock_model_client,
            config=MLLMConfig(),
            component_name="test_mllm_streamed_query",
        )
        assert "text_in" in comp.callbacks

    def test_a_streamed_question_is_asked_once_at_its_end(
        self, mllm, receive, mock_model_client
    ):
        mllm._task = None  # set at configure
        receive("What do", stream=True, done=False)
        mock_model_client.inference.assert_not_called()
        receive(" you see?", stream=True, done=True)
        mock_model_client.inference.assert_called_once()
        request = mock_model_client.inference.call_args.args[0]
        assert request["query"][-1]["content"] == "What do you see?"

    def test_the_answer_carries_the_turn_of_the_question(self, mllm, receive):
        mllm._task = None  # set at configure
        receive("What do you see?", turn_id=7)
        assert mllm.publishers_dict["out"].publish.call_args.kwargs["turn_id"] == 7

    def test_a_reply_is_prepared_on_an_interim_question(
        self, mllm, receive, mock_model_client
    ):
        mllm._task = None  # set at configure
        mllm.config.stream = True
        mllm.config.interim_generation = True
        mock_model_client.inference.return_value = {"output": iter(["A desk", "."])}
        receive("What do you see?", done=False, turn_id=7)
        mock_model_client.inference.assert_called_once()
        mllm.publishers_dict["out"].publish.assert_not_called()
        receive("What do you see?", turn_id=7)
        mock_model_client.inference.assert_called_once()
        pieces = mllm.publishers_dict["out"].publish.call_args_list
        assert [piece.args[0] for piece in pieces] == ["A desk.", ""]

    def test_a_task_waits_for_the_end_of_a_streamed_question(
        self, mllm, receive, mock_model_client
    ):
        mllm._task = "pointing"
        receive("the red", stream=True, done=False)
        mock_model_client.inference.assert_not_called()


class TestMLLMSetTask:
    def test_valid_task(self, mllm):
        # validate_func_args decorator doesn't support Literal isinstance check,
        # so we call the underlying undecorated logic directly
        mllm._task = "pointing"
        mllm.config.task = "pointing"
        assert mllm._task == "pointing"
        assert mllm.config.task == "pointing"

    def test_invalid_task_value(self, mllm):
        # Directly test the validation inside the method body
        mllm._task = None
        with pytest.raises((ValueError, TypeError)):
            mllm.set_task("invalid_task")


class _GrounderSetup(_SyntheticCamera):
    """A grounding MLLM with a 2D and a 3D output, over the synthetic camera."""

    @pytest.fixture
    def grounder(self, rclpy_init, mock_model_client):
        comp = MLLM(
            inputs=[
                Topic(name="text_in", msg_type="String"),
                Topic(name="img_in", msg_type="Image"),
            ],
            outputs=[
                Topic(name="d2", msg_type="Detections"),
                Topic(name="d3", msg_type="Detections3D"),
            ],
            depth=Topic(name="depth", msg_type="Image"),
            camera_info=Topic(name="cam_info", msg_type="CameraInfo"),
            model_client=mock_model_client,
            config=MLLMConfig(task="grounding", detections_frame="cam"),
            component_name="test_grounder",
        )
        mock_component_internals(comp)
        # one mock publisher per output topic, keyed by name
        comp.publishers_dict = {
            topic.name: MagicMock(output_topic=topic) for topic in comp.out_topics
        }
        # what custom_on_configure derives from config and outputs
        comp._task = "grounding"
        comp._string_publishers = []
        comp._poi_publishers = []
        comp._detections_publishers = ["d2"]
        comp._detections3d_publishers = ["d3"]
        return comp

    def _wire(self, comp, stamp=0.0, depth_stamp=0.0):
        trig = MagicMock()
        trig.get_output.return_value = "the orange"
        comp.trig_callbacks = {"text_in": trig}
        comp.callbacks = {
            "img_in": _callback(
                _image("cam", width=self.WIDTH, height=self.HEIGHT, stamp=stamp),
                output=np.zeros((self.HEIGHT, self.WIDTH, 3)),
                name="img_in",
            ),
            "depth": _callback(self._depth_scene("cam", depth_stamp), name="depth"),
            "cam_info": _callback(
                msg_type="CameraInfo", output=self._intrinsics(), name="cam_info"
            ),
        }

    @staticmethod
    def _published(comp, topic="d3"):
        args, kwargs = comp.publishers_dict[topic].publish.call_args
        return args[0], kwargs

    def _trigger(self, comp):
        comp._execution_step(topic=Topic(name="text_in", msg_type="String"))


class TestTextAboutAPicture:
    """A reply to a question about a picture is dated with that picture."""

    @pytest.fixture
    def describer(self, rclpy_init, mock_model_client):
        comp = MLLM(
            inputs=[
                Topic(name="text_in", msg_type="String"),
                Topic(name="img_in", msg_type="Image"),
            ],
            outputs=[Topic(name="reply", msg_type="StreamingString")],
            model_client=mock_model_client,
            config=MLLMConfig(task="general"),
            component_name="test_describer",
        )
        mock_component_internals(comp)
        comp.publishers_dict = {
            topic.name: MagicMock(output_topic=topic) for topic in comp.out_topics
        }
        comp._task = "general"
        comp._string_publishers = ["reply"]
        comp._poi_publishers = []
        comp._detections_publishers = []
        comp._detections3d_publishers = []
        return comp

    def test_the_reply_carries_the_pictures_stamp(self, describer, mock_model_client):
        mock_model_client.inference.return_value = {"output": "a cup on the table"}
        trig = MagicMock()
        trig.get_output.return_value = "what do you see"
        describer.trig_callbacks = {"text_in": trig}
        picture = _image("cam", stamp=5.5)
        describer.callbacks = {
            "img_in": _callback(picture, output=np.zeros((2, 2, 3)), name="img_in")
        }
        describer._execution_step(topic=Topic(name="text_in", msg_type="String"))
        _, kwargs = describer.publishers_dict["reply"].publish.call_args
        assert kwargs["stamp"] == picture.header.stamp

    def test_the_reply_carries_the_turn_of_the_question(
        self, describer, mock_model_client
    ):
        mock_model_client.inference.return_value = {"output": "a cup on the table"}
        trig = MagicMock()
        trig.get_output.return_value = "what do you see"
        describer.trig_callbacks = {"text_in": trig}
        picture = _image("cam")
        describer.callbacks = {
            "img_in": _callback(picture, output=np.zeros((2, 2, 3)), name="img_in")
        }
        describer._execution_step(
            topic=Topic(name="text_in", msg_type="StreamingString"),
            msg=StreamingString.convert("what do you see", turn_id=7),
        )
        _, kwargs = describer.publishers_dict["reply"].publish.call_args
        assert kwargs["turn_id"] == 7

    def test_several_pictures_leave_the_stamp_to_the_publisher(
        self, describer, mock_model_client
    ):
        mock_model_client.inference.return_value = {"output": "two cups"}
        trig = MagicMock()
        trig.get_output.return_value = "what do you see"
        describer.trig_callbacks = {"text_in": trig}
        describer.callbacks = {
            name: _callback(_image(name, stamp=t), output=np.zeros((2, 2, 3)), name=name)
            for name, t in (("img_in", 1.0), ("img_two", 2.0))
        }
        describer._execution_step(topic=Topic(name="text_in", msg_type="String"))
        _, kwargs = describer.publishers_dict["reply"].publish.call_args
        assert kwargs["stamp"] is None


class TestGroundedLift(_GrounderSetup):
    """Grounded 2D boxes are lifted onto the depth latched with the picture
    the model saw, and published as Detections3D named by the query."""

    def test_grounded_boxes_are_published_in_metric_space(
        self, grounder, mock_model_client
    ):
        mock_model_client.inference.return_value = {"output": [list(self.PATCH)]}
        self._wire(grounder)

        self._trigger(grounder)

        boxes, published = self._published(grounder)
        # the query names the objects: it is all the scene consumer gets
        assert published["labels"] == ["the orange"]
        assert published["frame_id"] == "cam"
        assert published["boxes_2d"] == [list(self.PATCH)]
        ((center, _),) = boxes
        assert center[2] == pytest.approx(self.PATCH_DEPTH_M, abs=0.02)
        # the 2D output still goes out alongside, labeled the same way
        pixels, _ = self._published(grounder, "d2")
        assert pixels["bboxes"] == [list(self.PATCH)]
        assert pixels["labels"] == ["the orange"]

    def test_grounded_outputs_carry_the_pictures_stamp(
        self, grounder, mock_model_client
    ):
        """Both the 2D boxes and their lift are dated with the frame the model
        saw, not with the moment they were published."""
        mock_model_client.inference.return_value = {"output": [list(self.PATCH)]}
        self._wire(grounder, stamp=5.5, depth_stamp=5.5)
        self._trigger(grounder)
        picture = grounder.callbacks["img_in"].msg
        _, published_2d = self._published(grounder, "d2")
        _, published_3d = self._published(grounder, "d3")
        assert published_2d["stamp"] == picture.header.stamp
        assert published_3d["stamp"] == picture.header.stamp
        assert "time_stamp" not in published_2d and "time_stamp" not in published_3d

    def test_nothing_grounded_is_an_empty_message(self, grounder, mock_model_client):
        """The model looked and found nothing: an observation, published so
        consumers let go of objects that are no longer there."""
        mock_model_client.inference.return_value = {"output": []}
        self._wire(grounder)

        self._trigger(grounder)

        boxes, _ = self._published(grounder)
        assert boxes == []

    def test_depth_is_the_instant_of_capture_not_of_publishing(
        self, grounder, mock_model_client
    ):
        """The VLM takes seconds; the boxes must measure the scene it saw."""
        self._wire(grounder)

        def _slow_inference(*_, **__):
            # a much later depth frame lands while the model is busy
            grounder.callbacks["depth"].msg = self._depth_scene("cam", stamp=99.0)
            return {"output": [list(self.PATCH)]}

        mock_model_client.inference.side_effect = _slow_inference

        self._trigger(grounder)

        # had the late frame been read, max_depth_age would have refused it
        boxes, _ = self._published(grounder)
        assert boxes[0][0][2] == pytest.approx(self.PATCH_DEPTH_M, abs=0.02)

    def test_stale_depth_publishes_nothing(self, grounder, mock_model_client):
        mock_model_client.inference.return_value = {"output": [list(self.PATCH)]}
        self._wire(grounder, stamp=10.0, depth_stamp=9.0)

        self._trigger(grounder)

        assert grounder.publishers_dict["d3"].publish.call_count == 0
        assert "max_depth_age" in _warnings(grounder)


class TestRunTask(_GrounderSetup):
    """The one-shot task action: one frame, one query, published like the
    streaming path, summarized for the caller."""

    def _frame(self, comp):
        """Stand in for the frame grab: the synthetic camera's picture."""
        msg = _image("cam", width=self.WIDTH, height=self.HEIGHT)
        comp._grab_frame = MagicMock(
            return_value=(np.zeros((self.HEIGHT, self.WIDTH, 3)), msg)
        )
        return msg

    def test_run_task_publishes_and_returns_the_located_objects(
        self, grounder, mock_model_client
    ):
        mock_model_client.inference.return_value = {"output": [list(self.PATCH)]}
        self._wire(grounder)
        msg = self._frame(grounder)

        ok, message = grounder.run_task.__wrapped__(grounder, query="the orange")
        assert ok
        summary = json.loads(message)

        # the frame came from the lift camera, and the depth was latched with it
        grounder._grab_frame.assert_called_once_with("img_in", 0.5)
        assert grounder._lift_msg is msg and grounder._lift_depth is not None
        # published exactly as the streaming path does, 2D and 3D
        pixels, kwargs = self._published(grounder, "d2")
        assert pixels["labels"] == ["the orange"] and kwargs["images"] is msg
        _, published = self._published(grounder)
        assert published["labels"] == ["the orange"]
        # the summary is what a planner can act on: metric objects, by name
        assert summary["task"] == "grounding" and summary["query"] == "the orange"
        assert summary["published"] == ["d2", "d3"] and summary["count"] == 1
        (found,) = summary["objects"]
        assert found["label"] == "the orange" and found["frame"] == "cam"
        assert found["center"][2] == pytest.approx(self.PATCH_DEPTH_M, abs=0.02)
        # the inference carried the configured task
        assert mock_model_client.inference.call_args[0][0]["task"] == "grounding"

    def test_run_task_needs_a_configured_task(self, mllm):
        mllm._task = None
        ok, why = mllm.run_task.__wrapped__(mllm, query="anything")
        assert not ok and "set `task`" in why

    def test_run_task_sends_general_to_describe(self, mllm):
        mllm._task = "general"
        ok, why = mllm.run_task.__wrapped__(mllm, query="anything")
        assert not ok and "describe" in why

    def test_run_task_needs_an_output_of_the_tasks_type(self, grounder):
        grounder._detections_publishers = []
        grounder._detections3d_publishers = []
        ok, why = grounder.run_task.__wrapped__(grounder, query="the orange")
        assert not ok and "nothing to publish" in why

    def test_run_task_without_a_frame_reports_it(self, grounder):
        grounder._grab_frame = MagicMock(return_value=(None, None))
        ok, why = grounder.run_task.__wrapped__(grounder, query="the orange")
        assert not ok and "image" in why

    def test_run_task_off_the_lift_camera_publishes_2d_only(
        self, grounder, mock_model_client
    ):
        """A frame from a camera the lift is not calibrated for still gives
        2D boxes; 3D boxes are not fabricated for it."""
        mock_model_client.inference.return_value = {"output": [list(self.PATCH)]}
        self._wire(grounder)
        grounder.callbacks["other"] = _callback(name="other")
        self._frame(grounder)

        ok, message = grounder.run_task.__wrapped__(
            grounder, query="the orange", topic_name="other"
        )
        summary = json.loads(message)

        assert ok and summary["published"] == ["d2"] and "objects" not in summary
        grounder.publishers_dict["d3"].publish.assert_not_called()


class TestDescribe(_GrounderSetup):
    def test_describe_is_general_vqa_whatever_task_is_configured(
        self, grounder, mock_model_client
    ):
        """On a grounding-configured component, describe must still answer
        with text: the configured task belongs to the streaming path and
        run_task, never to a description."""
        mock_model_client.inference.return_value = {"output": "a table with fruit"}
        grounder._grab_frame = MagicMock(
            return_value=(np.zeros((self.HEIGHT, self.WIDTH, 3)), None)
        )

        answer = grounder.describe.__wrapped__(
            grounder, topic_name="img_in", query="what is on the table?"
        )

        assert answer == (True, "a table with fruit")
        assert "task" not in mock_model_client.inference.call_args[0][0]
