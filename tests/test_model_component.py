"""Tests for ModelComponent._call_inference dispatch — requires rclpy."""

import json

import numpy as np
import pytest
from unittest.mock import MagicMock

from builtin_interfaces.msg import Time
from sensor_msgs.msg import Image
from unique_identifier_msgs.msg import UUID

from agents.config import LLMConfig
from agents.ros import ModelCall, Topic
from agents.components.llm import LLM
from agents.components.vision import Vision
from tests.conftest import mock_component_internals


@pytest.fixture
def llm_with_client(rclpy_init, mock_model_client):
    """Create an LLM with a mock model client."""
    comp = LLM(
        inputs=[Topic(name="in", msg_type="String")],
        outputs=[Topic(name="out", msg_type="String")],
        model_client=mock_model_client,
        config=LLMConfig(),
        component_name="test_llm",
    )
    mock_component_internals(comp)
    return comp


@pytest.fixture
def llm_with_local(rclpy_init):
    """Create an LLM configured for local model, with a mock local_model."""
    comp = LLM(
        inputs=[Topic(name="in", msg_type="String")],
        outputs=[Topic(name="out", msg_type="String")],
        config=LLMConfig(enable_local_model=True),
        component_name="test_local_llm",
    )
    mock_component_internals(comp)
    comp.local_model = MagicMock(return_value={"output": "local_response"})
    return comp


class TestCallInferenceHTTPClient:
    def test_calls_model_client(self, llm_with_client, mock_model_client):
        result = llm_with_client._call_inference({"query": "test"})
        mock_model_client.inference.assert_called_once_with({"query": "test"})
        assert result == {"output": "test"}

    def test_returns_none_sets_fail(self, llm_with_client, mock_model_client):
        mock_model_client.inference.return_value = None
        llm_with_client._call_inference({"query": "test"})
        llm_with_client.health_status.set_fail_algorithm.assert_called_once()


class TestCallInferenceLocalModel:
    def test_calls_local_model(self, llm_with_local):
        result = llm_with_local._call_inference({"query": "test"})
        llm_with_local.local_model.assert_called_once()
        assert result["output"] == "local_response"

    def test_returns_none_sets_fail(self, llm_with_local):
        llm_with_local.local_model.return_value = None
        llm_with_local._call_inference({"query": "test"})
        llm_with_local.health_status.set_fail_algorithm.assert_called_once()


class TestCallInferenceNoBackend:
    def test_no_client_no_local_sets_fail(self, rclpy_init, mock_model_client):
        comp = LLM(
            inputs=[Topic(name="in", msg_type="String")],
            outputs=[Topic(name="out", msg_type="String")],
            model_client=mock_model_client,
            config=LLMConfig(),
            component_name="test_llm_none",
        )
        mock_component_internals(comp)
        # Remove both backends
        comp.model_client = None
        comp.local_model = None
        comp._call_inference({"query": "test"})
        comp.health_status.set_fail_component.assert_called_once()


@pytest.fixture
def published(llm_with_client, mock_model_client):
    """Make the component publish its model calls, as when a recipe records it,
    and return the messages it publishes"""
    messages = []
    llm_with_client._calls_publisher = MagicMock()
    llm_with_client._calls_publisher.publish.side_effect = messages.append
    llm_with_client.get_ros_time = MagicMock(return_value=Time(sec=7))
    llm_with_client.resolve_topic_name = lambda name: f"/{name}"
    mock_model_client.model_init_params = {"checkpoint": "tiny"}
    return messages


class TestRecordedModelCalls:
    def test_a_component_names_the_topic_of_its_calls(
        self, llm_with_client, mock_model_client
    ):
        (topic,) = llm_with_client.recording_topics
        assert (topic.name, topic.msg_type) == ("test_llm/model_calls", ModelCall)
        # Check a model component of another kind
        mock_model_client.model_type = "VisionModel"
        vision = Vision(
            inputs=[Topic(name="img", msg_type="Image")],
            outputs=[Topic(name="detections", msg_type="Detections")],
            model_client=mock_model_client,
            trigger=1.0,
            component_name="test_vision",
        )
        assert vision.recording_topics[0].name == "test_vision/model_calls"

    def test_a_call_is_published_as_its_request_and_its_answer(
        self, llm_with_client, mock_model_client, published
    ):
        # Change the input as clients do, and return more than the answer
        def inference(inference_input):
            inference_input.pop("query")
            return {"output": "a door", "tool_calls": [], "messages": "as sent"}

        mock_model_client.inference.side_effect = inference
        query = [{"role": "user", "content": "What is this?"}]
        image = Image()
        image.header.stamp.sec = 3
        llm_with_client._call_inputs = [("camera", image)]
        llm_with_client._call_inference({
            "query": query,
            "images": [np.zeros((4, 4, 3))],
            "temperature": 0.7,
        })

        request, answer = published
        assert (request.kind, answer.kind) == (ModelCall.REQUEST, ModelCall.RESPONSE)
        assert request.call_id == answer.call_id == 1
        assert request.model == "tiny"
        assert request.header.stamp.sec == 7
        assert json.loads(request.content) == {
            "query": query,
            "images": ["<array (4, 4, 3)>"],
            "temperature": 0.7,
        }
        assert request.input_topics == ["/camera"]
        assert request.input_stamps[0].sec == 3
        assert json.loads(answer.content) == {"output": "a door", "tool_calls": []}
        assert answer.success

        # Call again, with no image of its own
        llm_with_client._call_inference({"query": query})
        assert published[2].input_topics == []

    def test_a_call_names_the_goal_the_component_is_serving(
        self, llm_with_client, mock_model_client, published
    ):
        mock_model_client.inference.return_value = {"output": "done"}
        llm_with_client._call_inference({"query": "test"})
        # Serve a goal of the component's action
        goal = MagicMock()
        goal.goal_id = UUID(uuid=list(range(16)))
        llm_with_client._main_goal_handle = goal
        llm_with_client._call_inference({"query": "test"})

        assert not any(published[0].goal_id.uuid) and not any(published[1].goal_id.uuid)
        assert published[2].goal_id == published[3].goal_id == goal.goal_id

    def test_a_note_is_left_in_place_of_sound(
        self, llm_with_client, mock_model_client, published
    ):
        mock_model_client.inference.return_value = {"output": "hello"}
        llm_with_client._call_inference({"query": bytes(8)})
        assert json.loads(published[0].content) == {"query": "<8 bytes>"}

    def test_a_failed_call_is_answered_without_success(
        self, llm_with_client, mock_model_client, published
    ):
        mock_model_client.inference.return_value = None
        llm_with_client._call_inference({"query": "test"})
        llm_with_client._call_inference({"query": "test"})
        assert [message.call_id for message in published] == [1, 1, 2, 2]
        assert not published[1].success

    def test_a_streamed_answer_is_published_when_its_stream_ends(
        self, llm_with_client, mock_model_client, published
    ):
        llm_with_client.config.stream = True
        llm_with_client.config.break_character = ""
        mock_model_client.inference.return_value = {"output": iter(["a ", "door"])}
        llm_with_client.history.add_turn("What is this?", "What is this?")
        result = llm_with_client._call_inference({"query": "test"})
        assert [message.kind for message in published] == [ModelCall.REQUEST]

        llm_with_client._LLM__handle_streaming_generator(result, 0)
        answer = published[1]
        assert (answer.kind, answer.call_id) == (ModelCall.RESPONSE, 1)
        assert json.loads(answer.content) == {"output": "a door"}

    def test_the_calls_go_to_their_topic_whatever_else_is_recorded(
        self, llm_with_client
    ):
        llm_with_client.create_publisher = MagicMock()
        llm_with_client.config._recorded = True
        steps = Topic(name="steps", msg_type="String")
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(llm_with_client, "_validate_output_topics", MagicMock())
            # Record another topic of the component, ahead of its model calls
            patch.setattr(
                type(llm_with_client),
                "recording_topics",
                property(lambda self: [steps, self.model_calls_topic]),
            )
            llm_with_client.custom_on_configure()
        assert (
            llm_with_client.create_publisher.call_args.args[1] == "test_llm/model_calls"
        )

    def test_nothing_is_published_without_a_recording(
        self, llm_with_client, mock_model_client
    ):
        llm_with_client.create_publisher = MagicMock()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(llm_with_client, "_validate_output_topics", MagicMock())
            llm_with_client.custom_on_configure()
            assert llm_with_client._calls_publisher is None
            llm_with_client.create_publisher.assert_not_called()

            # Configure it as the component of a recipe that records it
            llm_with_client.config._recorded = True
            llm_with_client.custom_on_configure()
            assert llm_with_client._calls_publisher
            assert (
                llm_with_client.create_publisher.call_args.args[1]
                == "test_llm/model_calls"
            )
