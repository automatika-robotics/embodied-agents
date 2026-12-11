"""Tests for LLM component — requires rclpy."""

import json
import threading

import pytest
from unittest.mock import MagicMock, PropertyMock, patch

from agents.clients import RoboMLWSClient
from agents.config import LLMConfig
from agents.ros import Action, StreamingString, Topic, VoiceSignal
from agents.components.llm import LLM
from agents.components.model_component import ModelComponent
from agents.utils import get_prompt_template
from std_msgs.msg import String as ROSString
from tests.conftest import mock_component_internals


@pytest.fixture
def llm(rclpy_init, mock_model_client):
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


class TestLLMConstruction:
    def test_with_model_client(self, rclpy_init, mock_model_client):
        comp = LLM(
            inputs=[Topic(name="in", msg_type="String")],
            outputs=[Topic(name="out", msg_type="String")],
            model_client=mock_model_client,
            config=LLMConfig(),
            component_name="test_llm_client",
        )
        assert comp.model_client is mock_model_client

    def test_with_local_model(self, rclpy_init):
        comp = LLM(
            inputs=[Topic(name="in", msg_type="String")],
            outputs=[Topic(name="out", msg_type="String")],
            config=LLMConfig(enable_local_model=True),
            component_name="test_llm_local",
        )
        assert comp.config.enable_local_model is True

    def test_a_change_of_model_client_can_be_set_as_a_fallback(
        self, rclpy_init, mock_model_client
    ):
        comp = LLM(
            inputs=[Topic(name="in", msg_type="String")],
            outputs=[Topic(name="out", msg_type="String")],
            model_client=mock_model_client,
            config=LLMConfig(),
            component_name="test_llm_client_change",
        )
        switch = Action(method=comp.change_model_client, args=("backup",))

        # it is a component action, which a recipe can set as a fallback too
        comp.on_component_fail(action=switch, max_retries=3)
        comp.on_algorithm_fail(action=switch, max_retries=3)

    def test_no_client_no_local_raises(self, rclpy_init):
        with pytest.raises(RuntimeError):
            LLM(
                inputs=[Topic(name="in", msg_type="String")],
                outputs=[Topic(name="out", msg_type="String")],
                config=LLMConfig(),
                component_name="test_llm_fail",
            )

    def test_system_prompt_in_messages(self, rclpy_init, mock_model_client):
        comp = LLM(
            inputs=[Topic(name="in", msg_type="String")],
            outputs=[Topic(name="out", msg_type="String")],
            model_client=mock_model_client,
            config=LLMConfig(_system_prompt="You are a robot"),
            component_name="test_llm_sp",
        )
        assert comp.history.request()[0] == {
            "role": "system",
            "content": "You are a robot",
        }

    def test_a_system_prompt_set_after_init_is_in_the_messages(self, llm):
        llm.set_system_prompt("You are a robot")
        assert llm.history.request() == [
            {"role": "system", "content": "You are a robot"}
        ]

    def test_no_system_prompt_empty_messages(self, rclpy_init, mock_model_client):
        comp = LLM(
            inputs=[Topic(name="in", msg_type="String")],
            outputs=[Topic(name="out", msg_type="String")],
            model_client=mock_model_client,
            config=LLMConfig(),
            component_name="test_llm_nosp",
        )
        assert comp.history.request() == []


class TestLLMCreateInput:
    def test_from_trigger_topic(self, llm):
        trigger = Topic(name="in", msg_type="String")
        mock_cb = MagicMock()
        mock_cb.get_output.return_value = "hello"
        llm.trig_callbacks = {"in": mock_cb}
        llm.callbacks = {}

        result = llm._create_input(topic=trigger)
        assert result is not None
        assert result["query"][-1]["content"] == "hello"

    def test_returns_none_no_query(self, llm):
        trigger = Topic(name="in", msg_type="String")
        mock_cb = MagicMock()
        mock_cb.get_output.return_value = None
        llm.trig_callbacks = {"in": mock_cb}
        llm.callbacks = {}

        result = llm._create_input(topic=trigger)
        assert result is None

    def test_chat_reset(self, llm):
        llm.config.chat_history = True
        llm.history.add_turn("old")
        llm.history.add_reply("fine")
        trigger = Topic(name="in", msg_type="String")
        mock_cb = MagicMock()
        mock_cb.get_output.return_value = "chat reset"
        llm.trig_callbacks = {"in": mock_cb}
        llm.callbacks = {}

        llm._execution_step(topic=trigger, msg=ROSString(data="chat reset"))
        assert llm.history.request() == []

    def test_chat_reset_keeps_the_system_prompt(self, llm):
        llm.config.chat_history = True
        llm.config._system_prompt = llm.history.system_prompt = "You are a robot"
        system = {"role": "system", "content": "You are a robot"}
        llm.history.add_turn("old")
        llm.history.add_reply("fine")
        trigger = Topic(name="in", msg_type="String")
        mock_cb = MagicMock()
        mock_cb.get_output.return_value = "chat reset"
        llm.trig_callbacks = {"in": mock_cb}
        llm.callbacks = {}

        llm._execution_step(topic=trigger, msg=ROSString(data="chat reset"))
        assert llm.history.request() == [system]

    @pytest.mark.parametrize("phrase", ["Chat reset.", "CHAT RESET!", " chat reset "])
    def test_chat_reset_phrase_ignores_case_and_punctuation(self, llm, phrase):
        llm.config.chat_history = True
        llm.history.add_turn("old")
        llm.history.add_reply("fine")
        trigger = Topic(name="in", msg_type="String")
        mock_cb = MagicMock()
        mock_cb.get_output.return_value = phrase
        llm.trig_callbacks = {"in": mock_cb}
        llm.callbacks = {}

        llm._execution_step(topic=trigger, msg=ROSString(data=phrase))
        assert llm.history.request() == []

    def test_chat_reset_with_a_template_on_a_string_topic(self, llm):
        llm.config.chat_history = True
        llm.history.add_turn("old")
        llm.history.add_reply("fine")
        trigger = Topic(name="in", msg_type="String")
        callback = trigger.msg_type.callback(trigger)
        callback._template = get_prompt_template("Answer briefly: {{ in }}")
        callback.callback(ROSString(data="chat reset"))
        llm.trig_callbacks = {"in": callback}
        llm.callbacks = {}

        llm._execution_step(topic=trigger, msg=callback.msg)
        assert llm.history.request() == []

    def test_a_reset_is_not_a_missing_input(self, llm, mock_model_client):
        llm.config.chat_history = True

        llm._execution_step(
            topic=_ask(llm, "chat reset"), msg=ROSString(data="chat reset")
        )

        mock_model_client.inference.assert_not_called()
        llm.get_logger().warning.assert_not_called()
        assert "reset" in llm.get_logger().debug.call_args.args[0]

    def test_chat_reset_needs_history_on(self, llm):
        llm.config.chat_history = False
        trigger = Topic(name="in", msg_type="String")
        mock_cb = MagicMock()
        mock_cb.get_output.return_value = "chat reset"
        llm.trig_callbacks = {"in": mock_cb}
        llm.callbacks = {}

        result = llm._create_input(topic=trigger)
        assert result["query"][-1]["content"] == "chat reset"

    def test_includes_tools(self, llm):
        llm.config._tool_descriptions = [{"function": {"name": "test_tool"}}]
        trigger = Topic(name="in", msg_type="String")
        mock_cb = MagicMock()
        mock_cb.get_output.return_value = "hello"
        llm.trig_callbacks = {"in": mock_cb}
        llm.callbacks = {}

        result = llm._create_input(topic=trigger)
        assert "tools" in result


def _ask(llm, text):
    """A trigger message on the input topic"""
    trigger = Topic(name="in", msg_type="String")
    mock_cb = MagicMock()
    mock_cb.get_output.return_value = text
    llm.trig_callbacks = {"in": mock_cb}
    llm.callbacks = {}
    return trigger


def _retrieving(llm, document):
    """RAG that finds one document"""
    llm.config.enable_rag = True
    llm.db_client = MagicMock()
    llm.db_client.query.return_value = {
        "output": {"metadatas": [{}], "documents": [document]}
    }


class TestLLMHistory:
    def test_without_history_the_request_is_the_system_prompt_and_the_turn(
        self, llm, mock_model_client
    ):
        llm.config.chat_history = False
        llm.config._system_prompt = llm.history.system_prompt = "sys"
        _retrieving(llm, "doc")

        llm._execution_step(topic=_ask(llm, "hello"))
        second = llm._create_input(topic=_ask(llm, "again"))

        assert mock_model_client.inference.call_args.args[0]["query"] == [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "doc\nhello"},
        ]
        assert second["query"] == [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "doc\nagain"},
        ]

    def test_without_history_a_template_renders_the_turn(self, llm):
        llm.config.chat_history = False
        llm.component_prompt = get_prompt_template("Answer briefly: {{ in }}")

        result = llm._create_input(topic=_ask(llm, "hello"))

        assert result["query"] == [{"role": "user", "content": "Answer briefly: hello"}]

    def test_earlier_turns_are_sent_as_said_without_their_documents(
        self, llm, mock_model_client
    ):
        llm.config.chat_history = True
        _retrieving(llm, "doc")

        llm._execution_step(topic=_ask(llm, "hello"))
        second = llm._create_input(topic=_ask(llm, "again"))

        assert second["query"] == [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "test"},
            {"role": "user", "content": "doc\nagain"},
        ]

    def test_a_streamed_reply_is_kept_without_the_replies_before_it(
        self, llm, mock_model_client
    ):
        llm.config.chat_history = True
        llm.config.stream = True
        llm._in_think_block = False
        llm._swallow_stream_ws = False
        llm.result_partial = []
        llm.result_complete = []
        replies = iter([["Sure", "."], ["Yes", "."]])
        mock_model_client.inference.side_effect = lambda _: {
            "output": iter(next(replies))
        }

        llm._execution_step(topic=_ask(llm, "hello"))
        llm._execution_step(topic=_ask(llm, "again"))
        third = llm._create_input(topic=_ask(llm, "once more"))

        assert third["query"] == [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "Sure."},
            {"role": "user", "content": "again"},
            {"role": "assistant", "content": "Yes."},
            {"role": "user", "content": "once more"},
        ]

    def test_a_failed_call_leaves_no_turn(self, llm, mock_model_client):
        llm.config.chat_history = True
        mock_model_client.inference.return_value = None

        llm._execution_step(topic=_ask(llm, "hello"))
        second = llm._create_input(topic=_ask(llm, "again"))

        assert second["query"] == [{"role": "user", "content": "again"}]

    def test_the_history_is_capped_in_whole_turns(self, llm, mock_model_client):
        llm.config.chat_history = True
        llm.config.history_size = 3
        # a fresh result each call: publishing consumes the dict
        mock_model_client.inference.side_effect = lambda _: {"output": "test"}

        for text in ["one", "two", "three", "four"]:
            llm._execution_step(topic=_ask(llm, text))
        # four turns is within a third over the cap of three
        assert [m["content"] for m in llm.history.request() if m["role"] == "user"] == [
            "one",
            "two",
            "three",
            "four",
        ]

        llm._execution_step(topic=_ask(llm, "five"))
        # five is past it: trimmed back to three, the newest
        assert llm.history.request() == [
            {"role": "user", "content": "three"},
            {"role": "assistant", "content": "test"},
            {"role": "user", "content": "four"},
            {"role": "assistant", "content": "test"},
            {"role": "user", "content": "five"},
            {"role": "assistant", "content": "test"},
        ]

    def test_summarize_mode_folds_the_dropped_turns_by_one_call(
        self, llm, mock_model_client
    ):
        llm.config.chat_history = True
        llm.config.history_size = 2
        llm.config.history_compaction = "summarize"

        def model(request):
            if request["query"][0]["content"] == LLM._SUMMARY_PROMPT:
                assert request["stream"] is False
                assert "user: one" in request["query"][1]["content"]
                return {"output": "<think>hm</think>The user said one."}
            return {"output": "test"}

        mock_model_client.inference.side_effect = model

        for text in ["one", "two", "three", "four"]:
            llm._execution_step(topic=_ask(llm, text))

        sent = mock_model_client.inference.call_args.args[0]["query"]
        assert sent[0] == {
            "role": "user",
            "content": "Summary of the conversation so far:\nThe user said one.",
        }
        assert sent[1] == {"role": "assistant", "content": "Understood."}
        assert [m["content"] for m in sent[2:] if m["role"] == "user"] == [
            "three",
            "four",
        ]

    def test_a_failed_summary_lets_the_turns_go(self, llm, mock_model_client):
        llm.config.chat_history = True
        llm.config.history_size = 2
        llm.config.history_compaction = "summarize"
        mock_model_client.inference.side_effect = lambda request: (
            None
            if request["query"][0]["content"] == LLM._SUMMARY_PROMPT
            else {"output": "t"}
        )

        for text in ["one", "two", "three", "four"]:
            llm._execution_step(topic=_ask(llm, text))

        sent = mock_model_client.inference.call_args.args[0]["query"]
        assert sent[0] == {"role": "user", "content": "three"}
        assert "forgotten" in llm.get_logger().warning.call_args.args[0]

    def test_a_tool_calling_turn_is_kept_whole(self, llm, mock_model_client):
        llm.config.chat_history = True
        llm.config._tool_descriptions = [{"function": {"name": "test_tool"}}]
        llm._external_processors = {
            "test_tool": ([MagicMock(return_value="42")], "tool")
        }
        llm.config._tool_response_flags = {"test_tool": True}
        mock_model_client.inference.side_effect = [
            {
                "output": "",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "test_tool", "arguments": {}}}
                ],
            },
            {"output": "it is 42"},
        ]

        llm._execution_step(topic=_ask(llm, "how many?"))

        assert [m["role"] for m in llm.history.request()] == [
            "user",
            "assistant",
            "tool",
            "assistant",
        ]
        assert llm.history.request()[1]["tool_calls"][0]["id"] == "c1"
        assert llm.history.request()[2] == {
            "role": "tool",
            "tool_call_id": "c1",
            "content": "42",
        }
        # the reply to the results was asked with the whole turn so far
        second_request = mock_model_client.inference.call_args.args[0]["query"]
        assert [m["role"] for m in second_request] == ["user", "assistant", "tool"]


class TestLLMHistoryActions:
    def test_reset_history_keeps_the_system_prompt(self, llm):
        llm.history.system_prompt = "sys"
        llm.history.add_turn("hello")
        llm.history.add_reply("hi")

        ok, message = llm.reset_history.__wrapped__(llm)

        assert ok and message == "Chat history reset"
        assert llm.history.request() == [{"role": "system", "content": "sys"}]

    def test_get_history_is_the_conversation_as_text(self, llm):
        llm.history.add_turn("hello", "doc\nhello")
        llm.history.add_reply(
            "", tool_calls=[{"id": "c1", "function": {"name": "move"}}]
        )
        llm.history.add_tool_result("c1", "moved")
        llm.history.add_reply("hi")

        ok, text = llm.get_history.__wrapped__(llm)

        assert ok
        assert text == (
            "Conversation:\nuser: hello\nassistant: [called move]\n"
            "tool: moved\nassistant: hi"
        )

    def test_get_history_says_when_there_is_none(self, llm):
        assert llm.get_history.__wrapped__(llm) == (True, "The chat history is empty")

    def test_reading_is_a_planning_tool_and_resetting_an_execution_one(self, llm):
        assert json.loads(llm.get_history._action_description)["phase"] == "planning"
        assert json.loads(llm.reset_history._action_description)["phase"] == "execution"


class TestLLMHistoryBudget:
    def test_the_resolved_budget_trims_the_requests(self, llm, mock_model_client):
        llm.config.chat_history = True
        mock_model_client.inference.side_effect = lambda _: {"output": "test"}
        llm._history_budget = 190

        for text in ["one " * 40, "two " * 40, "three " * 40, "four " * 40]:
            llm._execution_step(topic=_ask(llm, text))

        assert len(llm.history.turns) < 4
        assert llm.history.turns[-1].utterance.startswith("four")


class TestLLMExecutionStep:
    def test_non_streaming(self, llm, mock_model_client):
        trigger = Topic(name="in", msg_type="String")
        mock_cb = MagicMock()
        mock_cb.get_output.return_value = "hello"
        llm.trig_callbacks = {"in": mock_cb}
        llm.callbacks = {}

        llm._execution_step(topic=trigger)
        mock_model_client.inference.assert_called_once()
        llm.publishers_dict["out"].publish.assert_called_once()

    def test_no_input_skips_inference(self, llm, mock_model_client):
        trigger = Topic(name="in", msg_type="String")
        mock_cb = MagicMock()
        mock_cb.get_output.return_value = None
        llm.trig_callbacks = {"in": mock_cb}
        llm.callbacks = {}

        llm._execution_step(topic=trigger)
        mock_model_client.inference.assert_not_called()

    def test_with_tool_calls(self, llm, mock_model_client):
        llm.config._tool_descriptions = [{"function": {"name": "test_tool"}}]
        mock_model_client.inference.return_value = {
            "output": "calling tool",
            "tool_calls": [
                {"function": {"name": "test_tool", "arguments": {"x": "1"}}}
            ],
        }

        # Register a mock tool
        mock_tool = MagicMock(return_value="tool_result")
        llm._external_processors = {
            "test_tool": ([mock_tool], "tool"),
        }
        llm.config._tool_response_flags = {"test_tool": False}

        trigger = Topic(name="in", msg_type="String")
        mock_cb = MagicMock()
        mock_cb.get_output.return_value = "do something"
        llm.trig_callbacks = {"in": mock_cb}
        llm.callbacks = {}

        llm._execution_step(topic=trigger)
        mock_tool.assert_called_once()

    def test_with_tool_calls_across_processes(
        self, llm, mock_model_client, launcher_processors
    ):
        """A tool registered in the recipe lives in the launcher process in a
        multiprocess launch, and is called from the component's own process"""
        calls = []

        def add_numbers(a: int, b: int) -> str:
            calls.append((a, b))
            return f"sum is {a + b}"

        llm.register_tool(
            tool=add_numbers,
            tool_description={"function": {"name": "add_numbers"}},
        )
        # as in the component's process, which gets the serialized processors
        llm._external_processors_json = launcher_processors(llm)

        mock_model_client.inference.return_value = {
            "output": "calling tool",
            "tool_calls": [
                {
                    "function": {
                        "name": "add_numbers",
                        "arguments": {"a": 2, "b": "3"},
                    }
                }
            ],
        }
        mock_cb = MagicMock()
        mock_cb.get_output.return_value = "add 2 and 3"
        llm.trig_callbacks = {"in": mock_cb}
        llm.callbacks = {}

        llm._execution_step(topic=Topic(name="in", msg_type="String"))

        assert calls == [(2, 3)]
        assert llm.history.request()[-1]["role"] == "tool"
        assert llm.history.request()[-1]["content"] == "sum is 5"


@pytest.fixture
def receive(llm):
    """A text arrives on a `StreamingString` trigger topic of the LLM"""
    topic = Topic(name="in", msg_type="StreamingString")
    callback = topic.msg_type.callback(topic)
    llm.trig_callbacks = {"in": callback}
    llm.callbacks = {}

    def receive(text, **streaming):
        callback.callback(StreamingString.convert(text, **streaming))
        llm._execution_step(topic=topic, msg=callback.msg)

    return receive


class TestLLMStreamedQuery:
    """The query arrives on a `StreamingString` topic, whole or in pieces"""

    @staticmethod
    def _asked(mock_model_client):
        """What the model was asked, one text for each call"""
        return [
            call.args[0]["query"][-1]["content"]
            for call in mock_model_client.inference.call_args_list
        ]

    def test_a_streaming_string_topic_can_be_the_query(
        self, rclpy_init, mock_model_client
    ):
        query = Topic(name="in", msg_type="StreamingString")
        comp = LLM(
            inputs=[query],
            outputs=[Topic(name="out", msg_type="String")],
            model_client=mock_model_client,
            trigger=query,
            component_name="test_llm_streamed_query",
        )
        assert "in" in comp.callbacks

    def test_a_whole_text_is_answered(self, receive, mock_model_client):
        receive("What time is it?")
        assert self._asked(mock_model_client) == ["What time is it?"]

    def test_a_streamed_text_is_answered_once_at_its_end(
        self, receive, mock_model_client
    ):
        receive("What time", stream=True, done=False)
        receive(" is it?", stream=True, done=False)
        mock_model_client.inference.assert_not_called()
        receive("", stream=True, done=True)
        assert self._asked(mock_model_client) == ["What time is it?"]

    def test_the_template_of_the_topic_renders_the_whole_text(
        self, llm, receive, mock_model_client
    ):
        template = get_prompt_template("Answer briefly: {{ in }}")
        llm.trig_callbacks["in"]._template = template
        receive("What time", stream=True, done=False)
        receive(" is it?", stream=True, done=True)
        assert self._asked(mock_model_client) == ["Answer briefly: What time is it?"]

    def test_the_template_of_the_topic_can_name_the_speaker(
        self, llm, receive, mock_model_client
    ):
        template = "{% if speaker %}{{ speaker }} says: {% endif %}{{ in }}"
        llm.trig_callbacks["in"]._template = get_prompt_template(template)
        receive("What time is it?", speaker="ana")
        receive("And the date?")
        assert self._asked(mock_model_client) == [
            "ana says: What time is it?",
            "And the date?",
        ]

    def test_the_reset_phrase_is_read_from_the_whole_text(
        self, llm, receive, mock_model_client
    ):
        llm.config.chat_history = True
        llm.history.add_turn("old")
        llm.history.add_reply("fine")
        receive("chat", stream=True, done=False)
        receive(" reset", stream=True, done=True)
        assert llm.history.request() == []
        mock_model_client.inference.assert_not_called()

    def test_the_reset_phrase_is_read_without_the_template_of_the_topic(
        self, llm, receive, mock_model_client
    ):
        llm.config.chat_history = True
        template = "{% if speaker %}{{ speaker }} says: {% endif %}{{ in }}"
        llm.trig_callbacks["in"]._template = get_prompt_template(template)
        for said in ({"speaker": "ana"}, {"stream": True}):
            llm.history.add_turn("old")
            llm.history.add_reply("fine")
            receive("chat reset", **said)
            assert llm.history.request() == []
        mock_model_client.inference.assert_not_called()

    def test_the_reply_carries_the_turn_of_the_text_it_answers(self, llm, receive):
        receive("What time is it?", turn_id=7)
        assert llm.publishers_dict["out"].publish.call_args.kwargs["turn_id"] == 7

    def test_every_piece_of_a_streamed_reply_carries_the_turn(
        self, llm, receive, mock_model_client
    ):
        llm.config.stream = True
        llm._in_think_block = False
        llm._swallow_stream_ws = False
        llm.result_partial = []
        llm.result_complete = []
        mock_model_client.inference.return_value = {
            "output": iter(["Noon", ".", " Lunch", "."])
        }
        receive("What time is it?", turn_id=7)
        pieces = llm.publishers_dict["out"].publish.call_args_list
        assert [piece.args[0] for piece in pieces] == ["Noon.", " Lunch.", ""]
        assert all(piece.kwargs["turn_id"] == 7 for piece in pieces)

    def test_a_reply_still_streamed_when_the_next_text_arrives_ends_under_its_turn(
        self, llm, receive, mock_model_client
    ):
        llm.config.stream = True
        llm._in_think_block = False
        llm._swallow_stream_ws = False
        llm.result_partial = []
        llm.result_complete = []
        streaming, go_on = threading.Event(), threading.Event()

        def slow():
            yield from ["One", "."]
            streaming.set()
            go_on.wait(2)
            yield from [" Two", "."]

        replies = iter([slow(), iter(["Yes", "."])])
        mock_model_client.inference.side_effect = lambda _: {"output": next(replies)}
        first = threading.Thread(target=receive, args=("First",), kwargs={"turn_id": 7})
        first.start()
        assert streaming.wait(2)
        receive("Second", turn_id=8)
        go_on.set()
        first.join(2)
        pieces = llm.publishers_dict["out"].publish.call_args_list
        # the text of turn 8 cut the reply to turn 7 short
        assert [(piece.args[0], piece.kwargs["turn_id"]) for piece in pieces] == [
            ("One.", 7),
            ("Yes.", 8),
            ("", 8),
            ("", 7),
        ]

    def test_a_text_without_a_turn_is_answered_without_one(
        self, llm, receive, mock_model_client
    ):
        mock_model_client.inference.side_effect = lambda _: {"output": "test"}
        receive("What time is it?", turn_id=7)
        receive("And tomorrow?")
        assert llm.publishers_dict["out"].publish.call_args.kwargs["turn_id"] == 0


class TestLLMToolCallHistory:
    """The history records a tool call exchange as OpenAI-compatible servers
    expect it: the assistant message with its tool calls, then one tool message
    per call with the call's id"""

    def _call_tools(self, llm, mock_model_client, tool_calls, tool, follow_up=None):
        """Run a step in which the model calls the tools. With a follow_up
        reply, the results are sent back to the model, which replies with it"""
        llm.config._tool_descriptions = [{"function": {"name": "get_battery"}}]
        llm.config._tool_response_flags = {"get_battery": follow_up is not None}
        llm._external_processors = {"get_battery": ([tool], "Function")}
        replies = [{"output": "", "tool_calls": tool_calls}]
        if follow_up is not None:
            replies.append({"output": follow_up})
        mock_model_client.inference.side_effect = replies
        mock_cb = MagicMock()
        mock_cb.get_output.return_value = "battery?"
        llm.trig_callbacks = {"in": mock_cb}
        llm.callbacks = {}
        llm._execution_step(topic=Topic(name="in", msg_type="String"))

    def test_the_calls_and_their_results_are_paired_by_id(self, llm, mock_model_client):
        calls = [
            {
                "id": "call_abc",
                "function": {"name": "get_battery", "arguments": {"unit": "percent"}},
            }
        ]

        self._call_tools(llm, mock_model_client, calls, lambda unit: f"87 {unit}")

        assistant, tool = llm.history.request()[-2:]
        assert assistant["role"] == "assistant"
        assert assistant["tool_calls"] == [
            {
                "id": "call_abc",
                "type": "function",
                "function": {"name": "get_battery", "arguments": {"unit": "percent"}},
            }
        ]
        assert tool == {
            "role": "tool",
            "tool_call_id": "call_abc",
            "content": "87 percent",
        }

    def test_values_written_as_json_strings_reach_the_tool_decoded(
        self, llm, mock_model_client
    ):
        received = {}

        def get_battery(**kwargs):
            received.update(kwargs)
            return "87"

        arguments = {"count": "3", "where": ' {"room": "lab"} ', "name": " kitchen "}
        calls = [{"function": {"name": "get_battery", "arguments": arguments}}]

        self._call_tools(llm, mock_model_client, calls, get_battery)

        assert received == {"count": 3, "where": {"room": "lab"}, "name": "kitchen"}

    def test_calls_without_an_id_get_one(self, llm, mock_model_client):
        """Ollama and the built-in local model give no ids"""
        calls = [{"function": {"name": "get_battery", "arguments": {"unit": "%"}}}]

        self._call_tools(llm, mock_model_client, calls, lambda unit: "87")

        assistant, tool = llm.history.request()[-2:]
        assert assistant["tool_calls"][0]["id"] == tool["tool_call_id"] == "call_0"

    def test_a_failed_call_leaves_no_unanswered_calls(self, llm, mock_model_client):
        def failing(unit):
            raise RuntimeError("boom")

        calls = [{"function": {"name": "get_battery", "arguments": {"unit": "%"}}}]

        self._call_tools(llm, mock_model_client, calls, failing)

        assert llm.history.request()[-1]["role"] == "assistant"
        assert "tool_calls" not in llm.history.request()[-1]

    def test_the_reply_to_the_results_is_recorded_without_think_tokens(
        self, llm, mock_model_client
    ):
        calls = [
            {
                "id": "call_abc",
                "function": {"name": "get_battery", "arguments": {"unit": "%"}},
            }
        ]

        self._call_tools(
            llm,
            mock_model_client,
            calls,
            lambda unit: "87",
            follow_up="<think>\nthe tool said 87\n</think>\n\nBattery is at 87%.",
        )

        call, result, reply = llm.history.request()[-3:]
        assert call["tool_calls"][0]["id"] == "call_abc"
        assert result["tool_call_id"] == "call_abc"
        assert reply == {"role": "assistant", "content": "Battery is at 87%."}
        assert (
            llm.publishers_dict["out"].publish.call_args[0][0] == "Battery is at 87%."
        )


class TestLLMThinkTokens:
    THINKING = "<think>\nreasoning here\n</think>\n\nParis."

    def _run_step(self, llm, mock_model_client, text=None):
        mock_model_client.inference.return_value = {"output": text or self.THINKING}
        mock_cb = MagicMock()
        mock_cb.get_output.return_value = "capital of France?"
        llm.trig_callbacks = {"in": mock_cb}
        llm.callbacks = {}
        llm._execution_step(topic=Topic(name="in", msg_type="String"))
        return llm.publishers_dict["out"].publish.call_args[0][0]

    def test_stripped_by_default(self, llm, mock_model_client):
        assert self._run_step(llm, mock_model_client) == "Paris."

    def test_kept_when_disabled(self, llm, mock_model_client):
        llm.config.strip_think_tokens = False
        assert self._run_step(llm, mock_model_client) == self.THINKING

    def test_unterminated_think_block_stripped_with_warning(
        self, llm, mock_model_client
    ):
        """A block truncated by max_new_tokens has no closing tag but must
        still be stripped, and the component should warn about it."""
        truncated = "<think>\nreasoning cut off by the token limit"
        assert self._run_step(llm, mock_model_client, text=truncated) == ""
        llm.get_logger.return_value.warning.assert_called_once()

    def test_stream_tokens_filtered(self, llm):
        """Think tokens are dropped, including the whitespace models emit
        after the closing tag — the answer must not start with blank lines."""
        llm.config.break_character = ""
        llm._in_think_block = False
        llm._swallow_stream_ws = False
        llm.result_partial = []
        llm.result_complete = []

        for token in ["<think>", "\n", "reasoning", "</think>", "\n\n", "\nParis."]:
            llm._LLM__process_stream_token(token, 0)

        publish = llm.publishers_dict["out"].publish
        publish.assert_called_once()
        assert publish.call_args[0][0] == "Paris."

    def test_stream_unterminated_think_warns(self, llm):
        """A stream that ends inside a think block must warn, same as the
        non-streaming path."""
        llm.config.break_character = ""
        llm._in_think_block = False
        llm._swallow_stream_ws = False
        llm.result_partial = []
        llm.result_complete = []

        for token in ["<think>", "reasoning cut off by the token limit"]:
            llm._LLM__process_stream_token(token, 0)
        llm._LLM__finalize_stream(0)

        llm.get_logger.return_value.warning.assert_called_once()
        # nothing of the block is published, only the end of the reply
        publish = llm.publishers_dict["out"].publish
        assert [call.args[0] for call in publish.call_args_list] == [""]


class TestLLMStreamCleanup:
    def test_generator_closed_when_publish_raises(self, llm):
        """An abandoned stream must be finalized immediately so it releases
        held resources (e.g. the local model lock) instead of waiting for
        garbage collection."""
        closed = []

        def stream():
            try:
                yield "one. "
                yield "two. "
            finally:
                closed.append(True)

        llm.config.break_character = ""
        llm._in_think_block = False
        llm._swallow_stream_ws = False
        llm.result_partial = []
        llm.result_complete = []
        llm.publishers_dict["out"].publish.side_effect = RuntimeError(
            "publisher destroyed"
        )

        # keep a reference so finalization cannot come from refcounting
        result = {"output": stream()}
        # publishing the end of the broken reply raises as well
        with pytest.raises(RuntimeError):
            llm._LLM__handle_streaming_generator(result, 0)

        assert closed == [True]


class TestLLMStreamEnd:
    """A streamed reply is ended once, by a text marked done, however it ends"""

    @pytest.fixture
    def streaming(self, llm):
        llm.config.stream = True
        llm.config.chat_history = True
        llm._in_think_block = False
        llm._swallow_stream_ws = False
        llm.result_partial = []
        llm.result_complete = []
        return llm

    @staticmethod
    def _reply(llm, question, tokens):
        """The model streams a reply to a question"""
        llm.history.add_turn(question)
        llm._LLM__handle_streaming_generator({"output": tokens}, 0)

    @staticmethod
    def _published(llm):
        """The texts published since the last call, as (text, done)"""
        publish = llm.publishers_dict["out"].publish
        texts = [
            (call.args[0], call.kwargs.get("done", True))
            for call in publish.call_args_list
        ]
        publish.reset_mock()
        return texts

    @staticmethod
    def _broken(tokens):
        """A stream that fails after its tokens"""
        yield from tokens
        raise RuntimeError("connection lost")

    def test_token_by_token_the_end_is_sent_when_the_stream_ends(self, streaming):
        streaming.config.break_character = ""
        self._reply(streaming, "q", iter(["Noon", "."]))
        assert self._published(streaming) == [
            ("Noon", False),
            (".", False),
            ("", True),
        ]

    def test_an_empty_token_does_not_end_the_reply(self, streaming):
        streaming.config.break_character = ""
        self._reply(streaming, "q", iter(["Noon", "", ".", ""]))
        assert self._published(streaming) == [
            ("Noon", False),
            (".", False),
            ("", True),
        ]

    def test_a_stream_that_breaks_off_is_ended_and_kept(self, streaming):
        self._reply(streaming, "q1", self._broken(["Noon", ".", " It", " is"]))
        assert self._published(streaming) == [("Noon.", False), (" It is", True)]
        streaming.health_status.set_fail_algorithm.assert_called_once()

        self._reply(streaming, "q2", iter(["Yes", "."]))
        assert self._published(streaming) == [("Yes.", False), ("", True)]
        assert [message["content"] for message in streaming.history.request()] == [
            "q1",
            "Noon. It is",
            "q2",
            "Yes.",
        ]

    def test_a_stream_that_fails_before_any_token_sends_nothing(self, streaming):
        self._reply(streaming, "q1", self._broken([]))
        assert self._published(streaming) == []
        assert not streaming.history.current.answered

    def test_a_stream_that_breaks_off_while_thinking_leaves_the_next_reply_whole(
        self, streaming
    ):
        self._reply(streaming, "q1", self._broken(["<think>", "hmm"]))
        self._reply(streaming, "q2", iter(["Yes", "."]))
        assert self._published(streaming) == [("Yes.", False), ("", True)]


class TestLLMInterruption:
    """The user interrupts: the reply is cut short, the conversation keeps the
    part of it that was spoken, and a turn of which no reply was heard is
    answered together with the next one"""

    @pytest.fixture
    def llm(self, llm):
        llm.config.stream = True
        llm.config.chat_history = True
        llm._in_think_block = False
        llm._swallow_stream_ws = False
        llm.result_partial = []
        llm.result_complete = []
        return llm

    @staticmethod
    def _signal(llm, kind, turn_id, **fields):
        """A voice signal arrives"""
        llm._voice_signal_callback(VoiceSignal.convert(kind, turn_id=turn_id, **fields))

    @staticmethod
    def _streams(mock_model_client, *replies):
        """The model streams these replies, one for each call"""
        replies = iter(replies)
        mock_model_client.inference.side_effect = lambda _: {
            "output": iter(next(replies))
        }

    @staticmethod
    def _asked(mock_model_client):
        """The messages of the last call on the model"""
        return mock_model_client.inference.call_args.args[0]["query"]

    @staticmethod
    def _published(llm):
        """The texts published, as (text, turn, done)"""
        return [
            (call.args[0], call.kwargs["turn_id"], call.kwargs.get("done", True))
            for call in llm.publishers_dict["out"].publish.call_args_list
        ]

    @pytest.mark.parametrize(
        "msg_type, heard", [("StreamingString", True), ("String", False)]
    )
    def test_the_signals_are_heard_when_an_input_carries_turns(
        self, rclpy_init, mock_model_client, msg_type, heard
    ):
        comp = LLM(
            inputs=[Topic(name="in", msg_type=msg_type)],
            outputs=[Topic(name="out", msg_type="String")],
            model_client=mock_model_client,
            component_name=f"test_llm_hears_{msg_type.lower()}",
        )
        mock_component_internals(comp)
        comp.create_publisher = MagicMock()
        comp.create_subscription = MagicMock()
        comp.destroy_publisher = MagicMock()
        comp.destroy_subscription = MagicMock()
        with patch.object(ModelComponent, "custom_on_activate"):
            comp.custom_on_activate()
        assert comp.create_subscription.called == heard
        if heard:
            callback = comp.create_subscription.call_args.args[2]
            assert callback == comp._voice_signal_callback
        with patch.object(ModelComponent, "custom_on_deactivate"):
            comp.custom_on_deactivate()
        assert comp.destroy_subscription.called == heard

    def test_an_interruption_cuts_the_reply_short(
        self, llm, receive, mock_model_client
    ):
        closed = []

        def tokens():
            try:
                yield from ["One", ".", " Two"]
                # the user starts turn 8 while turn 7 is being answered
                self._signal(llm, VoiceSignal.INTERRUPTED, 8)
                yield from [".", " Three", "."]
            finally:
                closed.append(True)

        replies = iter([tokens(), iter(["Yes", "."])])
        mock_model_client.inference.side_effect = lambda _: {"output": next(replies)}
        receive("Tell me a story.", turn_id=7)
        assert self._published(llm) == [("One.", 7, False), ("", 7, True)]
        assert closed == [True]
        assert not llm.history.current.answered
        # nothing of it is left for the next reply
        receive("Is it long?", turn_id=8)
        assert self._published(llm)[2:] == [("Yes.", 8, False), ("", 8, True)]
        assert llm.history.current.replies == [{"role": "assistant", "content": "Yes."}]

    def test_a_text_without_a_turn_is_not_cut(self, llm, receive, mock_model_client):
        self._signal(llm, VoiceSignal.INTERRUPTED, 8)
        self._streams(mock_model_client, ["One", "."])
        receive("Hello.")
        assert self._published(llm) == [("One.", 0, False), ("", 0, True)]

    def test_a_reply_cut_short_late_leaves_the_next_reply_alone(
        self, llm, receive, mock_model_client
    ):
        asked, first_token = threading.Event(), threading.Event()

        def late():
            asked.set()
            first_token.wait(2)
            yield from ["Late", "."]

        replies = iter([late(), iter(["Yes", ".", " Sure", "."])])
        mock_model_client.inference.side_effect = lambda _: {"output": next(replies)}
        first = threading.Thread(target=receive, args=("One",), kwargs={"turn_id": 7})
        first.start()
        assert asked.wait(2)
        self._signal(llm, VoiceSignal.INTERRUPTED, 8)
        # turn 8 is answered while the reply to turn 7 waits for its first token
        receive("One and two", turn_id=8)
        first_token.set()
        first.join(2)
        assert self._published(llm) == [
            ("Yes.", 8, False),
            (" Sure.", 8, False),
            ("", 8, True),
            ("", 7, True),
        ]
        assert self._asked(mock_model_client) == [
            {"role": "user", "content": "One and two"}
        ]
        assert llm.history.current.replies == [
            {"role": "assistant", "content": "Yes. Sure."}
        ]

    def test_a_reply_spoken_in_part_is_kept_as_the_part_that_was_spoken(
        self, llm, receive, mock_model_client
    ):
        self._streams(mock_model_client, ["One", ".", " Two", "."], ["Yes", "."])
        receive("Tell me a story.", turn_id=7)
        self._signal(llm, VoiceSignal.AGENT_STARTED, 7)
        self._signal(llm, VoiceSignal.INTERRUPTED, 8)
        self._signal(llm, VoiceSignal.AGENT_STOPPED, 7, complete=False, text="One.")
        receive("Is it long?", turn_id=8)
        assert self._asked(mock_model_client) == [
            {"role": "user", "content": "Tell me a story."},
            {"role": "assistant", "content": "One."},
            {"role": "user", "content": "Is it long?"},
        ]

    def test_a_reply_spoken_to_its_end_is_kept_whole(
        self, llm, receive, mock_model_client
    ):
        self._streams(mock_model_client, ["One", ".", " Two", "."], ["Yes", "."])
        receive("Tell me a story.", turn_id=7)
        self._signal(llm, VoiceSignal.AGENT_STARTED, 7)
        self._signal(llm, VoiceSignal.AGENT_STOPPED, 7, complete=True, text="One. Two.")
        # the user starts to speak as the reply ends
        self._signal(llm, VoiceSignal.INTERRUPTED, 8)
        receive("Is it long?", turn_id=8)
        assert self._asked(mock_model_client) == [
            {"role": "user", "content": "Tell me a story."},
            {"role": "assistant", "content": "One. Two."},
            {"role": "user", "content": "Is it long?"},
        ]

    def test_a_reply_stopped_by_the_speaker_is_not_generated_further(
        self, llm, receive, mock_model_client
    ):
        def tokens():
            yield from ["One", ".", " Two", "."]
            self._signal(llm, VoiceSignal.AGENT_STARTED, 7)
            self._signal(llm, VoiceSignal.AGENT_STOPPED, 7, complete=False, text="One.")
            yield from [" Three", "."]

        mock_model_client.inference.return_value = {"output": tokens()}
        receive("Tell me a story.", turn_id=7)
        assert self._published(llm)[-2:] == [(" Two.", 7, False), ("", 7, True)]
        assert llm.history.current.replies == [{"role": "assistant", "content": "One."}]

    def test_a_turn_of_which_no_reply_was_heard_is_answered_with_the_next(
        self, llm, receive, mock_model_client
    ):
        self._streams(
            mock_model_client, ["Hi", "."], ["It", "."], ["Paris", "."], ["Rome", "."]
        )
        receive("Hello.", turn_id=6)
        self._signal(llm, VoiceSignal.AGENT_STARTED, 6)
        self._signal(llm, VoiceSignal.AGENT_STOPPED, 6, complete=True, text="Hi.")
        receive("What is the capital", turn_id=7)
        # the user goes on before any of the reply is spoken
        self._signal(llm, VoiceSignal.INTERRUPTED, 8)
        receive("of France?", turn_id=8)
        assert self._asked(mock_model_client) == [
            {"role": "user", "content": "Hello."},
            {"role": "assistant", "content": "Hi."},
            {"role": "user", "content": "What is the capital of France?"},
        ]
        # and once more
        self._signal(llm, VoiceSignal.INTERRUPTED, 9)
        receive("And of Italy?", turn_id=9)
        assert self._asked(mock_model_client)[-1] == {
            "role": "user",
            "content": "What is the capital of France? And of Italy?",
        }
        assert len(llm.history.turns) == 2

    def test_without_history_such_a_turn_is_still_answered_with_the_next(
        self, llm, receive, mock_model_client
    ):
        llm.config.chat_history = False
        self._streams(mock_model_client, ["Hi", "."], ["It", "."], ["Paris", "."])
        receive("Hello.", turn_id=6)
        self._signal(llm, VoiceSignal.AGENT_STARTED, 6)
        receive("What is the capital", turn_id=7)
        self._signal(llm, VoiceSignal.INTERRUPTED, 8)
        receive("of France?", turn_id=8)
        assert self._asked(mock_model_client) == [
            {"role": "user", "content": "What is the capital of France?"}
        ]

    def test_the_text_of_the_next_turn_interrupts_without_a_signal(
        self, llm, receive, mock_model_client
    ):
        self._streams(mock_model_client, ["Hi", "."], ["It", "."], ["Paris", "."])
        receive("Hello.", turn_id=6)
        self._signal(llm, VoiceSignal.AGENT_STARTED, 6)
        self._signal(llm, VoiceSignal.AGENT_STOPPED, 6, complete=True, text="Hi.")
        receive("What is the capital", turn_id=7)
        # the text of turn 8 arrives before the signal of its interruption
        receive("of France?", turn_id=8)
        assert self._asked(mock_model_client)[-1] == {
            "role": "user",
            "content": "What is the capital of France?",
        }

    def test_a_reply_reported_as_spoken_in_part_after_the_next_turn_is_corrected(
        self, llm, receive, mock_model_client
    ):
        self._streams(
            mock_model_client, ["One", ".", " Two", "."], ["Yes", "."], ["No", "."]
        )
        receive("Tell me a story.", turn_id=7)
        self._signal(llm, VoiceSignal.AGENT_STARTED, 7)
        receive("Is it long?", turn_id=8)
        # the speaker reports what it spoke of the reply to turn 7 only now
        self._signal(llm, VoiceSignal.AGENT_STOPPED, 7, complete=False, text="One.")
        self._signal(llm, VoiceSignal.AGENT_STARTED, 8)
        self._signal(llm, VoiceSignal.AGENT_STOPPED, 8, complete=True, text="Yes.")
        receive("Really?", turn_id=9)
        assert self._asked(mock_model_client) == [
            {"role": "user", "content": "Tell me a story."},
            {"role": "assistant", "content": "One."},
            {"role": "user", "content": "Is it long?"},
            {"role": "assistant", "content": "Yes."},
            {"role": "user", "content": "Really?"},
        ]

    def test_a_reply_without_a_turn_stopped_leaves_the_reply_to_a_turn_alone(
        self, llm, receive, mock_model_client
    ):
        self._streams(mock_model_client, ["One", ".", " Two", "."])
        receive("Tell me a story.", turn_id=7)
        # the speaker stops a text that came from elsewhere
        self._signal(llm, VoiceSignal.AGENT_STOPPED, 0, complete=False, text="Other.")
        assert llm.history.current.replies == [
            {"role": "assistant", "content": "One. Two."}
        ]

    def test_without_a_speaker_that_reports_its_speech_no_turn_is_joined(
        self, llm, receive, mock_model_client
    ):
        self._streams(mock_model_client, ["One", "."], ["Two", "."])
        receive("First.", turn_id=7)
        self._signal(llm, VoiceSignal.INTERRUPTED, 8)
        receive("Second.", turn_id=8)
        assert self._asked(mock_model_client) == [
            {"role": "user", "content": "First."},
            {"role": "assistant", "content": "One."},
            {"role": "user", "content": "Second."},
        ]


class TestLLMInterimGeneration:
    """With `interim_generation` the reply is prepared on an interim text of the
    user's turn and held until the turn is over"""

    @pytest.fixture
    def llm(self, llm):
        llm.config.stream = True
        llm.config.interim_generation = True
        llm.config.chat_history = True
        llm._in_think_block = False
        llm._swallow_stream_ws = False
        llm.result_partial = []
        llm.result_complete = []
        return llm

    @staticmethod
    def _streams(mock_model_client, *replies):
        """The model streams these replies, one for each call"""
        replies = iter(replies)
        mock_model_client.inference.side_effect = lambda _: {
            "output": iter(next(replies))
        }

    @staticmethod
    def _asked(mock_model_client):
        """What the model was asked, one text for each call"""
        return [
            call.args[0]["query"][-1]["content"]
            for call in mock_model_client.inference.call_args_list
        ]

    @staticmethod
    def _published(llm):
        """The texts published, as (text, turn, done)"""
        return [
            (call.args[0], call.kwargs["turn_id"], call.kwargs["done"])
            for call in llm.publishers_dict["out"].publish.call_args_list
        ]

    def test_the_reply_to_an_interim_text_is_held(
        self, llm, receive, mock_model_client
    ):
        self._streams(mock_model_client, ["Noon", "."])
        receive("What time is it?", done=False, turn_id=7)
        assert self._asked(mock_model_client) == ["What time is it?"]
        llm.publishers_dict["out"].publish.assert_not_called()

    def test_it_is_published_when_the_turn_ends_with_the_same_text(
        self, llm, receive, mock_model_client
    ):
        self._streams(mock_model_client, ["Noon", "."])
        receive("What time is it?", done=False, turn_id=7)
        receive("What time is it?", turn_id=7)
        assert self._asked(mock_model_client) == ["What time is it?"]
        assert self._published(llm) == [("Noon.", 7, False), ("", 7, True)]
        assert llm.history.current.replies == [
            {"role": "assistant", "content": "Noon."}
        ]

    def test_a_turn_that_ends_with_another_text_is_answered_anew(
        self, llm, receive, mock_model_client
    ):
        self._streams(mock_model_client, ["Soon", "."], ["Noon", "."])
        receive("What time", done=False, turn_id=7)
        receive("What time is it?", turn_id=7)
        assert self._asked(mock_model_client) == ["What time", "What time is it?"]
        assert self._published(llm) == [("Noon.", 7, False), ("", 7, True)]
        # nothing is left of the reply that was dropped
        assert [turn.utterance for turn in llm.history.turns] == ["What time is it?"]
        assert llm.history.current.replies == [
            {"role": "assistant", "content": "Noon."}
        ]

    def test_a_newer_interim_text_has_the_reply_prepared_anew(
        self, llm, receive, mock_model_client
    ):
        self._streams(mock_model_client, ["Soon", "."], ["Noon", "."])
        receive("What time", done=False, turn_id=7)
        receive("What time is it?", done=False, turn_id=7)
        llm.publishers_dict["out"].publish.assert_not_called()
        receive("What time is it?", turn_id=7)
        assert self._asked(mock_model_client) == ["What time", "What time is it?"]
        assert self._published(llm) == [("Noon.", 7, False), ("", 7, True)]

    def test_the_same_interim_text_again_leaves_the_reply_alone(
        self, llm, receive, mock_model_client
    ):
        self._streams(mock_model_client, ["Noon", "."])
        receive("What time is it?", done=False, turn_id=7)
        receive("What time is it?", done=False, turn_id=7)
        receive("What time is it?", turn_id=7)
        assert self._asked(mock_model_client) == ["What time is it?"]
        assert self._published(llm) == [("Noon.", 7, False), ("", 7, True)]

    def test_a_reply_released_while_it_is_generated_goes_on_as_it_comes(
        self, llm, receive, mock_model_client
    ):
        held, go_on = threading.Event(), threading.Event()

        def slow():
            yield from ["One", "."]
            held.set()
            go_on.wait(2)
            yield from [" Two", "."]

        mock_model_client.inference.return_value = {"output": slow()}
        interim = threading.Thread(
            target=receive,
            args=("Tell me a story.",),
            kwargs={"done": False, "turn_id": 7},
        )
        interim.start()
        assert held.wait(2)
        llm.publishers_dict["out"].publish.assert_not_called()
        receive("Tell me a story.", turn_id=7)
        assert self._published(llm) == [("One.", 7, False)]
        go_on.set()
        interim.join(2)
        assert self._published(llm) == [
            ("One.", 7, False),
            (" Two.", 7, False),
            ("", 7, True),
        ]

    def test_a_reply_dropped_while_it_is_generated_is_stopped(
        self, llm, receive, mock_model_client
    ):
        closed = []
        held, go_on = threading.Event(), threading.Event()

        def slow():
            try:
                yield from ["Soon", "."]
                held.set()
                go_on.wait(2)
                yield from [" Very", " soon", "."]
            finally:
                closed.append(True)

        replies = iter([slow(), iter(["Noon", "."])])
        mock_model_client.inference.side_effect = lambda _: {"output": next(replies)}
        interim = threading.Thread(
            target=receive, args=("What time",), kwargs={"done": False, "turn_id": 7}
        )
        interim.start()
        assert held.wait(2)
        receive("What time is it?", turn_id=7)
        go_on.set()
        interim.join(2)
        assert closed == [True]
        assert self._published(llm) == [("Noon.", 7, False), ("", 7, True)]
        assert [turn.utterance for turn in llm.history.turns] == ["What time is it?"]
        assert llm.history.current.replies == [
            {"role": "assistant", "content": "Noon."}
        ]

    def test_an_interim_text_that_comes_after_the_end_of_its_turn_is_let_go(
        self, llm, receive, mock_model_client
    ):
        self._streams(mock_model_client, ["Noon", "."])
        receive("What time is it?", turn_id=7)
        receive("What time", done=False, turn_id=7)
        assert self._asked(mock_model_client) == ["What time is it?"]

    def test_without_it_an_interim_text_is_not_answered(
        self, llm, receive, mock_model_client
    ):
        llm.config.interim_generation = False
        receive("What time is it?", done=False, turn_id=7)
        mock_model_client.inference.assert_not_called()

    def test_the_reset_phrase_acts_when_the_turn_is_over(
        self, llm, receive, mock_model_client
    ):
        llm.history.add_turn("old")
        llm.history.add_reply("fine")
        receive("chat reset", done=False, turn_id=7)
        assert len(llm.history.turns) == 1
        receive("chat reset", turn_id=7)
        assert llm.history.request() == []
        mock_model_client.inference.assert_not_called()

    def test_a_turn_answered_with_the_one_before_it_is_not_prepared(
        self, llm, receive, mock_model_client
    ):
        self._streams(mock_model_client, ["Hi", "."], ["It", "."], ["Paris", "."])
        receive("Hello.", turn_id=6)
        llm._voice_signal_callback(
            VoiceSignal.convert(VoiceSignal.AGENT_STARTED, turn_id=6)
        )
        receive("What is the capital", turn_id=7)
        # the user goes on before any of the reply is spoken
        receive("of France?", done=False, turn_id=8)
        assert self._asked(mock_model_client) == ["Hello.", "What is the capital"]
        receive("of France?", turn_id=8)
        assert self._asked(mock_model_client)[-1] == "What is the capital of France?"

    def test_an_interim_text_of_a_turn_that_ended_elsewhere_is_forgotten(
        self, llm, receive, mock_model_client
    ):
        self._streams(mock_model_client, ["Hi", "."], ["Hello", "."], ["Anna", "."])
        receive("Hello.", turn_id=6)
        llm._voice_signal_callback(
            VoiceSignal.convert(VoiceSignal.AGENT_STARTED, turn_id=6)
        )
        # the turn goes on and a router sends its whole text to another component
        receive("My name is Ben.", done=False, turn_id=7)
        receive("What is my name?", done=False, turn_id=8)
        receive("What is my name?", turn_id=8)
        assert self._asked(mock_model_client) == [
            "Hello.",
            "My name is Ben.",
            "What is my name?",
        ]
        assert [turn.utterance for turn in llm.history.turns] == [
            "Hello.",
            "What is my name?",
        ]
        assert self._published(llm)[-2:] == [("Anna.", 8, False), ("", 8, True)]

    def test_without_streaming_no_reply_is_prepared(
        self, llm, receive, mock_model_client
    ):
        llm.config.stream = False
        type(mock_model_client).context_length = PropertyMock(return_value=None)
        with patch.object(ModelComponent, "custom_on_configure"):
            llm.custom_on_configure()
        assert llm.config.interim_generation is False
        receive("What time is it?", done=False, turn_id=7)
        mock_model_client.inference.assert_not_called()

    def test_a_reply_streamed_by_a_websocket_server_is_not_held(self, llm):
        llm.model_client = MagicMock(spec=RoboMLWSClient)
        type(llm.model_client).context_length = PropertyMock(return_value=None)
        with patch.object(ModelComponent, "custom_on_configure"):
            llm.custom_on_configure()
        assert llm.config.interim_generation is False


class TestLLMWarmup:
    def test_with_model_client(self, llm, mock_model_client):
        llm._warmup()
        assert mock_model_client.inference.call_count == 2

    def test_with_local_model(self, rclpy_init):
        comp = LLM(
            inputs=[Topic(name="in", msg_type="String")],
            outputs=[Topic(name="out", msg_type="String")],
            config=LLMConfig(enable_local_model=True),
            component_name="test_warmup_local",
        )
        mock_component_internals(comp)
        comp.model_client = None
        comp.local_model = MagicMock(return_value={"output": "ok"})
        comp._warmup()
        assert comp.local_model.call_count == 2


class TestDetections3DContext:
    """A Detections3D input enriches the prompt with metric positions."""

    def test_detections3d_string_reaches_the_prompt_template(self, llm):
        from agents.utils import get_prompt_template

        trigger = Topic(name="in", msg_type="String")
        mock_cb = MagicMock()
        mock_cb.get_output.return_value = "where is the orange?"
        llm.trig_callbacks = {"in": mock_cb}

        mock_d3 = MagicMock()
        mock_d3.get_output.return_value = "In odom: orange at (2.00, 3.00, 0.05)"
        mock_d3.input_topic = Topic(name="d3", msg_type="Detections3D")
        llm.callbacks = {"d3": mock_d3}
        llm.component_prompt = get_prompt_template("Visible objects: {{ d3 }}")

        result = llm._create_input(topic=trigger)

        assert "orange at (2.00, 3.00, 0.05)" in result["query"][-1]["content"]


class TestComponentActionToolResults:
    """The LLM component calls a component action over its ExecuteMethod
    service and turns the response into the tool result the model sees"""

    def _call(self, llm, response):
        client = MagicMock()
        client.send_request.return_value = response
        llm._component_clients = {"memory": client}
        return llm._execute_component_method("memory", "start_episode", name="tidy")

    def _response(self, success, message=""):
        response = MagicMock()
        response.success = success
        response.response_json = '"' + message + '"' if success and message else ""
        response.error_msg = "" if success else message
        return response

    def test_the_actions_message_is_the_tool_result(self, llm):
        result = self._call(llm, self._response(True, "Episode 'tidy' started"))

        assert result == "Episode 'tidy' started"

    def test_an_empty_message_is_a_confirmation(self, llm):
        assert "executed successfully" in self._call(llm, self._response(True))

    def test_a_failure_is_an_error_line(self, llm):
        result = self._call(llm, self._response(False, "no such layer"))

        assert result.startswith("Error:") and "no such layer" in result

    def test_no_response_is_an_error_line(self, llm):
        """The client returns None when the service is unavailable or the call
        times out. That used to raise inside the result decoding"""
        result = self._call(llm, None)

        assert result.startswith("Error:") and "no response" in result


class TestStreamingStringMessage:
    def test_a_chunk_carries_its_turn(self):
        msg = StreamingString.convert("Hello,", stream=True, done=False, turn_id=7)
        assert msg.turn_id == 7
        assert (msg.data, msg.stream, msg.done) == ("Hello,", True, False)

    def test_what_a_user_said_carries_who_spoke_and_when_the_speech_ended(self):
        from builtin_interfaces.msg import Time

        ended = Time(sec=12, nanosec=5)
        msg = StreamingString.convert(
            "come here", turn_id=3, speaker="ada", stamp=ended
        )
        assert (msg.data, msg.turn_id, msg.done) == ("come here", 3, True)
        assert msg.speaker == "ada"
        assert msg.header.stamp == ended

    def test_text_outside_a_conversation_leaves_the_rest_empty(self):
        msg = StreamingString.convert("Hello")
        assert msg.turn_id == 0
        assert msg.speaker == ""

    def test_event_conditions_read_who_spoke(self):
        topic = Topic(name="heard", msg_type="StreamingString")
        condition = topic.msg.speaker == "ada"
        assert condition.evaluate({
            "heard": StreamingString.convert("come here", speaker="ada")
        })
        assert not condition.evaluate({"heard": StreamingString.convert("come here")})
