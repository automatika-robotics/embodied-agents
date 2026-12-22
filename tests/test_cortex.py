"""Tests for Cortex component — requires rclpy."""

import json
import os
import threading
import time
import pytest
from typing import Tuple
from unittest.mock import MagicMock

from ros_sugar.robot import (
    ActionRegistry,
    EventRegistry,
    PluginMetadata,
    SensorPlugin,
    plugin_action,
)
from std_srvs.srv import SetBool

from agents.config import CortexConfig
from agents.utils import ChatHistory
from agents.ros import (
    Event,
    COMPONENT_ACTION_SERVER,
    COMPONENT_METHOD,
    PLUGIN_ACTION,
    COMPONENT_SERVICE,
    MONITOR_METHOD,
    MONITOR_OWNER,
    ActionPhase,
    ActionReturnType,
    BaseComponent,
    Topic,
    Action,
    ComponentRunType,
    RegisteredAction,
    Routine,
    RoutineStatus,
    SystemActionRegistry,
    VisionLanguageAction,
    component_action,
)
from agents.components.cortex import Cortex
from agents.utils.scratch import Scratchpad
from tests.conftest import mock_component_internals


def _registry(*entries):
    """A registry holding the given (entry, interface) pairs"""
    registry = SystemActionRegistry()
    for entry, interface in entries:
        registry.add(entry, interface=interface)
    return registry


def _method(owner, name, described=True, phase=None, fallback=False):
    """A component method entry, described the way the decorator stores it"""
    schema = None
    if described:
        schema = {
            "type": "function",
            "function": {
                "name": name,
                "description": f"{name} on {owner}",
                "parameters": {
                    "type": "object",
                    "properties": {"topic": {"type": "string"}},
                    "required": ["topic"],
                },
            },
        }
        if phase:
            schema["phase"] = phase
    entry = RegisteredAction(
        ref=f"{owner}/{name}",
        owner=owner,
        name=name,
        kind=COMPONENT_METHOD,
        schema=schema,
        fallback=fallback,
    )
    return entry, None


def _server(owner, server_name, kind=COMPONENT_ACTION_SERVER, interface=None):
    """An action server or service entry, named as the registry shortens it"""
    short = server_name.strip("/")
    if short.startswith(f"{owner}/"):
        short = short[len(owner) + 1 :]
    entry = RegisteredAction(
        ref=f"{owner}/{short.replace('/', '_')}",
        owner=owner,
        name=short.replace("/", "_"),
        kind=kind,
        server_name=server_name,
    )
    return entry, interface or VisionLanguageAction


def _make_mock_action(name="test_action", description="A test action"):
    """Create a mock Action with the given name and description."""
    action = MagicMock(spec=Action)
    action.action_name = name
    action.description = description
    return action


def _make_cortex(actions, mock_model_client, component_name, **cortex_kwargs):
    """Construct a Cortex and run the action-registration step that the
    Launcher normally triggers through ``_init_internal_monitor``.
    Tests that assert on ``_execution_tools`` /
    ``_execution_tool_descriptions`` need this because registration was
    deliberately moved out of ``__init__`` so that Monitor init cannot
    overwrite the registry (see commit 8d7eb95)."""
    comp = Cortex(
        outputs=[Topic(name="out", msg_type="String")],
        actions=actions,
        model_client=mock_model_client,
        config=cortex_kwargs.pop("config", CortexConfig()),
        component_name=component_name,
        **cortex_kwargs,
    )
    comp._setup_internal_action_events(comp._behavioral_actions)
    return comp


class TestCortexConstruction:
    def test_with_model_client(self, rclpy_init, mock_model_client):
        comp = Cortex(
            outputs=[Topic(name="out", msg_type="String")],
            actions=[_make_mock_action()],
            model_client=mock_model_client,
            config=CortexConfig(),
            component_name="test_cortex",
        )
        assert comp.model_client is mock_model_client

    def test_with_local_model(self, rclpy_init):
        comp = Cortex(
            outputs=[Topic(name="out", msg_type="String")],
            actions=[_make_mock_action()],
            config=CortexConfig(enable_local_model=True),
            component_name="test_cortex_local",
        )
        assert comp.config.enable_local_model is True

    def test_no_client_no_local_raises(self, rclpy_init):
        with pytest.raises(RuntimeError):
            Cortex(
                outputs=[Topic(name="out", msg_type="String")],
                actions=[_make_mock_action()],
                config=CortexConfig(),
                component_name="test_cortex_fail",
            )

    def test_empty_actions_allowed(self, rclpy_init, mock_model_client):
        """Empty actions list is valid — Cortex can still use system tools."""
        comp = Cortex(
            outputs=[Topic(name="out", msg_type="String")],
            actions=[],
            model_client=mock_model_client,
            config=CortexConfig(),
            component_name="test_cortex_no_actions",
        )
        assert len(comp._execution_tool_descriptions) == 0

    def test_action_without_description_raises(self, rclpy_init, mock_model_client):
        action = _make_mock_action(name="bad_action", description="")
        with pytest.raises(ValueError):
            Cortex(
                outputs=[Topic(name="out", msg_type="String")],
                actions=[action],
                model_client=mock_model_client,
                config=CortexConfig(),
                component_name="test_cortex_no_desc",
            )

    def test_config_enforced(self, rclpy_init, mock_model_client):
        comp = Cortex(
            outputs=[Topic(name="out", msg_type="String")],
            actions=[_make_mock_action()],
            model_client=mock_model_client,
            config=CortexConfig(),
            component_name="test_cortex_config",
        )
        assert comp.config.chat_history is True
        assert comp.config.stream is False

    def test_action_server_run_type(self, rclpy_init, mock_model_client):
        comp = Cortex(
            outputs=[Topic(name="out", msg_type="String")],
            actions=[_make_mock_action()],
            model_client=mock_model_client,
            config=CortexConfig(),
            component_name="test_cortex_runtype",
        )
        assert comp.run_type == ComponentRunType.ACTION_SERVER

    def test_the_topic_of_its_model_calls_has_no_process_id(
        self, rclpy_init, mock_model_client
    ):
        comp = Cortex(
            outputs=[Topic(name="out", msg_type="String")],
            actions=[_make_mock_action()],
            model_client=mock_model_client,
            config=CortexConfig(),
            component_name="test_cortex_calls",
        )
        assert comp.model_calls_topic.name == "cortex/model_calls"
        assert [topic.name for topic in comp.recording_topics] == ["cortex/model_calls"]

    def test_with_db_client(self, rclpy_init, mock_model_client, mock_db_client):
        comp = Cortex(
            outputs=[Topic(name="out", msg_type="String")],
            actions=[_make_mock_action()],
            model_client=mock_model_client,
            db_client=mock_db_client,
            config=CortexConfig(enable_rag=True, collection_name="test_col"),
            component_name="test_cortex_rag",
        )
        assert comp.db_client is mock_db_client


class TestCortexActions:
    def test_action_registers_tool_description(self, rclpy_init, mock_model_client):
        action = _make_mock_action(name="navigate", description="Go somewhere")
        comp = _make_cortex(
            actions=[action],
            mock_model_client=mock_model_client,
            component_name="test_cortex_tools",
        )

        assert len(comp._execution_tool_descriptions) == 1
        tool_desc = comp._execution_tool_descriptions[0]
        assert tool_desc["function"]["name"] == "navigate"
        assert tool_desc["function"]["description"] == "Go somewhere"

    def test_action_registers_in_execution_tools(self, rclpy_init, mock_model_client):
        action = _make_mock_action(name="grasp", description="Grasp object")
        comp = _make_cortex(
            actions=[action],
            mock_model_client=mock_model_client,
            component_name="test_cortex_events",
        )

        assert "grasp" in comp._execution_tools

    def test_multiple_actions(self, rclpy_init, mock_model_client):
        actions = [
            _make_mock_action(name="navigate", description="Go to location"),
            _make_mock_action(name="grasp", description="Grasp object"),
            _make_mock_action(name="release", description="Release object"),
        ]
        comp = _make_cortex(
            actions=actions,
            mock_model_client=mock_model_client,
            component_name="test_cortex_multi",
        )

        assert len(comp._execution_tool_descriptions) == 3
        assert len(comp._execution_tools) == 3

    def test_dispatch_action_unknown(self, rclpy_init, mock_model_client):
        action = _make_mock_action(name="real_action", description="Exists")
        comp = Cortex(
            outputs=[Topic(name="out", msg_type="String")],
            actions=[action],
            model_client=mock_model_client,
            config=CortexConfig(),
            component_name="test_cortex_dispatch",
        )
        mock_component_internals(comp)
        # Simulate what Monitor.__init__ would populate
        comp.emit_internal_event_methods = {"real_action": MagicMock()}

        result = comp._dispatch_action("nonexistent")
        assert "does not exist" in result


class TestCortexPlanning:
    def test_plan_task_returns_tool_calls(self, rclpy_init, mock_model_client):
        mock_model_client.inference.return_value = {
            "output": "I'll navigate then grasp.",
            "tool_calls": [
                {"function": {"name": "navigate", "arguments": {}}},
                {"function": {"name": "grasp", "arguments": {}}},
            ],
        }
        comp = Cortex(
            outputs=[Topic(name="out", msg_type="String")],
            actions=[
                _make_mock_action(name="navigate", description="Go"),
                _make_mock_action(name="grasp", description="Grab"),
            ],
            model_client=mock_model_client,
            config=CortexConfig(),
            component_name="test_cortex_plan",
        )
        mock_component_internals(comp)

        plan, _ = comp._plan_task("fetch a cup")
        assert plan is not None
        assert len(plan) == 2
        assert plan[0]["function"]["name"] == "navigate"
        assert plan[1]["function"]["name"] == "grasp"

    def test_a_tool_in_both_phases_is_offered_once(self, rclpy_init, mock_model_client):
        """The planning call joins both tool sets; a tool registered for both
        phases must still appear once in the list the model receives"""
        mock_model_client.inference.return_value = {"output": "", "tool_calls": []}
        comp = _make_cortex([], mock_model_client, "test_cortex_plan_no_duplicates")
        mock_component_internals(comp)
        comp._action_registry = _registry(
            _method("memory", "body_status", phase="both"),
            _method("memory", "recall", phase="planning"),
            _method("memory", "start_episode"),
        )
        comp.get_routines = MagicMock(return_value=[])
        comp._register_system_tools()

        comp._plan_task("how is the battery?")

        sent = mock_model_client.inference.call_args.args[0]["tools"]
        names = [tool["function"]["name"] for tool in sent]
        assert len(names) == len(set(names))
        assert {"memory-body_status", "memory-recall", "memory-start_episode"} <= set(
            names
        )
        # Still in both sets, so it is routed as either
        assert "memory-body_status" in comp._planning_tools
        assert "memory-body_status" in comp._execution_tools

    def _planner(self, mock_model_client, name, session_history):
        mock_model_client.inference.return_value = {
            "output": "",
            "tool_calls": [
                {"function": {"name": "set_led", "arguments": {"color": "green"}}}
            ],
        }
        comp = Cortex(
            outputs=[Topic(name="out", msg_type="String")],
            actions=[_make_mock_action(name="set_led", description="Light")],
            model_client=mock_model_client,
            config=CortexConfig(session_history=session_history),
            component_name=name,
        )
        mock_component_internals(comp)
        return comp

    def test_a_finished_task_is_kept_as_its_record(self, rclpy_init, mock_model_client):
        comp = self._planner(mock_model_client, "test_cortex_session_record", 3)
        comp._plan_task("light up")
        results = [
            {
                "step": 0,
                "action": "set_led",
                "result": "LED set to green",
                "function": {"name": "set_led", "arguments": {"color": "green"}},
            },
            {"step": 1, "action": "say", "result": "SKIPPED"},
        ]

        comp._remember_task(results, "completed")

        assert comp._session.request()[1:] == [
            {"role": "user", "content": "light up"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "done_0",
                        "type": "function",
                        "function": {
                            "name": "set_led",
                            "arguments": {"color": "green"},
                        },
                    },
                    {
                        "id": "done_1",
                        "type": "function",
                        "function": {"name": "say", "arguments": {}},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "done_0", "content": "LED set to green"},
            {"role": "tool", "tool_call_id": "done_1", "content": "SKIPPED"},
            {"role": "assistant", "content": "completed"},
        ]

    def test_the_next_task_is_planned_after_the_records(
        self, rclpy_init, mock_model_client
    ):
        comp = self._planner(mock_model_client, "test_cortex_session_next", 3)
        comp._plan_task("light up")
        comp._remember_task([], "answered: it is on")

        comp._plan_task("now the opposite")

        sent = mock_model_client.inference.call_args.args[0]["query"]
        assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"]
        assert sent[1]["content"] == "light up"
        assert sent[2]["content"] == "answered: it is on"
        assert sent[3]["content"] == "now the opposite"

    def test_without_session_history_every_task_starts_fresh(
        self, rclpy_init, mock_model_client
    ):
        comp = self._planner(mock_model_client, "test_cortex_session_off", 0)
        comp._plan_task("light up")
        comp._remember_task([], "completed")

        comp._plan_task("again")

        sent = mock_model_client.inference.call_args.args[0]["query"]
        assert [m["role"] for m in sent] == ["system", "user"]
        assert sent[1]["content"] == "again"

    def test_the_records_are_trimmed_to_the_session_history(
        self, rclpy_init, mock_model_client
    ):
        comp = self._planner(mock_model_client, "test_cortex_session_trim", 1)
        for task in ["one", "two", "three"]:
            comp._plan_task(task)
            comp._remember_task([], "completed")

        comp._plan_task("four")

        sent = mock_model_client.inference.call_args.args[0]["query"]
        assert [m["content"] for m in sent if m["role"] == "user"] == ["three", "four"]

    def test_the_reset_phrase_as_a_task_clears_the_session(
        self, rclpy_init, mock_model_client
    ):
        comp = self._planner(mock_model_client, "test_cortex_session_reset", 3)
        comp._plan_task("light up")
        comp._remember_task([], "completed")
        handle = MagicMock(is_active=True)
        handle.request.task = "Chat reset."

        result = comp.main_action_callback(handle)

        assert result.success is True
        handle.succeed.assert_called_once()
        mock_model_client.inference.assert_called_once()  # the first task only
        assert [m["role"] for m in comp._session.request()] == ["system"]

    def _task_with_a_step(self, comp, mock_model_client, closing, results=None):
        """Run a task of one step, after which the planner writes `closing`"""
        mock_model_client.inference.side_effect = [
            mock_model_client.inference.return_value,
            closing,
        ]
        results = results or [
            {"step": 0, "action": "set_led", "result": "LED set to green"}
        ]
        comp._execute_plan = MagicMock(return_value=(results, False))
        comp._publish = MagicMock()
        handle = MagicMock(is_active=True)
        handle.request.task = "light up"
        return comp.main_action_callback(handle)

    def test_the_closing_text_of_a_task_is_published_and_remembered(
        self, rclpy_init, mock_model_client
    ):
        comp = self._planner(mock_model_client, "test_cortex_closing_text", 3)

        result = self._task_with_a_step(
            comp, mock_model_client, {"output": "The light is green now."}
        )

        assert result.success is True
        comp._publish.assert_called_once_with(
            result={"output": "The light is green now."}
        )
        assert comp._session.request()[-1] == {
            "role": "assistant",
            "content": "The light is green now.",
        }

    def test_without_a_closing_text_the_record_ends_with_the_results(
        self, rclpy_init, mock_model_client
    ):
        comp = self._planner(mock_model_client, "test_cortex_no_closing_text", 3)

        result = self._task_with_a_step(comp, mock_model_client, {"output": ""})

        assert result.success is True
        comp._publish.assert_not_called()
        # not with the feedback line, which the planner would repeat later
        assert comp._session.request()[-1] == {
            "role": "tool",
            "tool_call_id": "done_0",
            "content": "LED set to green",
        }

    def test_the_closing_text_after_a_say_can_be_skipped(
        self, rclpy_init, mock_model_client
    ):
        comp = self._planner(mock_model_client, "test_cortex_skip_after_say", 3)
        said = [{"step": 0, "action": "voice-say", "result": "Text sent to speech"}]
        closing = {"output": "I said good morning."}

        self._task_with_a_step(comp, mock_model_client, closing, said)
        comp._publish.assert_called_once_with(result={"output": closing["output"]})

        comp.config.skip_output_after_speaking_action = True
        self._task_with_a_step(comp, mock_model_client, closing, said)
        comp._publish.assert_not_called()
        # it is remembered all the same
        assert comp._session.request()[-1]["content"] == closing["output"]

    def test_a_say_that_did_not_run_does_not_hold_the_closing_text_back(
        self, rclpy_init, mock_model_client
    ):
        comp = self._planner(mock_model_client, "test_cortex_closing_no_say", 3)
        comp.config.skip_output_after_speaking_action = True
        results = [
            {"step": 0, "action": "set_led", "result": "Error: no LED", "failed": True},
            {
                "step": 1,
                "action": "voice-say",
                "result": "NOT RUN: an earlier step failed",
            },
        ]

        self._task_with_a_step(
            comp, mock_model_client, {"output": "The light did not respond."}, results
        )

        comp._publish.assert_called_once_with(
            result={"output": "The light did not respond."}
        )

    def test_the_closing_text_of_an_earlier_task_is_not_used_again(
        self, rclpy_init, mock_model_client
    ):
        comp = self._planner(mock_model_client, "test_cortex_stale_closing", 3)
        self._task_with_a_step(
            comp, mock_model_client, {"output": "The light is green now."}
        )
        comp._publish.reset_mock()

        # the planner cannot be reached when the next task's step has run
        self._task_with_a_step(comp, mock_model_client, None)

        comp._publish.assert_not_called()
        assert comp._session.request()[-1]["role"] == "tool"

    def test_plan_task_no_tool_calls_returns_none(self, rclpy_init, mock_model_client):
        mock_model_client.inference.return_value = {
            "output": "I don't need to do anything.",
        }
        comp = Cortex(
            actions=[_make_mock_action()],
            model_client=mock_model_client,
            config=CortexConfig(),
            component_name="test_cortex_plan_none",
        )
        mock_component_internals(comp)

        plan, _ = comp._plan_task("just say hello")
        assert plan is None
        assert comp._planning_output == "I don't need to do anything."

    def test_plan_truncated_to_max_execution_steps(self, rclpy_init, mock_model_client):
        mock_model_client.inference.return_value = {
            "output": "",
            "tool_calls": [
                {"function": {"name": f"step_{i}", "arguments": {}}} for i in range(20)
            ],
        }
        comp = Cortex(
            actions=[_make_mock_action()],
            model_client=mock_model_client,
            config=CortexConfig(max_execution_steps=5),
            component_name="test_cortex_truncate",
        )
        mock_component_internals(comp)

        plan, _ = comp._plan_task("big task")
        assert len(plan) == 5

    def test_plan_with_inspect_then_execute(self, rclpy_init, mock_model_client):
        """Planning loop: first call inspects, second call returns action tools."""
        mock_model_client.inference.side_effect = [
            # Step 1: LLM calls inspect_component (planning tool)
            {
                "output": "Let me check the vision component.",
                "tool_calls": [
                    {
                        "function": {
                            "name": "inspect_component",
                            "arguments": {"component": "vision"},
                        }
                    },
                ],
            },
            # Step 2: LLM returns action tool calls (execution tools)
            {
                "output": "Now I know what to do.",
                "tool_calls": [
                    {"function": {"name": "navigate", "arguments": {}}},
                ],
            },
        ]
        comp = Cortex(
            actions=[
                _make_mock_action(name="navigate", description="Go"),
            ],
            model_client=mock_model_client,
            config=CortexConfig(),
            component_name="test_cortex_plan_loop",
        )
        mock_component_internals(comp)
        comp._planning_tools.add("inspect_component")
        comp._managed_components = {}

        plan, _ = comp._plan_task("find an object")
        assert plan is not None
        assert len(plan) == 1
        assert plan[0]["function"]["name"] == "navigate"
        assert mock_model_client.inference.call_count == 2

    def test_plan_exhausts_max_planning_steps(self, rclpy_init, mock_model_client):
        """Planning loop exits when max_planning_steps is reached."""
        mock_model_client.inference.return_value = {
            "output": "Still researching...",
            "tool_calls": [
                {
                    "function": {
                        "name": "inspect_component",
                        "arguments": {"component": "x"},
                    }
                },
            ],
        }
        comp = Cortex(
            actions=[_make_mock_action()],
            model_client=mock_model_client,
            config=CortexConfig(max_planning_steps=3),
            component_name="test_cortex_plan_exhaust",
        )
        mock_component_internals(comp)
        comp._planning_tools.add("inspect_component")
        comp._managed_components = {}

        plan, _ = comp._plan_task("complex task")
        assert plan is None
        assert mock_model_client.inference.call_count == 3


def _decides(tool, **arguments):
    """A confirmation reply: the one tool call it makes"""
    return {
        "output": "",
        "tool_calls": [{"function": {"name": tool, "arguments": arguments}}],
    }


class TestCortexConfirmation:
    """The confirmation of a step is one tool call: a decision, or the call to
    run in place of the step. Its text is not read"""

    def _cortex(self, mock_model_client, name):
        comp = _make_cortex([_make_mock_action()], mock_model_client, name)
        mock_component_internals(comp)
        return comp

    @pytest.mark.parametrize(
        "tool, decision",
        [
            ("execute_step", "EXECUTE"),
            ("skip_step", "SKIP"),
            ("abort_plan", "ABORT"),
            ("continue_executing", "CONTINUE"),
            ("finish_plan", "DONE"),
        ],
    )
    def test_a_decision_is_a_tool_call(
        self, rclpy_init, mock_model_client, tool, decision
    ):
        mock_model_client.inference.return_value = _decides(tool)
        comp = self._cortex(mock_model_client, f"test_cortex_confirm_{tool}")

        assert comp._confirm_step([_step("navigate")], [], 0) == (decision, None)

    @pytest.mark.parametrize(
        "text", ["EXECUTE", "ABORT: unsafe", "Sure, go ahead!", ""]
    )
    def test_text_is_not_a_decision(self, rclpy_init, mock_model_client, text):
        mock_model_client.inference.return_value = {"output": text}
        comp = self._cortex(mock_model_client, "test_cortex_confirm_text")

        assert comp._confirm_step([_step("navigate")], [], 0) == ("UNUSABLE", None)

    def test_a_failed_inference_is_no_decision(self, rclpy_init, mock_model_client):
        mock_model_client.inference.return_value = None
        comp = self._cortex(mock_model_client, "test_cortex_confirm_failed")

        assert comp._confirm_step([_step("navigate")], [], 0) == ("UNUSABLE", None)

    def test_an_execution_tool_is_the_call_to_run(self, rclpy_init, mock_model_client):
        """How the arguments of a step are filled from the results before it"""
        mock_model_client.inference.return_value = _decides(
            "tts-say", text="A red cup on the table"
        )
        comp = self._cortex(mock_model_client, "test_cortex_confirm_resolved")

        plan = [_step("vlm-describe"), _step("tts-say", text="<output from step 1>")]
        decision, resolved = comp._confirm_step(plan, [{"result": "A red cup"}], 1)

        assert decision == "EXECUTE"
        assert resolved["function"]["arguments"]["text"] == "A red cup on the table"

    def _offered(self, mock_model_client):
        sent = mock_model_client.inference.call_args.args[0]
        return [t["function"]["name"] for t in sent["tools"]], sent["query"][-1][
            "content"
        ]

    def test_the_decisions_are_offered_with_the_execution_tools(
        self, rclpy_init, mock_model_client
    ):
        mock_model_client.inference.return_value = _decides("execute_step")
        comp = self._cortex(mock_model_client, "test_cortex_confirm_tools")

        comp._confirm_step([_step("test_action")], [], 0)

        tools, _ = self._offered(mock_model_client)
        assert tools == [
            "execute_step",
            "skip_step",
            "abort_plan",
            "continue_executing",
            "test_action",
        ]

    def test_a_step_with_a_placeholder_cannot_run_as_planned(
        self, rclpy_init, mock_model_client
    ):
        mock_model_client.inference.return_value = _decides("tts-say", text="A red cup")
        comp = self._cortex(mock_model_client, "test_cortex_confirm_placeholder")

        plan = [_step("vlm-describe"), _step("tts-say", text="<output from step 1>")]
        comp._confirm_step(plan, [{"result": "A red cup"}], 1)

        tools, message = self._offered(mock_model_client)
        assert "execute_step" not in tools and "skip_step" in tools
        assert "call tts-say with the placeholder replaced" in message

    def test_after_the_last_step_there_is_nothing_to_run_or_skip(
        self, rclpy_init, mock_model_client
    ):
        mock_model_client.inference.return_value = _decides("continue_executing")
        comp = self._cortex(mock_model_client, "test_cortex_confirm_post")

        decision, _ = comp._confirm_step([_step("navigate")], [{"result": "ok"}], 1)

        tools, message = self._offered(mock_model_client)
        assert decision == "CONTINUE"
        assert tools[:3] == ["abort_plan", "continue_executing", "finish_plan"]
        assert "execute_step" not in tools and "skip_step" not in tools
        assert "All the steps of the plan have been run" in message
        assert "finish_plan when the task is done" in message


class TestWaitingAfterTheLastStep:
    """After the last step of a plan, the actions it started without waiting
    for them are waited for, and the LLM is asked at every check"""

    def _cortex(self, mock_model_client, name, replies):
        """A Cortex with one action still running, and the confirmation's
        replies, each a decision and whether the action has ended by then"""
        comp = _make_cortex([], mock_model_client, name)
        mock_component_internals(comp)
        comp.config.monitoring_interval = 0.01
        comp._active_action_clients = {"send_goal_to_nav": MagicMock()}
        replies = iter(replies)

        def confirm(*_):
            decision, ended = next(replies)
            if ended:
                comp._active_action_clients.clear()
            return decision, None

        comp._confirm_step = MagicMock(side_effect=confirm)
        return comp

    @staticmethod
    def _wait(comp, handle=None, step_index=1):
        plan = [_step("send_goal_to_nav", wait_to_finish=False)]
        return comp._wait_for_active_clients(
            handle or _Handle(), MagicMock(), plan, [], step_index, "Post"
        )

    def test_a_reply_that_is_no_decision_keeps_waiting(
        self, rclpy_init, mock_model_client
    ):
        replies = [("UNUSABLE", False), ("UNUSABLE", False), ("UNUSABLE", True)]
        comp = self._cortex(mock_model_client, "test_cortex_post_unusable", replies)

        decision, _ = self._wait(comp)

        assert decision != "ABORT"
        assert comp._confirm_step.call_count == 3

    def test_the_wait_ends_when_nothing_runs_any_more(
        self, rclpy_init, mock_model_client
    ):
        """Also when the LLM goes on asking for it"""
        replies = [("CONTINUE", False), ("CONTINUE", True), ("CONTINUE", True)]
        comp = self._cortex(mock_model_client, "test_cortex_post_ended", replies)

        self._wait(comp)

        assert comp._confirm_step.call_count == 2

    @pytest.mark.parametrize("decision", ["DONE", "ABORT"])
    def test_finishing_or_aborting_the_plan_ends_the_wait(
        self, rclpy_init, mock_model_client, decision
    ):
        comp = self._cortex(
            mock_model_client,
            f"test_cortex_post_{decision.lower()}",
            [(decision, False)],
        )

        assert self._wait(comp) == (decision, None)
        assert comp._confirm_step.call_count == 1

    def test_before_a_step_a_reply_that_is_no_decision_does_not_wait(
        self, rclpy_init, mock_model_client
    ):
        comp = self._cortex(
            mock_model_client, "test_cortex_step_unusable", [("UNUSABLE", False)]
        )

        assert self._wait(comp, step_index=0) == ("UNUSABLE", None)
        assert comp._confirm_step.call_count == 1

    def test_a_cancelled_task_does_not_wait_for_the_next_check(
        self, rclpy_init, mock_model_client
    ):
        comp = self._cortex(
            mock_model_client, "test_cortex_post_cancel", [("CONTINUE", False)] * 5
        )
        comp.config.monitoring_interval = 30
        started = time.monotonic()

        decision, _ = self._wait(comp, _Handle(cancel_after=2))

        assert decision == "ABORT"
        assert time.monotonic() - started < 5


class TestGatedSteps:
    """Steps that are not compiled into a routine run one at a time, each after
    its confirmation"""

    def _cortex(self, mock_model_client, name, decisions, results=("done",)):
        comp = _make_cortex([], mock_model_client, name)
        mock_component_internals(comp)
        comp.config.compile_routines = False
        comp._confirm_step = MagicMock(side_effect=decisions)
        comp._execute_action_step = MagicMock(side_effect=results)
        return comp

    def test_a_failed_step_ends_the_batch(self, rclpy_init, mock_model_client):
        comp = self._cortex(
            mock_model_client,
            "test_cortex_gated_failure",
            decisions=[("EXECUTE", None)] * 3,
            results=["arrived", "Error: gripper fault"],
        )
        plan = [_step("nav-go"), _step("arm-pick"), _step("tts-say", text="done")]

        results, aborted = comp._execute_plan(plan, _Handle(), MagicMock())

        assert not aborted
        assert [r["result"] for r in results] == [
            "arrived",
            "Error: gripper fault",
            "NOT RUN: an earlier step failed",
        ]
        assert [bool(r["failed"]) for r in results] == [False, True, False]
        assert comp._execute_action_step.call_count == 2

    def test_a_task_cancelled_during_the_confirmation_does_not_run_the_step(
        self, rclpy_init, mock_model_client
    ):
        comp = self._cortex(
            mock_model_client, "test_cortex_gated_cancelled", [("EXECUTE", None)]
        )
        # not cancelled when the step is reached, cancelled once it is confirmed
        handle = _Handle(cancel_after=1)

        results, aborted = comp._execute_plan([_step("nav-go")], handle, MagicMock())

        assert aborted and results == []
        comp._execute_action_step.assert_not_called()
        handle.canceled.assert_called_once()

    def test_a_step_without_a_decision_is_not_run(self, rclpy_init, mock_model_client):
        comp = self._cortex(
            mock_model_client, "test_cortex_gated_unusable", [("UNUSABLE", None)]
        )

        results, aborted = comp._execute_plan(
            [_step("nav-go"), _step("arm-pick")], _Handle(), MagicMock()
        )

        assert not aborted and results[0]["failed"]
        assert "no decision" in results[0]["result"]
        assert results[1]["result"].startswith("NOT RUN")
        comp._execute_action_step.assert_not_called()

    def test_a_step_with_an_unresolved_argument_is_not_run(
        self, rclpy_init, mock_model_client
    ):
        comp = self._cortex(
            mock_model_client,
            "test_cortex_gated_placeholder",
            decisions=[("EXECUTE", None)] * 2,
            results=["A red cup"],
        )
        plan = [_step("vlm-describe"), _step("tts-say", text="<output from step 1>")]

        results, _ = comp._execute_plan(plan, _Handle(), MagicMock())

        assert results[1]["failed"] and "not resolved" in results[1]["result"]
        comp._execute_action_step.assert_called_once_with(plan[0])

    def test_the_call_the_confirmation_returned_is_run_and_recorded(
        self, rclpy_init, mock_model_client
    ):
        filled = _step("tts-say", text="A red cup")
        replaced = _step("nav-go", location="dock")
        comp = self._cortex(
            mock_model_client,
            "test_cortex_gated_resolved",
            decisions=[("EXECUTE", None), ("EXECUTE", filled), ("EXECUTE", replaced)],
            results=["A red cup", "said", "arrived"],
        )
        plan = [
            _step("vlm-describe"),
            _step("tts-say", text="<output from step 1>"),
            _step("arm-pick"),
        ]

        results, _ = comp._execute_plan(plan, _Handle(), MagicMock())

        assert comp._execute_action_step.call_args_list[1].args == (filled,)
        assert [r["action"] for r in results] == ["vlm-describe", "tts-say", "nav-go"]
        assert results[1]["function"] == filled["function"]

        # the planner sees the calls that ran, not the planned ones
        planning = ChatHistory("plan")
        planning.add_turn("task")
        comp._append_execution_results_to_planning(planning, plan, results)
        calls = [c["function"] for c in planning.request()[2]["tool_calls"]]
        assert calls[1] == filled["function"] and calls[2] == replaced["function"]

    def test_the_planner_is_told_what_is_still_running(
        self, rclpy_init, mock_model_client
    ):
        comp = self._cortex(mock_model_client, "test_cortex_gated_running", [])
        comp._monitor_active_clients = MagicMock(
            return_value="[Active Tools Status]\n- send_goal_to_nav: running\n"
        )
        plan = [_step("send_goal_to_nav", wait_to_finish=False), _step("arm-pick")]
        results = [
            {"step": 0, "action": "send_goal_to_nav", "result": "dispatched"},
            {
                "step": 1,
                "action": "arm-pick",
                "result": "Error: no grasp",
                "failed": True,
            },
        ]
        planning = ChatHistory("plan")
        planning.add_turn("task")

        comp._append_execution_results_to_planning(planning, plan, results)

        assert planning.request()[-1]["content"].startswith("Error: no grasp")
        assert "send_goal_to_nav: running" in planning.request()[-1]["content"]

    def test_the_final_message_says_what_was_skipped(
        self, rclpy_init, mock_model_client
    ):
        comp = self._cortex(mock_model_client, "test_cortex_gated_final", [])
        results = [
            {"step": 0, "action": "door-check", "result": "The door is already open"},
            {"step": 1, "action": "door-open", "result": "SKIPPED"},
            {"step": 2, "action": "nav-go", "result": "arrived"},
        ]
        handle, feedback = MagicMock(is_active=True), MagicMock()

        comp._finalize_goal(
            handle, feedback, MagicMock(), results, 3, False, voluntarily_stopped=True
        )
        assert feedback.feedback == "2 steps completed, 1 skipped."

        comp._finalize_goal(
            handle,
            feedback,
            MagicMock(),
            [results[0], results[2]],
            2,
            False,
            voluntarily_stopped=True,
        )
        assert feedback.feedback == "All 2 steps completed."


class TestNoLLMMethods:
    def test_no_llm_methods(self, rclpy_init, mock_model_client):
        """Cortex extends ModelComponent, not LLM."""
        comp = Cortex(
            outputs=[Topic(name="out", msg_type="String")],
            actions=[_make_mock_action()],
            model_client=mock_model_client,
            config=CortexConfig(),
            component_name="test_cortex_no_llm",
        )
        assert not hasattr(comp, "register_tool")
        assert not hasattr(comp, "set_component_prompt")


class _PtzCamera(SensorPlugin):
    """A sensor plugin with a parametric action and one that takes nothing."""

    def __init__(self):
        self.metadata = PluginMetadata(
            name="PTZ Camera", vendor="Acme", description="A pan-tilt camera."
        )
        self.aimed = []
        self.refuse = False
        self.actions = ActionRegistry({
            "look_at": self._make_look_at,
            "stop": self._make_stop,
        })

    @plugin_action(
        description={
            "name": "look_at",
            "description": "Aim the camera.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pan_deg": {"type": "number"},
                    "tilt_deg": {"type": "number"},
                },
                "required": ["pan_deg", "tilt_deg"],
            },
        }
    )
    def _make_look_at(self, pan_deg=0.0, tilt_deg=0.0, **action_kwargs):
        def look_at(pan_deg, tilt_deg) -> Tuple[bool, str]:
            if self.refuse:
                return False, "the camera refused the move"
            self.aimed.append((pan_deg, tilt_deg))
            return True, f"aimed at pan {pan_deg}, tilt {tilt_deg}"

        return Action(
            method=look_at,
            kwargs={"pan_deg": pan_deg, "tilt_deg": tilt_deg},
            **action_kwargs,
        )

    @plugin_action(description="Stop moving the camera.")
    def _make_stop(self, **action_kwargs):
        def stop() -> Tuple[bool, str]:
            return True, "stopped"

        return Action(method=stop, **action_kwargs)


def _tool_call(name, arguments=None):
    return {"function": {"name": name, "arguments": arguments or {}}}


class TestCortexRunsPluginActions:
    """A plugin's actions reach Cortex through the action registry like a
    component's: named by the plugin id, built by the plugin's own factory
    from the LLM's arguments, and run in Cortex's process"""

    def _cortex(self, mock_model_client, component_name, *plugins):
        comp = Cortex(
            outputs=[Topic(name="out", msg_type="String")],
            actions=[],
            model_client=mock_model_client,
            config=CortexConfig(),
            component_name=component_name,
        )
        mock_component_internals(comp)
        # Simulate what Monitor.__init__ would populate
        comp.emit_internal_event_methods = {}
        comp._action_registry = SystemActionRegistry.from_components(
            [], plugins=plugins
        )
        comp.get_routines = MagicMock(return_value=[])
        comp._register_system_tools()
        return comp

    def _tool(self, comp, name):
        return next(
            t["function"]
            for t in comp._execution_tool_descriptions
            if t["function"]["name"] == name
        )

    def test_tools_are_named_by_plugin_id(self, rclpy_init, mock_model_client):
        """Two sensors of the same kind share a metadata name; their ids tell
        their tools apart."""
        front, rear = _PtzCamera(id="front_cam"), _PtzCamera(id="rear_cam")
        comp = self._cortex(mock_model_client, "test_cortex_plugin_ids", front, rear)

        assert {"front_cam-look_at", "rear_cam-look_at"} <= comp._execution_tools

        comp._execute_action_step(
            _tool_call("rear_cam-look_at", {"pan_deg": 10, "tilt_deg": 0})
        )
        assert rear.aimed == [(10, 0)]
        assert front.aimed == []

    def test_the_tool_carries_the_plugins_own_schema(
        self, rclpy_init, mock_model_client
    ):
        """Described with a dict or with a string, every plugin action has a
        whole schema in the registry, and a name a lifecycle method shares is
        still the plugin's own"""
        comp = self._cortex(
            mock_model_client, "test_cortex_plugin_schema", _PtzCamera(id="front_cam")
        )

        look_at = self._tool(comp, "front_cam-look_at")
        assert look_at["parameters"]["required"] == ["pan_deg", "tilt_deg"]
        stop = self._tool(comp, "front_cam-stop")
        assert stop["description"] == "Stop moving the camera."
        assert stop["parameters"]["properties"] == {}

    def test_the_llms_arguments_reach_the_action(self, rclpy_init, mock_model_client):
        camera = _PtzCamera(id="front_cam")
        comp = self._cortex(mock_model_client, "test_cortex_plugin_args", camera)

        # OpenAI-compatible endpoints send arguments as a JSON string
        result = comp._execute_action_step(
            _tool_call("front_cam-look_at", '{"pan_deg": 90, "tilt_deg": 30}')
        )

        assert camera.aimed == [(90, 30)]
        assert result == "aimed at pan 90, tilt 30"

    def test_a_call_missing_a_required_argument_is_refused(
        self, rclpy_init, mock_model_client
    ):
        """The factory would default it silently; the tool said it is required"""
        camera = _PtzCamera(id="front_cam")
        comp = self._cortex(mock_model_client, "test_cortex_plugin_missing", camera)

        result = comp._execute_action_step(
            _tool_call("front_cam-look_at", {"pan_deg": 90})
        )

        assert result.startswith("Error:") and "missing required" in result
        assert camera.aimed == []

    def test_undeclared_arguments_are_ignored(self, rclpy_init, mock_model_client):
        """An argument the tool never declared would reach the factory as the
        Action's own keyword argument"""
        camera = _PtzCamera(id="front_cam")
        comp = self._cortex(mock_model_client, "test_cortex_plugin_extra", camera)

        result = comp._execute_action_step(
            _tool_call("front_cam-look_at", {"pan_deg": 1, "tilt_deg": 2, "speed": 9})
        )

        assert camera.aimed == [(1, 2)]
        assert result == "aimed at pan 1, tilt 2"
        comp.get_logger().warning.assert_called()

    def test_a_failed_action_is_an_error_result(self, rclpy_init, mock_model_client):
        camera = _PtzCamera(id="front_cam")
        camera.refuse = True
        comp = self._cortex(mock_model_client, "test_cortex_plugin_failed", camera)

        result = comp._execute_action_step(
            _tool_call("front_cam-look_at", {"pan_deg": 0, "tilt_deg": 0})
        )

        assert result.startswith("Error:") and "refused" in result


class TestCortexSensorDescriptions:
    """``set_sensor_descriptions`` tells the planner what each attached sensor
    is, under the id its tools are named by."""

    def test_sensors_augment_planning_prompt(self, rclpy_init, mock_model_client):
        comp = Cortex(
            outputs=[Topic(name="out", msg_type="String")],
            actions=[],
            model_client=mock_model_client,
            config=CortexConfig(),
            component_name="test_cortex_sensor_desc",
        )
        mock_component_internals(comp)

        comp.set_sensor_descriptions([_PtzCamera(id="front_cam")])

        prompt = comp._effective_planning_prompt
        assert "Attached Sensors" in prompt
        assert "front_cam: PTZ Camera, by Acme" in prompt
        assert "A pan-tilt camera." in prompt
        assert "front_cam-look_at" in prompt
        assert comp._PLANNING_PROMPT in prompt
        assert comp._session.request()[0]["content"] == prompt

    def test_composes_with_robot_identity(self, rclpy_init, mock_model_client):
        comp = Cortex(
            outputs=[Topic(name="out", msg_type="String")],
            actions=[],
            model_client=mock_model_client,
            config=CortexConfig(),
            component_name="test_cortex_sensor_desc_robot",
        )
        mock_component_internals(comp)

        comp.set_sensor_descriptions([_PtzCamera(id="front_cam")])
        comp.set_robot_description(_make_mock_plugin_with_describe(name="Lite3"))

        prompt = comp._effective_planning_prompt
        assert "Robot Identity" in prompt
        assert "Attached Sensors" in prompt

    def test_no_sensors_is_noop(self, rclpy_init, mock_model_client):
        comp = Cortex(
            outputs=[Topic(name="out", msg_type="String")],
            actions=[],
            model_client=mock_model_client,
            config=CortexConfig(),
            component_name="test_cortex_sensor_desc_none",
        )
        mock_component_internals(comp)

        comp.set_sensor_descriptions([])

        assert comp._sensors_description == ""
        assert (
            comp._effective_planning_prompt
            == comp._PLANNING_PROMPT + comp._CLOSING_PROMPT
        )


def _make_mock_plugin_with_describe(
    name="Lite3",
    vendor="DeepRobotics",
    version="1.0",
    description="A four-legged quadruped robot.",
):
    """Mock a `RobotPlugin` exposing the ``describe()`` surface that
    ``Cortex.set_robot_description`` consumes."""
    plugin = MagicMock()
    plugin.id = name.lower()
    plugin.describe.return_value = {
        "metadata": {
            "name": name,
            "vendor": vendor,
            "version": version,
            "description": description,
        },
        "feedbacks": [{"key": "Odometry"}, {"key": "Imu"}, {"key": "Float64"}],
        "commands": [{"key": "Twist"}],
        "actions": [{"name": "sit_stand"}, {"name": "stop"}],
        "events": [{"name": "low_battery"}],
    }
    return plugin


class TestCortexRobotDescription:
    """``set_robot_description`` augments the planning prompt with the
    attached robot's identity so the agent answers "who are you" correctly."""

    def test_description_augments_planning_prompt(self, rclpy_init, mock_model_client):
        plugin = _make_mock_plugin_with_describe(
            name="Lite3", description="A nimble quadruped."
        )
        comp = Cortex(
            outputs=[Topic(name="out", msg_type="String")],
            actions=[],
            model_client=mock_model_client,
            config=CortexConfig(),
            component_name="test_cortex_robot_desc",
        )
        mock_component_internals(comp)

        comp.set_robot_description(plugin)

        prompt = comp._effective_planning_prompt
        assert "Robot Identity" in prompt
        assert "Lite3" in prompt
        assert "DeepRobotics" in prompt
        assert "A nimble quadruped." in prompt
        # Capability overview is summarized
        assert "Odometry" in prompt and "Twist" in prompt
        # The base planning prompt is preserved
        assert comp._PLANNING_PROMPT in prompt
        # config + messages buffer kept in sync
        assert comp.config._system_prompt == prompt
        assert comp._session.request()[0]["content"] == prompt

    def test_none_plugin_is_noop(self, rclpy_init, mock_model_client):
        comp = Cortex(
            outputs=[Topic(name="out", msg_type="String")],
            actions=[],
            model_client=mock_model_client,
            config=CortexConfig(),
            component_name="test_cortex_robot_desc_none",
        )
        mock_component_internals(comp)

        comp.set_robot_description(None)

        assert comp._robot_description == ""
        assert comp._effective_planning_prompt == comp._PLANNING_PROMPT

    def test_memory_augmentation_preserves_robot_description(
        self, rclpy_init, mock_model_client
    ):
        """``_augment_planning_prompt_for_memory`` composes on top of the
        robot identity rather than clobbering it."""
        plugin = _make_mock_plugin_with_describe(name="Lite3")
        comp = Cortex(
            outputs=[Topic(name="out", msg_type="String")],
            actions=[],
            model_client=mock_model_client,
            config=CortexConfig(),
            component_name="test_cortex_robot_desc_memory",
        )
        mock_component_internals(comp)
        comp.set_robot_description(plugin)

        # No Memory component -> _augment_planning_prompt_for_memory early-returns;
        # the robot identity must survive untouched.
        comp._managed_components = {}
        comp._augment_planning_prompt_for_memory()
        assert "Robot Identity" in comp._effective_planning_prompt

    def test_compose_is_single_source_of_truth(self, rclpy_init, mock_model_client):
        """Both addendum slots compose into the prompt regardless of which
        augmentation ran -- the composer always rebuilds from both."""
        plugin = _make_mock_plugin_with_describe(name="Lite3")
        comp = Cortex(
            outputs=[Topic(name="out", msg_type="String")],
            actions=[],
            model_client=mock_model_client,
            config=CortexConfig(),
            component_name="test_cortex_compose",
        )
        mock_component_internals(comp)

        # Memory addendum set first, robot description second
        comp._memory_addendum = "\n\n=== Memory Guidance ===\nstub"
        comp._compose_planning_prompt()
        comp.set_robot_description(plugin)

        prompt = comp._effective_planning_prompt
        assert comp._PLANNING_PROMPT in prompt
        assert "Robot Identity" in prompt
        assert "Memory Guidance" in prompt
        # how a task is closed stays the end of the prompt
        assert prompt.endswith(comp._CLOSING_PROMPT)

    def test_the_recipes_instructions_are_added_to_the_prompt(
        self, rclpy_init, mock_model_client
    ):
        comp = Cortex(
            outputs=[Topic(name="out", msg_type="String")],
            actions=[],
            model_client=mock_model_client,
            config=CortexConfig(instructions="The tasks are spoken by a person."),
            component_name="test_cortex_instructions",
        )
        mock_component_internals(comp)

        comp._compose_planning_prompt()

        assert comp._effective_planning_prompt == (
            comp._PLANNING_PROMPT
            + "\n\nThe tasks are spoken by a person."
            + comp._CLOSING_PROMPT
        )


class TestStandingInForTheMonitor:
    """The Launcher builds the registry of what the stack can be asked to do
    and hands it to whichever node monitors the stack. Cortex takes it either
    way it can arrive"""

    def test_a_registry_passed_at_construction_is_kept(
        self, rclpy_init, mock_model_client
    ):
        registry = SystemActionRegistry.from_components([])
        comp = _make_cortex(
            [_make_mock_action()], mock_model_client, "test_cortex_registry"
        )

        comp._init_internal_monitor(components_names=[], action_registry=registry)

        assert comp._action_registry is registry
        assert comp._registry_given

    def test_a_registry_handed_over_later_is_installed(
        self, rclpy_init, mock_model_client
    ):
        """What the Launcher does: Cortex is built without the registry, and
        the one rebuilt with Cortex removed is handed over before activation"""
        registry = SystemActionRegistry.from_components([])
        comp = _make_cortex(
            [_make_mock_action()], mock_model_client, "test_cortex_registry_later"
        )
        comp._init_internal_monitor(components_names=[])
        assert not comp._registry_given

        comp.set_action_registry(registry)

        assert comp._action_registry is registry
        assert comp._registry_given


class TestDispatchingAGoal:
    """A component's action server runs one goal at a time and rejects a new
    one while it does, so Cortex replaces a goal it has running on that
    server before sending another"""

    TOOL = "send_goal_to_vla_run"

    def _dispatch(self, comp, client):
        mock_component_internals(comp)
        comp.get_action_client = MagicMock(return_value=client)
        return comp._send_action_goal_from_dict(
            self.TOOL, "vla", "vla/run", MagicMock(), {"task": "go to the kitchen"}
        )

    def _client(self, running, sent=True, canceled=(True, "ok")):
        client = MagicMock()
        client.goal_accepted = running
        client.action_returned = not running
        client.goal_rejected = False
        client.cancel_request.return_value = canceled
        client.send_request_from_dict.return_value = sent
        return client

    def test_an_idle_server_gets_the_goal_straight_away(
        self, rclpy_init, mock_model_client
    ):
        comp = _make_cortex([], mock_model_client, "test_cortex_dispatch_idle")
        client = self._client(running=False)

        result = self._dispatch(comp, client)

        client.cancel_request.assert_not_called()
        assert "dispatched" in result
        assert comp._active_action_clients[self.TOOL] is client

    def test_a_running_goal_is_canceled_before_the_new_one_is_sent(
        self, rclpy_init, mock_model_client
    ):
        comp = _make_cortex([], mock_model_client, "test_cortex_dispatch_replace")
        client = self._client(running=True)
        comp._active_action_clients[self.TOOL] = client
        order = MagicMock()
        order.attach_mock(client.cancel_request, "cancel")
        order.attach_mock(client.send_request_from_dict, "send")

        result = self._dispatch(comp, client)

        assert [c[0] for c in order.mock_calls] == ["cancel", "send"]
        assert "dispatched" in result
        assert comp._active_action_clients[self.TOOL] is client

    def test_a_goal_that_will_not_cancel_blocks_the_new_one(
        self, rclpy_init, mock_model_client
    ):
        comp = _make_cortex([], mock_model_client, "test_cortex_dispatch_stuck")
        client = self._client(running=True, canceled=(False, "Failed to cancel goal"))
        comp._active_action_clients[self.TOOL] = client

        result = self._dispatch(comp, client)

        client.send_request_from_dict.assert_not_called()
        assert result.startswith("Error:")
        assert "could not be canceled" in result
        # the running goal is still tracked
        assert comp._active_action_clients[self.TOOL] is client

    def test_a_rejection_is_reported_as_one(self, rclpy_init, mock_model_client):
        comp = _make_cortex([], mock_model_client, "test_cortex_dispatch_rejected")
        client = self._client(running=False, sent=False)
        client.goal_rejected = True

        result = self._dispatch(comp, client)

        assert result.startswith("Error:")
        assert "rejected" in result and "busy" in result
        # The way out is named: the planner can stop a goal it did not send
        assert "vla-cancel_main_goal" in result
        assert self.TOOL not in comp._active_action_clients


class TestTheStopTool:
    """Every component running an action server inherits cancel_main_goal,
    described by sugarcoat, so the registry walk offers it as a tool"""

    def test_action_server_components_get_it_and_others_do_not(
        self, rclpy_init, mock_model_client
    ):
        comp = _make_cortex([], mock_model_client, "test_cortex_stop_tool")
        arm = BaseComponent(
            component_name="test_cortex_stop_arm", main_action_type=VisionLanguageAction
        )
        arm.run_type = ComponentRunType.ACTION_SERVER
        worker = BaseComponent(component_name="test_cortex_stop_worker")
        mock_component_internals(comp)
        comp._action_registry = SystemActionRegistry.from_components([arm, worker])
        comp.get_routines = MagicMock(return_value=[])

        comp._register_system_tools()

        assert f"{arm.node_name}-cancel_main_goal" in comp._execution_tools
        assert f"{worker.node_name}-cancel_main_goal" not in comp._execution_tools
        tool = next(
            t["function"]
            for t in comp._execution_tool_descriptions
            if t["function"]["name"] == f"{arm.node_name}-cancel_main_goal"
        )
        assert tool["description"].startswith("Stop the goal")
        assert tool["parameters"]["properties"] == {}


def _noop(**_):
    return True, ""


class TestRoutinesAsTools:
    """Routines the Monitor hosts are skills for the planner: a start tool
    each, in the recipe author's words, plus pause, resume and abort"""

    CURSOR = {
        "name": "pick_object",
        "description": "Pick the object in front.",
        "steps": ["detect", "grasp"],
        "status": RoutineStatus.RUNNING,
        "index": 1,
        "active_step": "grasp",
        "step_message": "found it",
        "abort_reason": "",
        "elapsed": 4.3,
    }

    def _cortex(self, mock_model_client, name, cursors):
        comp = _make_cortex([], mock_model_client, name)
        mock_component_internals(comp)
        comp._action_registry = _registry()
        comp.get_routines = MagicMock(return_value=cursors)
        return comp

    def test_a_routine_given_to_cortex_is_hosted(self, rclpy_init, mock_model_client):
        routine = Routine("tidy", steps=[Action(_noop)], description="Tidy")
        comp = _make_cortex(
            [], mock_model_client, "test_cortex_routine_hosted", routines=[routine]
        )
        comp.host_routines = MagicMock()

        comp._init_internal_monitor(components_names=[])

        comp.host_routines.assert_called_once_with([routine])

    def test_a_routine_without_a_description_is_refused(
        self, rclpy_init, mock_model_client
    ):
        routine = Routine("tidy", steps=[Action(_noop)])

        with pytest.raises(ValueError, match="description"):
            _make_cortex(
                [],
                mock_model_client,
                "test_cortex_routine_undescribed",
                routines=[routine],
            )

    def test_each_hosted_routine_is_a_start_tool(self, rclpy_init, mock_model_client):
        comp = self._cortex(
            mock_model_client,
            "test_cortex_routine_tool",
            [dict(self.CURSOR, status=RoutineStatus.IDLE)],
        )

        comp._register_system_tools()

        tool = next(
            t["function"]
            for t in comp._execution_tool_descriptions
            if t["function"]["name"] == "routine-pick_object"
        )
        assert "Pick the object in front. Steps: detect, grasp." in tool["description"]
        assert tool["parameters"]["properties"] == {}
        for control in ("pause_routine", "resume_routine", "abort_routine"):
            assert control in comp._execution_tools

    def test_no_routines_means_no_control_tools(self, rclpy_init, mock_model_client):
        comp = self._cortex(mock_model_client, "test_cortex_routine_none", [])

        comp._register_system_tools()

        assert not comp._routine_tools
        assert "pause_routine" not in comp._execution_tools

    def test_starting_a_routine_tracks_it(self, rclpy_init, mock_model_client):
        comp = self._cortex(
            mock_model_client, "test_cortex_routine_start", [self.CURSOR]
        )
        comp._register_system_tools()
        comp.start_routine = MagicMock(return_value=(True, "Routine started"))

        result = comp._execute_system_tool("routine-pick_object", {})

        comp.start_routine.assert_called_once_with("pick_object")
        assert "started" in result
        assert comp._active_routines == {"pick_object"}

    def test_a_routine_that_will_not_start_is_an_error(
        self, rclpy_init, mock_model_client
    ):
        comp = self._cortex(
            mock_model_client, "test_cortex_routine_busy", [self.CURSOR]
        )
        comp._register_system_tools()
        comp.start_routine = MagicMock(return_value=(False, "already running"))

        result = comp._execute_system_tool("routine-pick_object", {})

        assert result.startswith("Error:") and "already running" in result
        assert not comp._active_routines

    def test_control_tools_reach_the_monitor(self, rclpy_init, mock_model_client):
        comp = self._cortex(
            mock_model_client, "test_cortex_routine_pause", [self.CURSOR]
        )
        comp._register_system_tools()
        comp.pause_routine = MagicMock(return_value=(True, "paused at grasp"))

        result = comp._execute_system_tool(
            "pause_routine", {"routine_name": "pick_object"}
        )

        comp.pause_routine.assert_called_once_with("pick_object")
        assert result == "paused at grasp"

    def test_the_status_block_follows_a_routine_to_its_end(
        self, rclpy_init, mock_model_client
    ):
        comp = self._cortex(
            mock_model_client, "test_cortex_routine_status", [self.CURSOR]
        )
        comp._active_routines = {"pick_object"}

        status = comp._monitor_active_clients()

        assert "routine-pick_object: running at step 'grasp'" in status
        assert "found it" in status
        assert comp._active_routines == {"pick_object"}

        comp.get_routines.return_value = [
            dict(self.CURSOR, status=RoutineStatus.COMPLETED, step_message="lifted")
        ]
        status = comp._monitor_active_clients()

        assert "routine-pick_object: COMPLETED | lifted" in status
        assert not comp._active_routines
        assert comp._monitor_active_clients() is None

    def test_ending_the_task_aborts_its_routines(self, rclpy_init, mock_model_client):
        comp = self._cortex(
            mock_model_client, "test_cortex_routine_abort", [self.CURSOR]
        )
        comp._active_routines = {"pick_object"}
        comp.abort_routine = MagicMock(return_value=(True, "aborted"))

        comp._cancel_all_active_clients()

        assert comp.abort_routine.call_args.args == ("pick_object",)
        assert not comp._active_routines

    def test_a_real_routine_runs_and_is_reported(self, rclpy_init, mock_model_client):
        """In process, through the Monitor: hosted, offered, started by its
        tool and followed to completion"""
        comp = _make_cortex([], mock_model_client, "test_cortex_routine_real")
        mock_component_internals(comp)
        comp._init_internal_monitor(components_names=[])
        comp.create_publisher = MagicMock()
        grasped = threading.Event()

        def detect(**_):
            return True, "detected"

        def grasp(**_):
            grasped.set()
            return True, "grasped"

        routine = Routine(
            "pick", steps=[Action(detect), Action(grasp)], description="Pick it up"
        )
        assert comp.add_routine(routine)[0]
        comp._register_system_tools()

        assert "started" in comp._execute_system_tool("routine-pick", {})
        assert grasped.wait(2.0)
        deadline = time.monotonic() + 2.0
        status = comp._monitor_active_clients()
        while comp._active_routines and time.monotonic() < deadline:
            time.sleep(0.02)
            status = comp._monitor_active_clients()

        assert "routine-pick: COMPLETED | grasped" in status
        assert not comp._active_routines


def _step(name, **args):
    """A planned tool call"""
    return {"function": {"name": name, "arguments": args}}


class _Handle:
    """A task goal handle whose cancellation arrives after a few reads"""

    def __init__(self, cancel_after=None):
        self.reads = 0
        self.cancel_after = cancel_after
        self.publish_feedback = MagicMock()
        self.canceled = MagicMock()

    @property
    def is_cancel_requested(self):
        self.reads += 1
        return self.cancel_after is not None and self.reads > self.cancel_after


class TestCompilingPlans:
    """A run of plan steps whose arguments are all known becomes one routine
    hosted by the Monitor, with no confirmation call between its steps"""

    def _cortex(self, mock_model_client, name):
        comp = _make_cortex([], mock_model_client, name)
        mock_component_internals(comp)
        comp.config.monitoring_interval = 0.01
        # The Monitor side: the registry with the Monitor's own actions, and
        # the routine machinery
        comp._init_internal_monitor(components_names=[])
        comp._action_registry.add(*_method("vision", "take_picture"))
        comp._action_registry.add(*_server("vla", "vla/run"))
        comp._action_registry.add(
            *_server("planner", "save_plan", COMPONENT_SERVICE, SetBool)
        )
        comp.create_publisher = MagicMock()
        comp.destroy_publisher = MagicMock()
        # The Monitor's wait checks the node context, which an unstarted node
        # does not have
        comp._context = MagicMock()
        comp._register_system_tools()
        # The stepwise engine, so a test sees when it is used
        comp._wait_for_active_clients = MagicMock(return_value=("EXECUTE", None))
        comp._execute_action_step = MagicMock(return_value="ran stepwise")
        return comp

    def _picture_taken(self, comp, returns=(True, "saved to /tmp/x.png")):
        comp._execute_component_method_srv_client = {"vision": MagicMock()}
        comp.execute_component_method = MagicMock(return_value=returns)

    def test_which_steps_compile(self, rclpy_init, mock_model_client):
        comp = self._cortex(mock_model_client, "test_cortex_compile_which")
        ref = comp._compiled_ref

        assert (
            ref(_step("vision-take_picture", topic_name="/cam"))
            == "vision/take_picture"
        )
        assert ref(_step("send_goal_to_vla_run", task="go")) == "vla/run"
        assert (
            ref(_step("send_goal_to_vla_run", task="go", wait_to_finish=True))
            == "vla/run"
        )
        assert ref(_step("wait", duration=2)) == "monitor/wait"
        # A goal the planner does not wait for runs alongside what follows
        assert (
            ref(_step("send_goal_to_vla_run", task="go", wait_to_finish=False)) is None
        )
        assert (
            ref(_step("send_goal_to_vla_run", task="go", wait_to_finish="false"))
            is None
        )
        # Services, Cortex's other tools and unknown tools run step by step
        assert ref(_step("send_request_to_planner_save_plan", data=True)) is None
        assert ref(_step("update_parameter", component="vision")) is None
        assert ref(_step("tts-say", text="hi")) is None
        # So does anything waiting for an earlier result, however deep
        assert (
            ref(_step("vision-take_picture", topic_name="<output from step 1>")) is None
        )
        assert (
            ref(
                _step(
                    "vision-take_picture", save_path={"dir": ["<output from step 2>"]}
                )
            )
            is None
        )
        as_json = {
            "function": {
                "name": "vision-take_picture",
                "arguments": '{"topic_name": "<output from step 1>"}',
            }
        }
        assert ref(as_json) is None

    def test_a_run_breaks_at_a_placeholder_or_a_stepwise_tool(
        self, rclpy_init, mock_model_client
    ):
        comp = self._cortex(mock_model_client, "test_cortex_compile_runs")
        plan = [
            _step("vision-take_picture", topic_name="/cam"),
            _step("send_goal_to_vla_run", task="go"),
            _step("vision-take_picture", topic_name="<output from step 1>"),
            _step("vision-take_picture", topic_name="/cam2"),
            _step("send_request_to_planner_save_plan", data=True),
        ]

        assert comp._compilable_run(plan, 0) == {
            0: "vision/take_picture",
            1: "vla/run",
        }
        assert comp._compilable_run(plan, 2) == {}
        # A lone component action is not worth a routine, a lone goal is
        assert comp._compilable_run(plan, 3) == {}
        assert comp._compilable_run(plan, 4) == {}
        goal = _step("send_goal_to_vla_run", task="go")
        assert comp._compilable_run([goal], 0) == {0: "vla/run"}
        # Decided once for the whole plan, keyed by where each run starts
        assert comp._compilable_runs(plan) == {
            0: {0: "vision/take_picture", 1: "vla/run"},
        }
        assert comp._compilable_runs(plan + [goal]) == {
            0: {0: "vision/take_picture", 1: "vla/run"},
            5: {5: "vla/run"},
        }
        concurrent = [
            _step("send_goal_to_vla_run", task="go", wait_to_finish=False),
            _step("vision-take_picture", topic_name="/cam"),
            _step("vision-take_picture", topic_name="/cam2"),
        ]
        assert comp._compilable_run(concurrent, 0) == {}
        assert comp._compilable_run(concurrent, 1) == {
            1: "vision/take_picture",
            2: "vision/take_picture",
        }
        comp.config.compile_routines = False
        assert comp._compilable_run(plan, 0) == {}

    def test_the_spec_of_a_run(self, rclpy_init, mock_model_client):
        comp = self._cortex(mock_model_client, "test_cortex_compile_spec")
        plan = [
            _step("vision-take_picture", topic_name="/cam"),
            _step("send_goal_to_vla_run", task="go", wait_to_finish=True),
            _step("wait", duration=1),
        ]

        spec = comp._routine_spec(
            plan, {0: "vision/take_picture", 1: "vla/run", 2: "monitor/wait"}
        )

        assert spec["name"].startswith("cortex_plan_")
        assert "1 to 3" in spec["description"]
        assert spec["steps"][0] == {
            "ref": "vision/take_picture",
            "name": "1_vision-take_picture",
            "kwargs": {"topic_name": "/cam"},
            "timeout": 60.0,
            "on_timeout": "fail",
        }
        assert spec["steps"][1] == {
            "ref": "vla/run",
            "name": "2_send_goal_to_vla_run",
            "goal": {"task": "go"},
        }
        assert spec["steps"][2] == {
            "ref": "monitor/wait",
            "name": "3_wait",
            "kwargs": {"duration": 1},
        }

    def test_a_compiled_run_executes_and_reports_each_step(
        self, rclpy_init, mock_model_client
    ):
        """End to end, in process: built through the Monitor, run by it,
        each step's message the planner's result, the routine gone after"""
        comp = self._cortex(mock_model_client, "test_cortex_compile_run")
        self._picture_taken(comp)
        handle = _Handle()
        plan = [
            _step("vision-take_picture", topic_name="/cam"),
            _step("wait", duration=0.05),
        ]

        results, aborted = comp._execute_plan(plan, handle, MagicMock())

        assert not aborted
        assert [r["result"] for r in results] == ["saved to /tmp/x.png", "Waited 0.05s"]
        assert not any(r["failed"] for r in results)
        called = comp.execute_component_method.call_args.args
        assert called[:3] == ("vision", "take_picture", {"topic_name": "/cam"})
        comp._wait_for_active_clients.assert_not_called()
        assert comp.get_routines() == []
        assert handle.publish_feedback.called

    def test_a_failed_step_ends_the_run_and_returns_to_planning(
        self, rclpy_init, mock_model_client
    ):
        comp = self._cortex(mock_model_client, "test_cortex_compile_failed")
        self._picture_taken(comp, returns=(False, "no camera"))
        plan = [
            _step("vision-take_picture", topic_name="/cam"),
            _step("vision-take_picture", topic_name="/cam2"),
            _step("vision-take_picture", topic_name="<output from step 2>"),
        ]

        results, aborted = comp._execute_plan(plan, _Handle(), MagicMock())

        assert not aborted
        assert len(results) == len(plan)
        assert results[0]["failed"] and "no camera" in results[0]["result"]
        assert results[1]["result"] == "NOT RUN: an earlier step failed"
        assert results[2]["result"] == "NOT RUN: an earlier step failed"
        comp._execute_action_step.assert_not_called()

    def test_cancelling_the_task_aborts_the_routine(
        self, rclpy_init, mock_model_client
    ):
        comp = self._cortex(mock_model_client, "test_cortex_compile_cancel")
        self._picture_taken(comp)
        handle = _Handle(cancel_after=2)
        started = time.monotonic()
        plan = [
            _step("vision-take_picture", topic_name="/cam"),
            _step("wait", duration=30),
        ]

        results, aborted = comp._execute_plan(plan, handle, MagicMock())

        assert aborted
        assert time.monotonic() - started < 5
        handle.canceled.assert_called_once()
        assert results[1]["result"].startswith("NOT RUN: the routine was aborted")
        assert comp.get_routines() == []

    def test_a_cancelled_task_does_not_wait_for_the_next_check(
        self, rclpy_init, mock_model_client
    ):
        comp = self._cortex(mock_model_client, "test_cortex_compile_cancel_wait")
        comp.config.monitoring_interval = 30
        self._picture_taken(comp)
        handle = _Handle(cancel_after=2)
        started = time.monotonic()
        plan = [
            _step("vision-take_picture", topic_name="/cam"),
            _step("wait", duration=30),
        ]

        _, aborted = comp._execute_plan(plan, handle, MagicMock())

        assert aborted
        assert time.monotonic() - started < 5
        handle.canceled.assert_called_once()

    def test_the_end_of_a_routine_does_not_wait_for_the_next_check(
        self, rclpy_init, mock_model_client
    ):
        comp = self._cortex(mock_model_client, "test_cortex_compile_end_wait")
        comp.config.monitoring_interval = 30
        self._picture_taken(comp)
        started = time.monotonic()
        plan = [
            _step("vision-take_picture", topic_name="/cam"),
            _step("wait", duration=0.3),
        ]

        results, aborted = comp._execute_plan(plan, _Handle(), MagicMock())

        assert not aborted
        assert time.monotonic() - started < 5
        assert results[1]["result"].startswith("Waited")

    def test_a_run_that_cannot_be_built_runs_step_by_step(
        self, rclpy_init, mock_model_client
    ):
        """A goal with a field its message does not have is refused when the
        routine is built, so the step falls back to the stepwise engine"""
        comp = self._cortex(mock_model_client, "test_cortex_compile_fallback")

        plan = [
            _step("vision-take_picture", topic_name="/cam"),
            _step("send_goal_to_vla_run", nope=1),
        ]

        results, aborted = comp._execute_plan(plan, _Handle(), MagicMock())

        assert not aborted
        assert [r["result"] for r in results] == ["ran stepwise"] * 2
        # Once for the run, not again from each of its remaining steps
        comp.get_logger().warning.assert_called_once()
        assert comp.get_routines() == []

    def test_a_single_compilable_step_runs_directly(
        self, rclpy_init, mock_model_client
    ):
        """A routine of one step would only add overhead"""
        comp = self._cortex(mock_model_client, "test_cortex_compile_single")
        comp.add_routine = MagicMock()

        results, _ = comp._execute_plan(
            [_step("vision-take_picture", topic_name="/cam")], _Handle(), MagicMock()
        )

        assert results[0]["result"] == "ran stepwise"
        comp.add_routine.assert_not_called()

    def test_compilation_can_be_switched_off(self, rclpy_init, mock_model_client):
        comp = self._cortex(mock_model_client, "test_cortex_compile_off")
        comp.config.compile_routines = False
        comp.add_routine = MagicMock()

        results, _ = comp._execute_plan(
            [_step("vision-take_picture", topic_name="/cam")], _Handle(), MagicMock()
        )

        assert results[0]["result"] == "ran stepwise"
        comp.add_routine.assert_not_called()

    def test_a_lone_awaited_goal_is_compiled(self, rclpy_init, mock_model_client):
        comp = self._cortex(mock_model_client, "test_cortex_compile_lone_goal")
        comp._execute_compiled = MagicMock(return_value=(1, None))

        comp._execute_plan(
            [_step("send_goal_to_vla_run", task="go")], _Handle(), MagicMock()
        )

        comp._execute_compiled.assert_called_once()
        comp._execute_action_step.assert_not_called()

    def test_a_goal_not_waited_for_runs_as_before(self, rclpy_init, mock_model_client):
        comp = self._cortex(mock_model_client, "test_cortex_compile_async_goal")
        comp._execute_compiled = MagicMock()

        results, _ = comp._execute_plan(
            [_step("send_goal_to_vla_run", task="go", wait_to_finish=False)],
            _Handle(),
            MagicMock(),
        )

        comp._execute_compiled.assert_not_called()
        assert results[0]["result"] == "ran stepwise"

    def _with_camera(self, comp):
        """The fixture's Cortex, with a plugin's actions in its registry"""
        camera = _PtzCamera(id="front_cam")
        plugins = SystemActionRegistry.from_components([], plugins=[camera])
        for entry in plugins.list():
            comp._action_registry.add(entry, interface=plugins.interface_for(entry.ref))
        comp._register_system_tools()
        return camera

    def test_plugin_actions_compile(self, rclpy_init, mock_model_client):
        comp = self._cortex(mock_model_client, "test_cortex_compile_plugin_ref")
        self._with_camera(comp)
        ref = comp._compiled_ref

        look = _step("front_cam-look_at", pan_deg=1, tilt_deg=2)
        assert ref(look) == "front_cam/look_at"
        # A required argument missing: step by step, where the error is reported
        assert ref(_step("front_cam-look_at", pan_deg=1)) is None
        # Alone, a plugin action runs directly, like a component action
        assert comp._compilable_run([look], 0) == {}

        spec = comp._routine_spec(
            [_step("front_cam-look_at", pan_deg=1, tilt_deg=2, speed=9)],
            {0: "front_cam/look_at"},
        )
        assert spec["steps"][0] == {
            "ref": "front_cam/look_at",
            "name": "1_front_cam-look_at",
            "kwargs": {"pan_deg": 1, "tilt_deg": 2},
            "timeout": 60.0,
            "on_timeout": "fail",
        }

    def test_a_run_of_plugin_actions_executes(self, rclpy_init, mock_model_client):
        """End to end: built by the plugin's factory, run by the Monitor"""
        comp = self._cortex(mock_model_client, "test_cortex_compile_plugin_run")
        camera = self._with_camera(comp)
        plan = [
            _step("front_cam-look_at", pan_deg=1, tilt_deg=2),
            _step("front_cam-look_at", pan_deg=3, tilt_deg=4),
        ]

        results, aborted = comp._execute_plan(plan, _Handle(), MagicMock())

        assert not aborted
        assert camera.aimed == [(1, 2), (3, 4)]
        assert [r["result"] for r in results] == [
            "aimed at pan 1, tilt 2",
            "aimed at pan 3, tilt 4",
        ]
        comp._execute_action_step.assert_not_called()

    def test_the_prompt_mandates_the_placeholder_spelling(self):
        assert '"<output from step N>"' in Cortex._PLANNING_PROMPT
        assert "wait_to_finish=false" in Cortex._PLANNING_PROMPT


class _Watched:
    """A managed component with topics, as inspection and events see it"""

    def __init__(self, name):
        self.node_name = name
        self.in_topics = []
        self.out_topics = [Topic(name="detections", msg_type="Detections")]

    def inspect_component(self):
        return f"Component {self.node_name}"


class _Battery(SensorPlugin):
    """A plugin offering one condition, a battery threshold"""

    def __init__(self):
        self.metadata = PluginMetadata(name="Battery")
        self.level = Topic(name="battery_level", msg_type="Float32")
        self.events = EventRegistry({"low_battery": self._make_low_battery})

    def _make_low_battery(self, threshold: float = 20.0) -> Event:
        """Fire when the battery drops below threshold percent"""
        return Event(self.level.msg.data < threshold, on_change=True)


class TestEventsAsTools:
    """A standing instruction becomes a runtime event on the Monitor: a
    condition on a topic field the planner has seen in inspection, and
    actions by registry reference"""

    PERSON = {
        "topic": "detections",
        "field": "labels",
        "operator": "contains",
        "value": "person",
    }
    TAKE = {"tool": "vision-take_picture", "arguments": {"topic_name": "/cam"}}

    def _cortex(self, mock_model_client, name):
        comp = _make_cortex([], mock_model_client, name)
        mock_component_internals(comp)
        comp._init_internal_monitor(
            components_names=[], components=[_Watched("vision")]
        )
        comp._action_registry.add(*_method("vision", "take_picture"))
        comp._action_registry.add(*_server("vla", "vla/run"))
        comp.create_subscription = MagicMock()
        comp.create_publisher = MagicMock()
        # The event lists a Monitor creates when it activates, which needs a
        # live node. A runtime event is added to them
        comp._Monitor__events = []
        comp._Monitor__event_listeners = {}
        comp.config.enable_events = True
        comp._register_system_tools()
        comp._routine_tools["routine-patrol"] = "patrol"
        return comp

    def _add(self, comp, **overrides):
        call = {
            "event_id": "spot_person",
            "conditions": [self.PERSON],
            "actions": [self.TAKE],
        }
        call.update(overrides)
        return comp._execute_system_tool("add_event", call)

    def test_inspection_lists_the_fields_of_each_topic(
        self, rclpy_init, mock_model_client
    ):
        comp = self._cortex(mock_model_client, "test_cortex_events_inspect")

        text = comp._inspect_component("vision")

        assert "Topic fields, for event conditions:" in text
        assert "detections (Detections):" in text
        assert "labels: sequence<string>" in text
        assert "header.frame_id: string" in text

    def test_the_tools_are_registered(self, rclpy_init, mock_model_client):
        comp = self._cortex(mock_model_client, "test_cortex_events_tools")

        assert {"add_event", "remove_event", "list_events"} <= comp._execution_tools
        assert "list_events" in comp._planning_tools
        assert "add_event" not in comp._planning_tools

    def test_an_event_is_installed_listed_and_removed(
        self, rclpy_init, mock_model_client
    ):
        """Through the Monitor, in process"""
        comp = self._cortex(mock_model_client, "test_cortex_events_round_trip")

        result = self._add(comp)

        assert not result.startswith("Error"), result
        assert "spot_person" in json.loads(
            comp._execute_planning_tool("list_events", {})
        )
        removed = comp._execute_system_tool("remove_event", {"event_id": "spot_person"})
        assert not removed.startswith("Error"), removed
        assert json.loads(comp._execute_system_tool("list_events", {})) == {}

    def test_the_condition_is_written_as_sugarcoat_reads_it(
        self, rclpy_init, mock_model_client
    ):
        comp = self._cortex(mock_model_client, "test_cortex_events_condition")

        event, actions = comp._event_spec({
            "event_id": "e",
            "conditions": [self.PERSON],
            "actions": [self.TAKE],
        })

        condition = event["condition"]
        assert condition["type"] == "simple"
        assert condition["topic_name"] == "detections"
        assert condition["topic_msg_type"] == "Detections"
        assert condition["attribute_path"] == ["labels"]
        assert condition["operator"] == "contains"
        assert condition["ref_value"] == "person"
        assert "topic_qos_config" in condition
        assert event["name"] == "e"
        assert event["handle_once"] is True and event["on_change"] is False
        assert actions == [
            {"ref": "vision/take_picture", "kwargs": {"topic_name": "/cam"}}
        ]

    def test_action_arguments_written_as_a_json_string_are_read(
        self, rclpy_init, mock_model_client
    ):
        """The model can write the arguments it nests in an action as a JSON
        string, unlike the arguments of its own tool call"""
        comp = self._cortex(mock_model_client, "test_cortex_events_string_args")
        take = {**self.TAKE, "arguments": json.dumps(self.TAKE["arguments"])}

        _, actions = comp._event_spec({
            "event_id": "e",
            "conditions": [self.PERSON],
            "actions": [take],
        })

        assert actions == [
            {"ref": "vision/take_picture", "kwargs": {"topic_name": "/cam"}}
        ]

    def test_several_conditions_are_grouped(self, rclpy_init, mock_model_client):
        comp = self._cortex(mock_model_client, "test_cortex_events_group")
        frame = {
            "topic": "detections",
            "field": "header.frame_id",
            "operator": "equals",
            "value": "cam",
        }
        call = {
            "event_id": "e",
            "conditions": [self.PERSON, frame],
            "actions": [self.TAKE],
        }

        event, _ = comp._event_spec({**call, "match": "any"})
        assert event["condition"]["type"] == "composite"
        assert event["condition"]["logic_operator"] == 2
        assert len(event["condition"]["sub_conditions"]) == 2

        event, _ = comp._event_spec(call)
        assert event["condition"]["logic_operator"] == 1

    def test_no_field_means_any_message(self, rclpy_init, mock_model_client):
        comp = self._cortex(mock_model_client, "test_cortex_events_any")

        event, _ = comp._event_spec({
            "event_id": "e",
            "conditions": [{"topic": "detections"}],
            "actions": [self.TAKE],
        })

        assert event["condition"]["attribute_path"] == []
        assert event["condition"]["operator"] == "none"
        assert event["condition"]["ref_value"] is None

    def test_a_kept_event_fires_on_the_transition(self, rclpy_init, mock_model_client):
        comp = self._cortex(mock_model_client, "test_cortex_events_kept")

        event, _ = comp._event_spec({
            "event_id": "e",
            "conditions": [self.PERSON],
            "actions": [self.TAKE],
            "once": False,
        })

        assert event["handle_once"] is False and event["on_change"] is True

    def test_what_an_event_may_run(self, rclpy_init, mock_model_client):
        comp = self._cortex(mock_model_client, "test_cortex_events_actions")

        _, specs = comp._event_spec({
            "event_id": "e",
            "conditions": [self.PERSON],
            "actions": [
                {
                    "tool": "send_goal_to_vla_run",
                    "arguments": {"task": "go", "wait_to_finish": True},
                },
                {"tool": "routine-patrol"},
                {"tool": "abort_routine", "arguments": {"routine_name": "patrol"}},
            ],
        })

        assert specs == [
            {"ref": "vla/run", "goal": {"task": "go"}},
            {"ref": "monitor/start_routine", "kwargs": {"routine_name": "patrol"}},
            {"ref": "monitor/abort_routine", "kwargs": {"routine_name": "patrol"}},
        ]

    def test_what_is_refused(self, rclpy_init, mock_model_client):
        comp = self._cortex(mock_model_client, "test_cortex_events_refused")
        bad_conditions = [
            ({"topic": "ghost"}, "Unknown topic"),
            (
                {
                    "topic": "detections",
                    "field": "colour",
                    "operator": "equals",
                    "value": 1,
                },
                "has no field",
            ),
            (
                {"topic": "detections", "field": "labels", "value": "x"},
                "needs an operator",
            ),
            (
                {
                    "topic": "detections",
                    "field": "labels",
                    "operator": "near",
                    "value": "x",
                },
                "needs an operator",
            ),
        ]
        for condition, why in bad_conditions:
            result = self._add(comp, conditions=[condition])
            assert result.startswith("Error:") and why in result, result
        for tool in ("wait", "inspect_component", "add_event", "unknown.tool"):
            result = self._add(comp, actions=[{"tool": tool}])
            assert result.startswith("Error:") and "cannot run" in result, result
        assert self._add(comp, event_id="").startswith("Error:")
        assert self._add(comp, conditions=[]).startswith("Error:")
        assert self._add(comp, actions=[]).startswith("Error:")
        assert json.loads(comp._execute_system_tool("list_events", {})) == {}

    def _with_battery(self, comp):
        """The fixture's Cortex with a plugin offering a condition"""
        plugins = SystemActionRegistry.from_components(
            [], plugins=[_Battery(id="base")]
        )
        for event in plugins.events():
            comp._action_registry.add_event_factory(
                event, plugins.event_factory_for(event.ref)
            )
        comp._execution_tools.discard("add_event")
        comp._execution_tool_descriptions = [
            t
            for t in comp._execution_tool_descriptions
            if t["function"]["name"] not in self._EVENT_TOOL_NAMES
        ]
        comp._register_event_tools()

    _EVENT_TOOL_NAMES = ("add_event", "remove_event", "list_events")

    def test_a_plugin_condition_is_offered(self, rclpy_init, mock_model_client):
        comp = self._cortex(mock_model_client, "test_cortex_events_plugin_offer")
        self._with_battery(comp)

        add = next(
            t["function"]
            for t in comp._execution_tool_descriptions
            if t["function"]["name"] == "add_event"
        )
        options = add["parameters"]["properties"]["plugin_condition"]
        assert options["properties"]["name"]["enum"] == ["base-low_battery"]
        assert "conditions" not in add["parameters"]["required"]
        assert "base-low_battery(threshold" in comp._events_addendum

    def test_a_plugin_condition_is_written_by_reference(
        self, rclpy_init, mock_model_client
    ):
        comp = self._cortex(mock_model_client, "test_cortex_events_plugin_spec")
        self._with_battery(comp)
        call = {
            "event_id": "dock_when_low",
            "plugin_condition": {
                "name": "base-low_battery",
                "arguments": {"threshold": 15},
            },
            "actions": [self.TAKE],
            "once": False,
        }

        event, _ = comp._event_spec(call)

        assert event["ref"] == "base/low_battery"
        assert event["kwargs"] == {"threshold": 15}
        assert "condition" not in event
        assert event["handle_once"] is False and event["on_change"] is True

    def test_a_plugin_event_is_installed(self, rclpy_init, mock_model_client):
        """Through the Monitor, which builds it with the plugin's factory"""
        comp = self._cortex(mock_model_client, "test_cortex_events_plugin_install")
        self._with_battery(comp)

        result = self._add(
            comp,
            conditions=None,
            plugin_condition={
                "name": "base-low_battery",
                "arguments": {"threshold": 15},
            },
        )

        assert not result.startswith("Error"), result
        assert "spot_person" in json.loads(comp._execute_system_tool("list_events", {}))

    def test_plugin_conditions_that_are_refused(self, rclpy_init, mock_model_client):
        comp = self._cortex(mock_model_client, "test_cortex_events_plugin_refused")
        self._with_battery(comp)

        unknown = self._add(
            comp, conditions=None, plugin_condition={"name": "base-on_fire"}
        )
        both = self._add(comp, plugin_condition={"name": "base-low_battery"})

        assert unknown.startswith("Error:") and "base/low_battery" in unknown
        assert both.startswith("Error:") and "not both" in both

    def test_off_by_default(self, rclpy_init, mock_model_client):
        """Neither the tools nor the prompt guidance, unless the recipe asks"""
        comp = _make_cortex([], mock_model_client, "test_cortex_events_off")
        mock_component_internals(comp)
        comp._action_registry = _registry()
        comp.get_routines = MagicMock(return_value=[])

        comp._managed_components = {"vision": _Watched("vision")}
        comp._register_system_tools()
        comp._compose_planning_prompt()

        assert not {"add_event", "remove_event", "list_events"} & comp._execution_tools
        assert "add_event" not in comp._effective_planning_prompt
        assert "Topic fields" not in comp._inspect_component("vision")

    def test_the_prompt_points_at_events_when_enabled(
        self, rclpy_init, mock_model_client
    ):
        comp = self._cortex(mock_model_client, "test_cortex_events_prompt")

        comp._compose_planning_prompt()

        assert "=== Standing Instructions ===" in comp._effective_planning_prompt
        assert "add_event" in comp._effective_planning_prompt
        assert "add_event" not in Cortex._PLANNING_PROMPT


class TestTheWaitTool:
    """The planner has no other way to dwell. The wait runs in slices, so a
    cancelled task does not sit it out"""

    def _cortex(self, mock_model_client, name):
        comp = _make_cortex([], mock_model_client, name)
        mock_component_internals(comp)
        comp.config.monitoring_interval = 0.01
        comp.get_routines = MagicMock(return_value=[])
        return comp

    def test_it_is_an_execution_tool(self, rclpy_init, mock_model_client):
        comp = self._cortex(mock_model_client, "test_cortex_wait_tool")
        comp._action_registry = _registry()

        comp._register_system_tools()

        assert "wait" in comp._execution_tools

    def test_it_waits_the_duration(self, rclpy_init, mock_model_client):
        comp = self._cortex(mock_model_client, "test_cortex_wait_duration")
        started = time.monotonic()

        result = comp._execute_system_tool("wait", {"duration": 0.05})

        assert time.monotonic() - started >= 0.05
        assert result.startswith("Waited")

    def test_a_cancelled_task_cuts_it_short(self, rclpy_init, mock_model_client):
        comp = self._cortex(mock_model_client, "test_cortex_wait_cancelled")
        comp._main_goal_handle = MagicMock(is_cancel_requested=True)
        started = time.monotonic()

        result = comp._execute_system_tool("wait", {"duration": 30})

        assert time.monotonic() - started < 1
        assert "cancelled" in result

    def test_a_bad_duration_is_refused(self, rclpy_init, mock_model_client):
        comp = self._cortex(mock_model_client, "test_cortex_wait_bad")

        assert comp._wait("soon").startswith("Error:")
        assert comp._wait(-1).startswith("Error:")


class TestToolsFromTheRegistry:
    """Everything a component offers reaches Cortex through the action
    registry the Launcher built: described methods with their schema whole,
    action servers and services with their message fields"""

    def _register(self, comp, *entries):
        mock_component_internals(comp)
        comp._action_registry = _registry(*entries)
        comp.get_routines = MagicMock(return_value=[])
        comp._register_system_tools()

    def _tool(self, comp, name, phase="execution"):
        described = (
            comp._execution_tool_descriptions
            if phase == "execution"
            else comp._planning_tool_descriptions
        )
        return next(t["function"] for t in described if t["function"]["name"] == name)

    def test_a_described_method_is_a_tool_with_its_schema(
        self, rclpy_init, mock_model_client
    ):
        comp = _make_cortex([], mock_model_client, "test_cortex_registry_method")

        self._register(comp, _method("vision", "take_picture"))

        tool = self._tool(comp, "vision-take_picture")
        assert tool["description"] == "take_picture on vision"
        assert tool["parameters"]["required"] == ["topic"]
        assert comp._tool_refs["vision-take_picture"] == "vision/take_picture"

    def test_the_phase_in_the_schema_routes_the_tool(
        self, rclpy_init, mock_model_client
    ):
        comp = _make_cortex([], mock_model_client, "test_cortex_registry_phase")

        self._register(
            comp,
            _method("memory", "recall", phase="planning"),
            _method("memory", "body_status", phase="both"),
            _method("memory", "start_episode"),
        )

        assert "memory-recall" in comp._planning_tools
        assert "memory-recall" not in comp._execution_tools
        assert "memory-body_status" in comp._planning_tools
        assert "memory-body_status" in comp._execution_tools
        assert "memory-start_episode" not in comp._planning_tools
        assert "memory-start_episode" in comp._execution_tools
        # The phase is Cortex's business, not the model's
        assert "phase" not in self._tool(comp, "memory-recall", "planning")

    def test_what_is_not_offered(self, rclpy_init, mock_model_client):
        """Lifecycle methods, methods without a description, Cortex's own
        actions and the Monitor's methods are not tools"""
        comp = _make_cortex([], mock_model_client, "test_cortex_registry_filter")
        monitor_entry = RegisteredAction(
            ref=f"{MONITOR_OWNER}/start_routine",
            owner=MONITOR_OWNER,
            name="start_routine",
            kind=MONITOR_METHOD,
        )

        self._register(
            comp,
            _method("vision", "restart"),
            _method("vision", "undescribed", described=False),
            _method(comp.node_name, "cancel_main_goal"),
            (monitor_entry, None),
            _method("vision", "track"),
        )

        assert comp._tool_refs == {"vision-track": "vision/track"}

    def test_the_fallbacks_of_a_component_are_not_offered(
        self, rclpy_init, mock_model_client
    ):
        comp = _make_cortex([], mock_model_client, "test_cortex_registry_fallbacks")

        self._register(
            comp,
            _method("assistant", "fallback_to_local", fallback=True),
            _method("assistant", "change_model_client"),
        )

        assert comp._tool_refs == {
            "assistant-change_model_client": "assistant/change_model_client"
        }

    def test_an_action_server_is_a_goal_tool(self, rclpy_init, mock_model_client):
        comp = _make_cortex([], mock_model_client, "test_cortex_registry_server")

        self._register(comp, _server("vla", "vla/run"))

        tool = self._tool(comp, "send_goal_to_vla_run")
        assert "task" in tool["parameters"]["properties"]
        assert tool["parameters"]["properties"]["wait_to_finish"]["type"] == "boolean"
        assert "wait_to_finish" not in tool["parameters"]["required"]
        assert "'vla' component's action server" in tool["description"]
        assert comp._tool_refs["send_goal_to_vla_run"] == "vla/run"

    def test_a_service_is_a_request_tool(self, rclpy_init, mock_model_client):
        """Any service the registry lists, a component's main one included"""
        comp = _make_cortex([], mock_model_client, "test_cortex_registry_service")

        self._register(
            comp, _server("planner", "save_plan", COMPONENT_SERVICE, SetBool)
        )

        tool = self._tool(comp, "send_request_to_planner_save_plan")
        assert "data" in tool["parameters"]["properties"]
        assert (
            comp._tool_refs["send_request_to_planner_save_plan"] == "planner/save_plan"
        )

    def test_two_components_with_one_server_name_get_two_tools(
        self, rclpy_init, mock_model_client
    ):
        """A server tool is named from its registry reference, owner and
        server, so a bare server name two components share cannot collide"""
        comp = _make_cortex([], mock_model_client, "test_cortex_registry_shared")

        self._register(comp, _server("planner", "run"), _server("vla", "run"))

        assert comp._tool_refs["send_goal_to_planner_run"] == "planner/run"
        assert comp._tool_refs["send_goal_to_vla_run"] == "vla/run"

    def test_registering_twice_registers_once(self, rclpy_init, mock_model_client):
        """A component activated again must not offer every tool twice"""
        comp = _make_cortex([], mock_model_client, "test_cortex_registry_twice")

        self._register(comp, _server("vla", "vla/run"), _method("vision", "track"))
        comp._register_system_tools()

        names = [t["function"]["name"] for t in comp._execution_tool_descriptions]
        assert names.count("send_goal_to_vla_run") == 1
        assert names.count("vision-track") == 1

    def test_a_goal_tool_is_dispatched_by_its_entry(
        self, rclpy_init, mock_model_client
    ):
        comp = _make_cortex([], mock_model_client, "test_cortex_registry_goal")
        self._register(comp, _server("vla", "vla/run"))
        comp._send_action_goal_from_dict = MagicMock(return_value="sent")

        result = comp._execute_system_tool(
            "send_goal_to_vla_run", {"task": "go", "wait_to_finish": False}
        )

        # The wait flag is Cortex's, not a field of the goal message
        assert result == "sent"
        comp._send_action_goal_from_dict.assert_called_once_with(
            "send_goal_to_vla_run",
            "vla",
            "vla/run",
            VisionLanguageAction,
            {"task": "go"},
        )

    def test_a_request_tool_is_dispatched_by_its_entry(
        self, rclpy_init, mock_model_client
    ):
        comp = _make_cortex([], mock_model_client, "test_cortex_registry_request")
        self._register(
            comp, _server("planner", "save_plan", COMPONENT_SERVICE, SetBool)
        )
        comp._send_service_request_from_dict = MagicMock(return_value="done")

        result = comp._execute_system_tool(
            "send_request_to_planner_save_plan", {"data": True}
        )

        assert result == "done"
        comp._send_service_request_from_dict.assert_called_once_with(
            "planner", "save_plan", SetBool, {"data": True}
        )


class TestThePhaseTravelsWithTheDescription:
    """The wrapper writes the phase into the description the decorator
    stores, so it reaches Cortex with the schema through the registry"""

    def test_a_given_phase_and_the_default(self):
        described = {
            "type": "function",
            "function": {"name": "probe", "description": "Probe", "parameters": {}},
        }

        class Probe:
            @component_action(description=described, phase=ActionPhase.PLANNING)
            def probe(self) -> ActionReturnType:
                return True, "probed"

            @component_action(description=described)
            def act(self) -> ActionReturnType:
                return True, "acted"

        probe = json.loads(Probe.probe._action_description)
        act = json.loads(Probe.act._action_description)
        assert probe["phase"] == "planning"
        assert act["phase"] == "execution"
        # The description itself is untouched
        assert probe["function"] == described["function"]


class TestCallingAComponentAction:
    """Cortex reaches a component's actions through the Monitor, which reads
    the service response into the (success, message) action contract. What
    the LLM sees as the tool result is that message, or an error line"""

    def _call(self, comp, returns=None, raises=None):
        """Through the real resolver, down to the method service call"""
        mock_component_internals(comp)
        comp._action_registry = _registry(_method("memory", "start_episode"))
        comp._tool_refs["memory-start_episode"] = "memory/start_episode"
        comp._execute_component_method_srv_client = {"memory": MagicMock()}
        comp.execute_component_method = MagicMock(
            return_value=returns, side_effect=raises
        )
        return comp._call_component_action("memory-start_episode", {"name": "tidy"})

    def test_the_actions_message_is_the_tool_result(
        self, rclpy_init, mock_model_client
    ):
        comp = _make_cortex([], mock_model_client, "test_cortex_call_message")

        result = self._call(comp, (True, "Episode 'tidy' started"))

        called = comp.execute_component_method.call_args.args
        assert called[:3] == ("memory", "start_episode", {"name": "tidy"})
        assert result == "Episode 'tidy' started"

    def test_a_failure_is_an_error_line(self, rclpy_init, mock_model_client):
        comp = _make_cortex([], mock_model_client, "test_cortex_call_failure")

        result = self._call(comp, (False, "no such layer"))

        assert result.startswith("Error:")
        assert "no such layer" in result

    def test_an_empty_message_is_a_confirmation(self, rclpy_init, mock_model_client):
        comp = _make_cortex([], mock_model_client, "test_cortex_call_empty")

        assert "executed successfully" in self._call(comp, (True, ""))

    def test_a_raised_error_is_reported_not_raised(self, rclpy_init, mock_model_client):
        comp = _make_cortex([], mock_model_client, "test_cortex_call_raises")

        result = self._call(comp, raises=KeyError("memory"))

        assert result.startswith("Error calling memory-start_episode")

    def test_a_tool_the_registry_does_not_know_is_refused(
        self, rclpy_init, mock_model_client
    ):
        comp = _make_cortex([], mock_model_client, "test_cortex_call_unknown")
        mock_component_internals(comp)

        result = comp._call_component_action("ghost.action", {})

        assert result.startswith("Error: Unknown tool")

    def test_the_parameter_tool_reads_the_contract_too(
        self, rclpy_init, mock_model_client
    ):
        comp = _make_cortex([], mock_model_client, "test_cortex_call_parameter")
        mock_component_internals(comp)
        comp.update_parameter = MagicMock(return_value=(True, "updated"))
        args = {"component": "vision", "param_name": "threshold", "new_value": "0.5"}

        assert "executed successfully" in comp._execute_system_tool(
            "update_parameter", args
        )
        comp.update_parameter.assert_called_once_with("vision", "threshold", "0.5")

        comp.update_parameter.return_value = (False, "unknown parameter")
        result = comp._execute_system_tool("update_parameter", args)
        assert result.startswith("Error:") and "unknown parameter" in result


class TestScratchFunctions:
    """The planner writes its own actions and conditions, when the config
    allows it, and they become tools and add_event conditions at once"""

    NOTE = (
        "def note(text: str) -> tuple[bool, str]:\n"
        '    """Append a line to the notes file"""\n'
        '    return True, f"noted {text}"\n'
    )
    HOT = 'def hot() -> bool:\n    """The CPU is hot"""\n    return True\n'

    def _cortex(self, mock_model_client, name, **config):
        comp = _make_cortex(
            [],
            mock_model_client,
            name,
            config=CortexConfig(
                enable_scratch_functions=True, enable_events=True, **config
            ),
        )
        mock_component_internals(comp)
        comp._init_internal_monitor(components_names=[])
        comp._action_registry.add(*_method("tts", "say"))
        comp._action_registry.add(*_server("vla", "vla/run"))
        comp.create_publisher = MagicMock()
        comp._context = MagicMock()
        comp._register_system_tools()
        return comp

    def _tool(self, comp, name):
        return next(
            (
                t["function"]
                for t in comp._planning_tool_descriptions
                + comp._execution_tool_descriptions
                if t["function"]["name"] == name
            ),
            None,
        )

    def test_the_tools_are_offered_only_when_allowed(
        self, rclpy_init, mock_model_client
    ):
        comp = _make_cortex(
            [],
            mock_model_client,
            "test_cortex_scratch_off",
            config=CortexConfig(enable_events=True),
        )
        mock_component_internals(comp)
        comp._init_internal_monitor(components_names=[])
        comp._context = MagicMock()
        comp._register_system_tools()
        assert not set(comp._SCRATCH_TOOLS) & comp._planning_tools
        # Nothing the planner reads mentions the ability
        shown = comp._effective_planning_prompt + repr(
            comp._planning_tool_descriptions + comp._execution_tool_descriptions
        )
        assert "write_function" not in shown and "scratch" not in shown
        assert comp._execute_planning_tool(
            "write_function", {"name": "f", "kind": "action", "source": ""}
        ).startswith("Error: Unknown planning tool")

        comp = self._cortex(
            mock_model_client,
            "test_cortex_scratch_on",
            scratch_notes="SMTP_HOST is set",
        )
        assert set(comp._SCRATCH_TOOLS) <= comp._planning_tools
        description = self._tool(comp, "write_function")["description"]
        assert "run_action(" in description and "os.environ" in description
        assert "About the environment: SMTP_HOST is set" in description

    def test_a_written_action_is_a_tool_at_once(self, rclpy_init, mock_model_client):
        comp = self._cortex(mock_model_client, "test_cortex_scratch_action")

        result = comp._execute_planning_tool(
            "write_function", {"name": "note", "kind": "action", "source": self.NOTE}
        )

        assert result.startswith("Written action 'note'") and "scratch-note" in result
        entry = comp._action_registry.get("scratch/note")
        assert entry.kind == PLUGIN_ACTION and entry.owner == "scratch"
        assert "scratch-note" in comp._execution_tools
        assert self._tool(comp, "scratch-note")["parameters"]["required"] == ["text"]
        # it runs through the Monitor like a plugin action
        assert comp._executable_for(entry)(text="hi") == (True, "noted hi")

    def test_a_written_condition_is_offered_to_add_event(
        self, rclpy_init, mock_model_client
    ):
        comp = self._cortex(mock_model_client, "test_cortex_scratch_condition")

        result = comp._execute_planning_tool(
            "write_function", {"name": "hot", "kind": "condition", "source": self.HOT}
        )

        assert result.startswith("Written condition 'hot'") and "scratch-hot" in result
        names = self._tool(comp, "add_event")["parameters"]["properties"][
            "plugin_condition"
        ]["properties"]["name"]["enum"]
        assert "scratch-hot" in names
        event, _ = comp._event_spec({
            "event_id": "cpu",
            "plugin_condition": {"name": "scratch-hot", "arguments": {"check_rate": 2}},
            "actions": [{"tool": "tts-say", "arguments": {"topic": "x"}}],
            "once": False,
        })
        # the flags reach the factory, which is what a polled event keeps
        assert event["ref"] == "scratch/hot"
        assert event["kwargs"] == {
            "check_rate": 2.0,
            "handle_once": False,
            "on_change": True,
        }
        built = comp._action_registry.event_factory_for("scratch/hot")(
            **event["kwargs"]
        )
        assert built._is_action_based and built.check_rate == 2.0 and built._on_change

    def test_a_bad_source_is_refused_and_registers_nothing(
        self, rclpy_init, mock_model_client
    ):
        comp = self._cortex(mock_model_client, "test_cortex_scratch_bad")
        result = comp._execute_planning_tool(
            "write_function",
            {
                "name": "hot",
                "kind": "condition",
                "source": "def hot(a) -> bool:\n    return True",
            },
        )
        assert result.startswith("Error:")
        assert "scratch/hot" not in comp._action_registry
        assert (
            comp._execute_planning_tool("list_functions", {})
            == "No functions have been written."
        )

    def test_rewriting_replaces_and_removing_forgets(
        self, rclpy_init, mock_model_client
    ):
        comp = self._cortex(mock_model_client, "test_cortex_scratch_rewrite")
        comp._execute_planning_tool(
            "write_function", {"name": "note", "kind": "action", "source": self.NOTE}
        )

        again = self.NOTE.replace("noted", "wrote").replace(
            "text: str", "text: str, loud: bool = False"
        )
        result = comp._execute_planning_tool(
            "write_function", {"name": "note", "kind": "action", "source": again}
        )

        assert "Events installed with the earlier version keep it" in result
        assert comp._executable_for(comp._action_registry.get("scratch/note"))(
            text="x"
        ) == (True, "wrote x")
        assert "loud" in self._tool(comp, "scratch-note")["parameters"]["properties"]
        assert "- note (action)" in comp._execute_planning_tool("list_functions", {})
        assert comp._execute_planning_tool("read_function", {"name": "note"}) == again

        result = comp._execute_planning_tool("remove_function", {"name": "note"})
        assert result == "Removed action 'note'."
        assert "scratch/note" not in comp._action_registry
        assert (
            self._tool(comp, "scratch-note") is None
            and "scratch-note" not in comp._execution_tools
        )
        assert comp._execute_planning_tool(
            "remove_function", {"name": "note"}
        ).startswith("Error:")

    def test_a_written_condition_given_as_a_topic_is_pointed_to_plugin_condition(
        self, rclpy_init, mock_model_client
    ):
        comp = self._cortex(mock_model_client, "test_cortex_scratch_as_topic")
        comp._execute_planning_tool(
            "write_function", {"name": "hot", "kind": "condition", "source": self.HOT}
        )

        result = comp._run_event_tool(
            "add_event",
            {
                "event_id": "cpu",
                "conditions": [
                    {
                        "topic": "scratch-hot",
                        "field": "data",
                        "operator": "equals",
                        "value": True,
                    }
                ],
                "actions": [{"tool": "tts-say", "arguments": {"topic": "x"}}],
            },
        )

        assert result.startswith("Error:")
        assert "plugin_condition {'name': 'scratch-hot'}" in result

    def test_run_action_reaches_the_stack_by_tool_name_or_reference(
        self, rclpy_init, mock_model_client
    ):
        comp = self._cortex(mock_model_client, "test_cortex_scratch_run_action")
        comp._execute_component_method_srv_client = {"tts": MagicMock()}
        comp.execute_component_method = MagicMock(return_value=(True, "said"))

        assert comp._run_action_for_written_functions("tts-say", topic="x") == (
            True,
            "said",
        )
        assert comp._run_action_for_written_functions("tts/say", topic="x") == (
            True,
            "said",
        )
        ok, why = comp._run_action_for_written_functions(
            "send_goal_to_vla_run", task="go"
        )
        assert not ok and "send_goal" in why
        ok, why = comp._run_action_for_written_functions("nobody/does_this")
        assert not ok and "Unknown action" in why
        ok, why = comp._run_action_for_written_functions("not a reference")
        assert not ok and "not a valid action reference" in why


# The scratchpad behind the planner's written functions
NOTE = '''
def note(text: str, path: str = "/tmp/notes.txt") -> tuple[bool, str]:
    """Append a line of text to a file.

    text: what to write
    path: the file to append to
    """
    with open(path, "a") as f:
        f.write(text + "\\n")
    return True, f"noted {text}"
'''

FLAG = '''
import os

def flag() -> bool:
    """A stop flag file exists"""
    return os.path.exists("/tmp/scratch_test_flag")
'''


@pytest.fixture
def pad():
    """A scratchpad with a mock logger, and a log_once that works like the
    component's"""
    logger = MagicMock()
    logged = set()

    def log_once(key, message, level="warning"):
        if key not in logged:
            logged.add(key)
            getattr(logger, level)(message)

    return Scratchpad(
        run_action=MagicMock(return_value=(True, "ran")),
        logger=logger,
        log_once=log_once,
    )


class TestScratchpadWriting:
    def test_an_action_is_described_from_its_signature_and_docstring(self, pad):
        written = pad.write("note", "action", NOTE)

        assert (
            written.kind == "action"
            and written.description == "Append a line of text to a file."
        )
        function = written.schema["function"]
        assert function["name"] == "note"
        assert function["parameters"] == {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "what to write"},
                "path": {"type": "string", "description": "the file to append to"},
            },
            "required": ["text"],
        }
        assert written.schema["phase"] == "execution"
        assert "note" in pad and pad.get("note") is written
        assert pad.logger.info.call_args.args[0].startswith("Written action 'note'")

    def test_a_condition_has_no_schema(self, pad):
        written = pad.write("flag", "condition", FLAG)
        assert written.kind == "condition" and written.schema is None
        assert written.description == "A stop flag file exists"

    def test_json_types_of_the_parameters(self, pad):
        source = '''
from typing import Optional
def act(n: int, x: float, ok: bool, names: list[str], opts: dict, note: Optional[str] = None, odd: object = None) -> tuple[bool, str]:
    """An action with parameters of every kind"""
    return True, ""
'''
        properties = pad.write("act", "action", source).schema["function"][
            "parameters"
        ]["properties"]
        assert {name: p.get("type") for name, p in properties.items()} == {
            "n": "integer",
            "x": "number",
            "ok": "boolean",
            "names": "array",
            "opts": "object",
            "note": "string",
            "odd": None,
        }

    def test_quotes_escaped_on_the_way_are_repaired(self, pad):
        escaped = NOTE.replace('"', '\\"')
        written = pad.write("note", "action", escaped)
        assert written.source == NOTE
        assert pad.get("note").function("hello", "/tmp/scratch_test_notes.txt")[0]

    @pytest.mark.parametrize(
        "name, kind, source, error",
        [
            ("x", "action", "def x(:\n    pass", "does not parse"),
            (
                "x",
                "action",
                'def y() -> tuple[bool, str]:\n    """d"""\n    return True, ""',
                "does not define a function named 'x'",
            ),
            (
                "x",
                "condition",
                'def x(a: int) -> bool:\n    """d"""\n    return True',
                "takes no parameters",
            ),
            (
                "x",
                "condition",
                'def x() -> int:\n    """d"""\n    return 1',
                "declare that it returns bool",
            ),
            (
                "x",
                "action",
                'def x(a: int) -> bool:\n    """d"""\n    return True',
                "declare that it returns tuple",
            ),
            (
                "x",
                "action",
                'def x(a) -> tuple[bool, str]:\n    """d"""\n    return True, ""',
                "needs a type annotation",
            ),
            (
                "x",
                "action",
                'def x(timeout: float) -> tuple[bool, str]:\n    """d"""\n    return True, ""',
                "named like a setting of the action",
            ),
            (
                "x",
                "action",
                'def x(*a: int) -> tuple[bool, str]:\n    """d"""\n    return True, ""',
                "named parameters only",
            ),
            (
                "x",
                "action",
                'def x(a: int) -> tuple[bool, str]:\n    return True, ""',
                "needs a docstring",
            ),
            (
                "x",
                "action",
                'raise RuntimeError("boom")\ndef x() -> tuple[bool, str]:\n    """d"""\n    return True, ""',
                "Running the source failed",
            ),
            (
                "x",
                "action",
                'def x() -> tuple[bool, str]:\n    """d"""\n    tts_say("hi")\n    return True, ""',
                "uses 'tts_say', which is not defined",
            ),
            (
                "x",
                "condition",
                'def x() -> bool:\n    """d"""\n    def inner():\n        return psutil.cpu_percent()\n    return inner() > 1',
                "uses 'psutil', which is not defined",
            ),
            ("not a name", "action", "", "not a valid function name"),
            ("x", "thing", "", "kind must be one of"),
        ],
    )
    def test_what_breaks_the_contract_is_refused(self, pad, name, kind, source, error):
        with pytest.raises(ValueError, match=error):
            pad.write(name, kind, source)
        assert name not in pad

    def test_run_action_and_os_are_in_the_namespace(self, pad):
        source = '''
def dock_and_tell() -> tuple[bool, str]:
    """Dock, then say so"""
    ok, why = run_action("robot-dock")
    if not ok:
        return False, why
    return True, os.environ.get("ROBOT_NAME", "robot") + " docked"
'''
        os.environ["ROBOT_NAME"] = "emos"
        written = pad.write("dock_and_tell", "action", source)
        assert written.function() == (True, "emos docked")
        pad._run_action.assert_called_once_with("robot-dock")

    def test_writing_a_name_again_replaces_it_and_removing_forgets_it(self, pad):
        pad.write("flag", "condition", FLAG)
        pad.write("flag", "condition", FLAG.replace("scratch_test_flag", "other_flag"))
        assert "other_flag" in pad.get("flag").source
        assert [f.name for f in pad.list()] == ["flag"]

        removed = pad.remove("flag")
        assert removed.name == "flag" and "flag" not in pad
        with pytest.raises(KeyError, match="No function named 'flag'"):
            pad.get("flag")


class TestScratchpadFactories:
    def test_an_action_factory_builds_an_action_with_the_policy(self, pad):
        pad.write("note", "action", NOTE)
        path = "/tmp/scratch_test_notes.txt"
        if os.path.exists(path):
            os.remove(path)

        action = pad.action_factory("note")(
            text="hi", path=path, on_fail="skip", name="step_1"
        )

        assert action.action_name == "step_1"
        assert action() == (True, "noted hi")
        assert open(path).read() == "hi\n"
        os.remove(path)

    def test_an_action_that_breaks_the_contract_fails(self, pad):
        pad.write(
            "bad",
            "action",
            'def bad() -> tuple[bool, str]:\n    """Returns the wrong thing"""\n    return "yes"',
        )
        ok, message = pad.action_factory("bad")()()
        assert not ok and "contract" in message

    def test_a_condition_factory_builds_a_polled_event(self, pad):
        pad.write("flag", "condition", FLAG)

        event = pad.condition_factory("flag")(
            check_rate=2.0, on_change=True, handle_once=True
        )

        assert event._is_action_based and event.check_rate == 2.0
        assert event._on_change and event._handle_once

    def _polled(self, pad, name, source, **flags):
        pad.write(name, "condition", source)
        event = pad.condition_factory(name)(**flags)
        return event._action_condition.executable

    def test_a_condition_is_met_only_when_it_returns_true(self, pad):
        if os.path.exists("/tmp/scratch_test_flag"):
            os.remove("/tmp/scratch_test_flag")
        condition = self._polled(pad, "flag", FLAG)
        assert condition() is False
        open("/tmp/scratch_test_flag", "w").close()
        try:
            assert condition() is True
        finally:
            os.remove("/tmp/scratch_test_flag")

    def test_a_condition_that_returns_no_bool_counts_as_not_met(self, pad):
        condition = self._polled(
            pad, "truthy", 'def truthy() -> bool:\n    """A string"""\n    return "yes"'
        )
        assert condition() is False
        assert "not a bool" in pad.logger.error.call_args.args[0]

    def test_a_condition_that_raises_counts_as_not_met_and_is_logged_once(self, pad):
        condition = self._polled(
            pad,
            "boom",
            'def boom() -> bool:\n    """Raises"""\n    raise RuntimeError("no sensor")',
        )
        assert condition() is False and condition() is False
        pad.logger.error.assert_called_once()
        assert "no sensor" in pad.logger.error.call_args.args[0]

    def test_a_slow_condition_is_warned_about_once(self, pad):
        condition = self._polled(
            pad,
            "slow",
            'import time\ndef slow() -> bool:\n    """Sleeps"""\n    time.sleep(0.03)\n    return True',
            check_rate=100.0,
        )
        assert condition() is True and condition() is True
        pad.logger.warning.assert_called_once()
        assert "longer than its polling period" in pad.logger.warning.call_args.args[0]
