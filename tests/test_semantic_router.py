"""Tests for SemanticRouter component — requires rclpy."""

import pytest
from unittest.mock import MagicMock, PropertyMock, patch

from agents.config import SemanticRouterConfig, LLMConfig
from agents.ros import Action, Topic, Route, String, StreamingString
from agents.components.llm import LLM
from agents.components.semantic_router import SemanticRouter, RouterMode
from agents.clients.model_base import ModelClient
from tests.conftest import mock_component_internals


@pytest.fixture
def routes():
    """Create sample routes."""
    return [
        Route(
            routes_to=Topic(name="nav", msg_type="String"),
            samples=["go to", "navigate to", "move to"],
        ),
        Route(
            routes_to=Topic(name="chat", msg_type="String"),
            samples=["hello", "how are you", "tell me a joke"],
        ),
    ]


class TestRouterConstruction:
    def test_vector_mode(self, rclpy_init, mock_db_client, routes):
        router = SemanticRouter(
            inputs=[Topic(name="in", msg_type="String")],
            routes=routes,
            db_client=mock_db_client,
            config=SemanticRouterConfig(router_name="test_router"),
            component_name="test_vector_router",
        )
        assert router.routing_mode == RouterMode.VECTOR

    def test_llm_mode_with_client(self, rclpy_init, routes):
        client = MagicMock(spec=ModelClient)
        type(client).supports_tool_calls = PropertyMock(return_value=True)
        type(client).supports_decisions = PropertyMock(return_value=False)
        type(client).inference_timeout = PropertyMock(return_value=30)
        client.inference.return_value = {"output": "test"}
        client.check_connection.return_value = None
        client.initialize.return_value = None
        client.deinitialize.return_value = None

        router = SemanticRouter(
            inputs=[Topic(name="in", msg_type="String")],
            routes=routes,
            model_client=client,
            component_name="test_llm_router",
        )
        assert router.routing_mode == RouterMode.LLM

    def test_llm_mode_with_local(self, rclpy_init, routes):
        router = SemanticRouter(
            inputs=[Topic(name="in", msg_type="String")],
            routes=routes,
            config=LLMConfig(enable_local_model=True),
            component_name="test_local_router",
        )
        assert router.routing_mode == RouterMode.LLM

    def test_no_client_no_db_no_local_raises(self, rclpy_init, routes):
        with pytest.raises(ValueError):
            SemanticRouter(
                inputs=[Topic(name="in", msg_type="String")],
                routes=routes,
                component_name="test_fail_router",
            )

    def test_agentic_local_mode_deploys_local_model(self, rclpy_init, routes):
        """Regression: agentic routing on the local LLM must deploy the model
        on configure (LLM.custom_on_configure only deploys for type(self) is
        LLM, so the router has to trigger its own deploy)."""
        router = SemanticRouter(
            inputs=[Topic(name="in", msg_type="String")],
            routes=routes,
            config=LLMConfig(enable_local_model=True),
            component_name="test_local_deploy_router",
        )
        mock_component_internals(router)
        router._deploy_local_model = MagicMock()
        with patch.object(LLM, "custom_on_configure"):
            router.custom_on_configure()
        router._deploy_local_model.assert_called_once()

    def test_agentic_client_mode_does_not_deploy_local_model(
        self, rclpy_init, routes, mock_model_client
    ):
        router = SemanticRouter(
            inputs=[Topic(name="in", msg_type="String")],
            routes=routes,
            model_client=mock_model_client,
            component_name="test_client_no_deploy_router",
        )
        mock_component_internals(router)
        router._deploy_local_model = MagicMock()
        with patch.object(LLM, "custom_on_configure"):
            router.custom_on_configure()
        router._deploy_local_model.assert_not_called()

    def test_no_tool_support_raises(self, rclpy_init, routes):
        client = MagicMock(spec=ModelClient)
        type(client).supports_tool_calls = PropertyMock(return_value=False)
        type(client).supports_decisions = PropertyMock(return_value=False)

        with pytest.raises(TypeError):
            SemanticRouter(
                inputs=[Topic(name="in", msg_type="String")],
                routes=routes,
                model_client=client,
                component_name="test_notool_router",
            )


class TestStreamedInput:
    """The text to route arrives on a `StreamingString` topic, whole or in pieces"""

    def test_a_streaming_string_topic_can_be_the_input(
        self, rclpy_init, routes, mock_db_client
    ):
        router = SemanticRouter(
            inputs=[Topic(name="in", msg_type="StreamingString")],
            routes=routes,
            db_client=mock_db_client,
            config=SemanticRouterConfig(router_name="test_router"),
            component_name="test_streamed_input_router",
        )
        assert "in" in router.callbacks

    def test_a_streamed_text_is_routed_once_at_its_end(
        self, rclpy_init, routes, decision_client
    ):
        router = decision_router(decision_client, routes, name="streamed_router")
        topic = Topic(name="in", msg_type="StreamingString")
        callback = topic.msg_type.callback(topic)
        router.trig_callbacks = {"in": callback}

        for text, done in (("Head over to", False), (" the living room", True)):
            callback.callback(StreamingString.convert(text, stream=True, done=done))
            router._execution_step(topic=topic, msg=callback.msg)

        decision_client.inference.assert_called_once()
        router.publishers_dict["nav"].publish.assert_called_once_with(
            "Head over to the living room", turn_id=0, speaker=""
        )

    def test_a_route_can_be_a_streaming_string_topic(self, rclpy_init, mock_db_client):
        chat = Topic(name="chat", msg_type="StreamingString")
        router = SemanticRouter(
            inputs=[Topic(name="in", msg_type="StreamingString")],
            routes=[Route(routes_to=chat, samples=["hello"])],
            db_client=mock_db_client,
            config=SemanticRouterConfig(router_name="test_router"),
            component_name="test_streamed_route_router",
        )
        assert chat in router.out_topics

    def test_the_routed_text_carries_the_turn_and_the_speaker_of_the_text(
        self, rclpy_init, routes, decision_client
    ):
        router = decision_router(decision_client, routes, name="turn_router")
        topic = Topic(name="in", msg_type="StreamingString")
        callback = topic.msg_type.callback(topic)
        router.trig_callbacks = {"in": callback}

        callback.callback(
            StreamingString.convert("Go to the kitchen", turn_id=7, speaker="ana")
        )
        router._execution_step(topic=topic, msg=callback.msg)

        router.publishers_dict["nav"].publish.assert_called_once_with(
            "Go to the kitchen", turn_id=7, speaker="ana"
        )


def decision_answer(choice, confidence):
    return {
        "output": {
            "route": {
                "type": "choice",
                "choice": choice,
                "probabilities": {"nav": 0.5, "chat": 0.5},
                "confidence": confidence,
            }
        }
    }


@pytest.fixture
def decision_client():
    """A mock client serving a decision model"""
    client = MagicMock(spec=ModelClient)
    type(client).supports_decisions = PropertyMock(return_value=True)
    type(client).supports_tool_calls = PropertyMock(return_value=False)
    type(client).inference_timeout = PropertyMock(return_value=30)
    client.inference.return_value = decision_answer("nav", 0.9)
    return client


def decision_router(client, routes, default_route=None, config=None, name="router"):
    """A decision mode router, set up as on configure, with a mocked publisher
    per route and the payload of a trigger"""
    router = SemanticRouter(
        inputs=[Topic(name="in", msg_type="String")],
        routes=routes,
        default_route=default_route,
        model_client=client,
        config=config,
        component_name=name,
    )
    mock_component_internals(router)
    router.publishers_dict = {"nav": MagicMock(), "chat": MagicMock()}
    router._setup_decision_routes(router.routes_dict)
    router._current_payload = "Head over to the living room"
    return router


class TestDecisionMode:
    def test_a_decision_model_routes_in_decision_mode(
        self, rclpy_init, routes, decision_client, mock_db_client
    ):
        router = SemanticRouter(
            inputs=[Topic(name="in", msg_type="String")],
            routes=routes,
            model_client=decision_client,
            db_client=mock_db_client,
            component_name="test_decision_router",
        )
        assert router.routing_mode == RouterMode.DECISION
        assert router.model_client is decision_client and router.db_client is None
        assert router._internal_config.minimum_confidence == 0.3

    def test_falling_back_to_a_local_model_is_refused(
        self, rclpy_init, routes, decision_client
    ):
        router = decision_router(decision_client, routes, name="no_local_model")

        # the action itself, without the check that the component is running
        switched, why = SemanticRouter.fallback_to_local.__wrapped__(router)

        assert not switched
        assert "DECISION mode has no local model" in why
        # the router keeps its model and goes on routing with it
        assert router.model_client is decision_client and router.local_model is None
        router._decision_mode_execution_step()
        router.publishers_dict["nav"].publish.assert_called_once()

    def test_the_routes_are_the_options_of_one_choice(
        self, rclpy_init, routes, decision_client
    ):
        router = decision_router(decision_client, routes)

        router._decision_mode_execution_step()

        sent = decision_client.inference.call_args.args[0]
        assert sent["state"] == "Head over to the living room"
        question = sent["questions"]["route"]
        assert question["type"] == "choice"
        assert question["criteria"] == {
            "nav": "Use this for intents like: 'go to', 'navigate to', 'move to'",
            "chat": "Use this for intents like: 'hello', 'how are you', 'tell me a joke'",
        }

    def test_the_payload_goes_to_the_chosen_route(
        self, rclpy_init, routes, decision_client
    ):
        router = decision_router(decision_client, routes)

        router._decision_mode_execution_step()

        router.publishers_dict["nav"].publish.assert_called_once_with(
            "Head over to the living room", turn_id=0, speaker=""
        )
        router.publishers_dict["chat"].publish.assert_not_called()

    def test_an_unsure_choice_goes_to_the_default_route(
        self, rclpy_init, routes, decision_client
    ):
        decision_client.inference.return_value = decision_answer("nav", 0.1)
        router = decision_router(decision_client, routes, default_route=routes[1])

        router._decision_mode_execution_step()

        router.publishers_dict["chat"].publish.assert_called_once()
        router.publishers_dict["nav"].publish.assert_not_called()

    def test_the_confidence_needed_is_set_in_the_config(
        self, rclpy_init, routes, decision_client
    ):
        decision_client.inference.return_value = decision_answer("nav", 0.1)
        config = SemanticRouterConfig(router_name="r", minimum_confidence=0.05)
        router = decision_router(
            decision_client, routes, default_route=routes[1], config=config
        )

        router._decision_mode_execution_step()

        router.publishers_dict["nav"].publish.assert_called_once()

    def test_without_a_default_route_the_choice_is_taken(
        self, rclpy_init, routes, decision_client
    ):
        decision_client.inference.return_value = decision_answer("nav", 0.1)
        router = decision_router(decision_client, routes)

        router._decision_mode_execution_step()

        router.publishers_dict["nav"].publish.assert_called_once()

    def test_a_failed_inference_uses_the_default_route_or_fails(
        self, rclpy_init, routes, decision_client
    ):
        decision_client.inference.return_value = None
        router = decision_router(decision_client, routes, default_route=routes[1])
        router._decision_mode_execution_step()
        router.publishers_dict["chat"].publish.assert_called_once()

        router = decision_router(decision_client, routes, name="router_no_default")
        router._decision_mode_execution_step()
        router.publishers_dict["nav"].publish.assert_not_called()
        router.health_status.set_fail_algorithm.assert_called()

    def test_warmup_asks_the_route_question(self, rclpy_init, routes, decision_client):
        config = SemanticRouterConfig(router_name="r", warmup=True)
        router = decision_router(decision_client, routes, config=config)
        with patch.object(LLM, "custom_on_configure"):
            router.custom_on_configure()
        sent = decision_client.inference.call_args.args[0]
        assert "route" in sent["questions"]


class TestDescribedRoutes:
    """A route's description is what a decision model or an LLM reads in place
    of its samples. A vector DB matches against the samples"""

    TASK = "The person asks the robot to do something"

    def _routes(self, routes, **samples):
        """The sample routes and a `task` route with a description"""
        task = Topic(name="task", msg_type="String")
        return [*routes, Route(routes_to=task, description=self.TASK, **samples)]

    def test_a_decision_model_reads_the_description(
        self, rclpy_init, routes, decision_client
    ):
        described = self._routes(routes, samples=["switch the lamp on"])
        router = decision_router(decision_client, described, name="described")

        criteria = router._route_question["route"]["criteria"]

        assert criteria["task"] == self.TASK
        assert criteria["chat"].startswith("Use this for intents like: 'hello'")

    def test_an_llm_reads_the_description(self, rclpy_init, routes):
        client = MagicMock(spec=ModelClient)
        type(client).supports_tool_calls = PropertyMock(return_value=True)
        type(client).supports_decisions = PropertyMock(return_value=False)
        type(client).inference_timeout = PropertyMock(return_value=30)
        router = SemanticRouter(
            inputs=[Topic(name="in", msg_type="String")],
            routes=self._routes(routes),
            model_client=client,
            component_name="described_llm_router",
        )
        mock_component_internals(router)

        router._setup_llm_routes(router.routes_dict)

        tools = {
            tool["function"]["name"]: tool["function"]["description"]
            for tool in router._internal_config._tool_descriptions
        }
        assert tools["route_to_task"] == f"Route message to 'task'. {self.TASK}"
        assert "Use this for intents like: 'hello'" in tools["route_to_chat"]

    def test_a_vector_db_needs_samples(self, rclpy_init, routes, mock_db_client):
        with pytest.raises(ValueError, match="A vector DB needs samples"):
            SemanticRouter(
                inputs=[Topic(name="in", msg_type="String")],
                routes=self._routes(routes),
                db_client=mock_db_client,
                config=SemanticRouterConfig(router_name="test_router"),
                component_name="vector_router_with_a_description",
            )

    def test_a_route_to_actions_keeps_its_description(
        self, rclpy_init, routes, decision_client
    ):
        def fetch():
            return True

        route = Route(routes_to=Action(method=fetch), description=self.TASK)
        router = decision_router(decision_client, [*routes, route], name="fetching")

        internal = router.routes_dict["internal_router_event/fetching/fetch"]
        assert internal.description == self.TASK


class TestQuestionRoutes:
    """In decision mode a route can be decided by a yes/no question of its own,
    asked with the choice among the other routes"""

    ASKED = "Is the person telling the robot to stop?"

    def _router(self, client, routes, yes, name="question_router", **stop):
        """A decision mode router with a `stop` route decided by a question,
        and the model's answer to it"""
        stop_route = Route(
            routes_to=Topic(name="stop", msg_type="String"), question=self.ASKED, **stop
        )
        client.inference.return_value = decision_answer("nav", 0.9)
        client.inference.return_value["output"]["stop?"] = {"noul": yes}
        router = decision_router(client, [*routes, stop_route], name=name)
        router.publishers_dict["stop"] = MagicMock()
        return router

    def test_the_question_is_asked_with_the_choice_among_the_other_routes(
        self, rclpy_init, routes, decision_client
    ):
        router = self._router(decision_client, routes, yes=0.1)

        router._decision_mode_execution_step()

        questions = decision_client.inference.call_args.args[0]["questions"]
        assert questions["stop?"] == {"type": "noul", "instructions": self.ASKED}
        assert set(questions["route"]["criteria"]) == {"nav", "chat"}

    def test_a_yes_takes_the_route_whatever_the_choice(
        self, rclpy_init, routes, decision_client
    ):
        router = self._router(decision_client, routes, yes=0.93)

        router._decision_mode_execution_step()

        router.publishers_dict["stop"].publish.assert_called_once_with(
            "Head over to the living room", turn_id=0, speaker=""
        )
        router.publishers_dict["nav"].publish.assert_not_called()

    def test_without_a_yes_the_choice_is_taken(
        self, rclpy_init, routes, decision_client
    ):
        router = self._router(decision_client, routes, yes=0.5)

        router._decision_mode_execution_step()

        router.publishers_dict["nav"].publish.assert_called_once()
        router.publishers_dict["stop"].publish.assert_not_called()

    def test_how_sure_the_yes_must_be_is_set_on_the_route(
        self, rclpy_init, routes, decision_client
    ):
        router = self._router(decision_client, routes, yes=0.5, decision_threshold=0.4)

        router._decision_mode_execution_step()

        router.publishers_dict["stop"].publish.assert_called_once()

    def test_of_several_yeses_the_first_route_in_the_list_is_taken(
        self, rclpy_init, routes, decision_client
    ):
        asked = [
            Route(
                routes_to=Topic(name=name, msg_type="String"),
                question=f"Is the person telling the robot to {name}?",
            )
            for name in ("stop", "wait")
        ]
        decision_client.inference.return_value = decision_answer("nav", 0.9)
        decision_client.inference.return_value["output"].update({
            "stop?": {"noul": 0.85},
            "wait?": {"noul": 0.95},
        })
        router = decision_router(
            decision_client, [*routes, *asked], name="two_questions"
        )
        router.publishers_dict.update(stop=MagicMock(), wait=MagicMock())

        router._decision_mode_execution_step()

        router.publishers_dict["stop"].publish.assert_called_once()
        router.publishers_dict["wait"].publish.assert_not_called()

    def test_with_questions_only_no_choice_is_asked(self, rclpy_init, decision_client):
        router = self._router(decision_client, [], yes=0.93, name="questions_only")

        router._decision_mode_execution_step()

        assert list(decision_client.inference.call_args.args[0]["questions"]) == [
            "stop?"
        ]
        router.publishers_dict["stop"].publish.assert_called_once()

    def test_a_route_to_actions_keeps_its_question(
        self, rclpy_init, routes, decision_client
    ):
        def halt():
            return True

        route = Route(routes_to=Action(method=halt), question=self.ASKED)
        router = decision_router(decision_client, [*routes, route], name="halting")

        assert router.routes_dict["internal_router_event/halting/halt"].question

    def test_a_route_needs_samples_a_description_or_a_question(self):
        with pytest.raises(ValueError, match="samples, a description, or a question"):
            Route(routes_to=Topic(name="stop", msg_type="String"))

    def test_only_a_decision_model_can_route_by_a_question(
        self, rclpy_init, routes, mock_db_client
    ):
        stop_route = Route(
            routes_to=Topic(name="stop", msg_type="String"), question=self.ASKED
        )
        with pytest.raises(ValueError, match="only a decision model answers"):
            SemanticRouter(
                inputs=[Topic(name="in", msg_type="String")],
                routes=[*routes, stop_route],
                db_client=mock_db_client,
                config=SemanticRouterConfig(router_name="test_router"),
                component_name="vector_router_with_a_question",
            )
        client = MagicMock(spec=ModelClient)
        type(client).supports_tool_calls = PropertyMock(return_value=True)
        type(client).supports_decisions = PropertyMock(return_value=False)
        with pytest.raises(ValueError, match="only a decision model answers"):
            SemanticRouter(
                inputs=[Topic(name="in", msg_type="String")],
                routes=[*routes, stop_route],
                model_client=client,
                component_name="llm_router_with_a_question",
            )


class TestInterimRouting:
    """With `interim_routing`, the default, a text marked as not done is routed as
    well, and the text that ends the turn follows it"""

    @pytest.fixture
    def router(self, rclpy_init, decision_client):
        """A decision mode router with a route to a `StreamingString` topic and
        one to a plain topic, hearing a `StreamingString` topic"""
        chat = Topic(name="chat", msg_type="StreamingString")
        routes = [
            Route(routes_to=Topic(name="nav", msg_type="String"), samples=["go to"]),
            Route(routes_to=chat, samples=["hello"]),
        ]
        router = decision_router(
            decision_client,
            routes,
            config=SemanticRouterConfig(router_name="interim"),
            name="interim_router",
        )
        router.publishers_dict["chat"].output_topic = chat
        router.heard = Topic(name="in", msg_type="StreamingString")
        callback = router.heard.msg_type.callback(router.heard)
        router.trig_callbacks = {"in": callback}
        return router

    @staticmethod
    def _hear(router, text, **streaming):
        callback = router.trig_callbacks["in"]
        callback.callback(StreamingString.convert(text, turn_id=7, **streaming))
        router._execution_step(topic=router.heard, msg=callback.msg)

    def test_without_it_an_interim_text_is_not_routed(self, router, decision_client):
        router._internal_config.interim_routing = False
        self._hear(router, "Hello there", done=False)

        decision_client.inference.assert_not_called()
        router.publishers_dict["chat"].publish.assert_not_called()

    def test_an_interim_text_is_sent_on_as_one(self, router, decision_client):
        decision_client.inference.return_value = decision_answer("chat", 0.9)
        self._hear(router, "Hello there", done=False, speaker="ana")

        router.publishers_dict["chat"].publish.assert_called_once_with(
            "Hello there", turn_id=7, speaker="ana", done=False
        )

    def test_an_interim_text_is_not_sent_to_a_plain_topic(self, router):
        self._hear(router, "Go to the kitchen", done=False)

        router.publishers_dict["nav"].publish.assert_not_called()

    def test_the_text_that_ends_the_turn_follows_it_without_being_routed_again(
        self, router, decision_client
    ):
        self._hear(router, "Go to the kitchen", done=False)
        self._hear(router, "Go to the kitchen")

        decision_client.inference.assert_called_once()
        router.publishers_dict["nav"].publish.assert_called_once_with(
            "Go to the kitchen", turn_id=7, speaker=""
        )

    def test_a_turn_that_ends_with_other_words_is_routed_anew(
        self, router, decision_client
    ):
        decision_client.inference.return_value = decision_answer("chat", 0.9)
        self._hear(router, "Hello", done=False)
        decision_client.inference.return_value = decision_answer("nav", 0.9)
        self._hear(router, "Hello, go to the kitchen")

        assert decision_client.inference.call_count == 2
        router.publishers_dict["nav"].publish.assert_called_once_with(
            "Hello, go to the kitchen", turn_id=7, speaker=""
        )

    def test_a_plain_string_is_routed_as_a_whole_text(self, router, decision_client):
        """A `String` has no mark for a text that is not done, so the setting
        only acts on a `StreamingString` input"""
        decision_client.inference.return_value = decision_answer("nav", 0.9)
        heard = Topic(name="in", msg_type="String")
        callback = heard.msg_type.callback(heard)
        router.trig_callbacks = {"in": callback}
        callback.callback(String.convert("Go to the kitchen"))
        router._execution_step(topic=heard, msg=callback.msg)

        router.publishers_dict["nav"].publish.assert_called_once_with(
            "Go to the kitchen", turn_id=0, speaker=""
        )

    def test_a_text_still_being_streamed_is_not_routed(self, router, decision_client):
        self._hear(router, "Head over to", stream=True, done=False)

        decision_client.inference.assert_not_called()

    def test_an_llm_does_not_route_an_interim_text(self, rclpy_init, routes):
        """The setting is not one of an LLM's config"""
        client = MagicMock(spec=ModelClient)
        type(client).supports_tool_calls = PropertyMock(return_value=True)
        type(client).supports_decisions = PropertyMock(return_value=False)
        type(client).inference_timeout = PropertyMock(return_value=30)
        router = SemanticRouter(
            inputs=[Topic(name="in", msg_type="StreamingString")],
            routes=routes,
            model_client=client,
            component_name="llm_interim_router",
        )
        router.heard = Topic(name="in", msg_type="StreamingString")
        router.trig_callbacks = {"in": router.heard.msg_type.callback(router.heard)}

        self._hear(router, "Hello there", done=False)

        client.inference.assert_not_called()
