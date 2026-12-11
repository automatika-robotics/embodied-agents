import json
from enum import Enum
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union, cast

from ..clients.db_base import DBClient
from ..clients.model_base import ModelClient
from ..config import LLMConfig, SemanticRouterConfig
from ..ros import Action, Event, Route, StreamingString, String, Topic, get_logger
from ..utils import validate_func_args
from .llm import LLM


class RouterMode(Enum):
    """
    Enum representing the operational modes of the SemanticRouter.
    Modes:
    - LLM: Agentic mode using LLM for intent analysis and routing
    - VECTOR: Vector mode using embeddings and vector database for routing
    - DECISION: Decision mode using a decision model to choose the route
    """

    LLM = "LLM"
    VECTOR = "VECTOR"
    DECISION = "DECISION"


class SemanticRouter(LLM):
    """
    A unified component that routes semantic information from input topics to output topics.

    This component can operate in three modes:
    1. **Vector Mode (Standard):** Uses a vector database to route inputs based on embedding similarity to route samples.
    2. **LLM Mode (Agentic):** Uses an LLM to intelligently analyze intent and route inputs via function calling.
    3. **Decision Mode:** Uses a decision model to choose the route in one forward pass, without generating text. The model reads the intent of the input, as an LLM does, and gives a confidence for its choice, which works as the distance threshold does in vector mode. In this mode a route can also be given a yes/no `question` of its own instead of samples. It is asked in the same forward pass, and on a yes the input only goes to that route.

    The mode is determined automatically based on the client provided (`db_client` vs `model_client`, and for a `model_client`, whether its model is an LLM or a decision model).

    A route is described to an LLM or a decision model by its `description` when it has one, and by its samples otherwise. A vector database always matches against the samples.

    :param inputs:
        A list of input text topics that this component will subscribe to.
    :type inputs: list[Topic]
    :param routes:
        A list of pre-defined routes that publish incoming input to the routed output topics.
    :type routes: list[Route]
    :param default_route:
        An optional route that specifies the default behavior when no specific route matches.
        In Vector Mode, this is used based on distance threshold.
        In LLM Mode, this is used if the model fails to select a route.
        In Decision Mode, this is used when the confidence of the model's choice is below `minimum_confidence`.
    :type default_route: Optional[Route]
    :param config:
        The configuration object. accepts `SemanticRouterConfig` (for vector and decision mode parameters)
        or `LLMConfig` (if specific LLM settings are needed). Defaults to SemanticRouterConfig.
    :type config: Union[SemanticRouterConfig, LLMConfig]
    :param db_client:
        (Vector Mode) A database client used to store and retrieve routing information.
    :type db_client: Optional[DBClient]
    :param model_client:
        (LLM Mode) A model client used for intelligent intent analysis and tool calling.
        (Decision Mode) A model client with a decision model: GenericHTTPClient with a GenericDecisionModel, or OllamaClient with a decision model tag.
    :type model_client: Optional[ModelClient]
    :param component_name:
        The name of this Semantic Router component (default: "router_component").
    :type component_name: str
    :param kwargs:
        Additional keyword arguments.

    Example usage (Vector Mode):
    ```python
    # ... define topics and routes ...
    config = SemanticRouterConfig(router_name="my_vector_router")
    db_client = HTTPDBClient(db=ChromaDB(host='localhost', port=8080))

    router = SemanticRouter(
        inputs=[input_text],
        routes=[route1, route2],
        db_client=db_client,
        config=config,
        component_name="router"
    )
    ```

    Example usage (LLM Mode):
    ```python
    # ... define topics and routes ...
    model_client = OllamaClient(model_name="llama3", checkpoint=llama3.1:latest,
                                init_params={"temperature": 0.0})

    router = SemanticRouter(
        inputs=[input_text],
        routes=[route1, route2],
        model_client=model_client,
        component_name="smart_router"
    )
    ```

    Example usage (Decision Mode):
    ```python
    # ... define topics and routes ...
    model_client = GenericHTTPClient(GenericDecisionModel(name="lev", checkpoint="lev"), port=8090)

    # A route decided by a question of its own, here to actions of other components
    stop_route = Route(
        routes_to=[Action(method=cortex.cancel_main_goal), Action(method=tts.stop_playback)],
        question="Is the person telling the robot to stop?",
    )

    router = SemanticRouter(
        inputs=[input_text],
        routes=[route1, route2, stop_route],
        default_route=route1,
        model_client=model_client,
        config=SemanticRouterConfig(router_name="my_decision_router", minimum_confidence=0.3),
        component_name="decision_router"
    )
    ```
    """

    @validate_func_args
    def __init__(
        self,
        *,
        inputs: List[Topic],
        routes: List[Route],
        config: Optional[Union[SemanticRouterConfig, LLMConfig]] = None,
        db_client: Optional[DBClient] = None,
        model_client: Optional[ModelClient] = None,
        default_route: Optional[Route] = None,
        component_name: str,
        **kwargs,
    ):
        self.allowed_inputs = {"Required": [[String, StreamingString]]}
        self.allowed_outputs = {"Required": [[String, StreamingString]]}

        # Prepare output topics
        self.routes_dict: Dict[str, Route] = {}
        self._action_routes: Dict[Event, Union[Action, List[Action]]] = {}
        topic_routes: List[Topic] = self._config_routes(
            inputs,
            routes,
            component_name,
            by_decision=bool(model_client and model_client.supports_decisions),
            by_vectors=bool(db_client and not model_client),
        )

        # validate outputs, inputs will be validated in parent
        self._validate_topics(topic_routes, self.allowed_outputs, "Outputs")

        # Determine operation mode
        if model_client:
            if db_client:
                get_logger(component_name).warning(
                    "You have provided a model client to the SemanticRouter, the db client will be ignored and the model would be used for routing decisions."
                )
            if model_client.supports_decisions:
                self.routing_mode = RouterMode.DECISION
                component_config: Union[SemanticRouterConfig, LLMConfig] = (
                    config
                    if isinstance(config, SemanticRouterConfig)
                    else SemanticRouterConfig(router_name="default_router")
                )
            elif not model_client.supports_tool_calls:
                raise TypeError(
                    f"The provided model client ({model_client.__class__.__name__}) does not support tool calling, "
                    "which is required for Agentic Routing."
                )
            else:
                self.routing_mode = RouterMode.LLM
                # If config is missing or is the wrong type, create a strict LLMConfig
                if isinstance(config, LLMConfig):
                    # enforce certain options for routing for routing logic
                    component_config = config
                    component_config.stream = False
                    component_config.enable_rag = False
                    component_config.chat_history = False
                    component_config.strip_think_tokens = True
                else:
                    component_config = LLMConfig(
                        stream=False,
                        enable_rag=False,
                        chat_history=False,
                        strip_think_tokens=True,
                    )
        elif db_client:
            self.routing_mode = RouterMode.VECTOR
            component_config = (
                config
                if isinstance(config, SemanticRouterConfig)
                else SemanticRouterConfig(router_name="default_router")
            )
        elif isinstance(config, LLMConfig) and config.enable_local_model:
            self.routing_mode = RouterMode.LLM
            component_config = config
            component_config.stream = False
            component_config.enable_rag = False
            component_config.chat_history = False
            component_config.strip_think_tokens = True
        else:
            raise ValueError(
                "A semantic router must be initiated with a DB Client (vector mode), a model client with an LLM model or an LLMConfig with enable_local_model=True (agentic mode), or a model client with a decision model (decision mode)."
            )

        # Create the parent, db client would be created in the parent
        super().__init__(
            inputs=inputs,
            outputs=topic_routes,
            config=component_config
            if isinstance(component_config, LLMConfig)
            else None,
            model_client=model_client
            if self.routing_mode is not RouterMode.VECTOR
            else None,
            db_client=db_client if self.routing_mode is RouterMode.VECTOR else None,
            trigger=inputs,
            component_name=component_name,
            **kwargs,
        )

        # After super init we add any event/action pairs to component
        for e, a in self._action_routes.items():
            self._add_event_action_pair(e, a)

        # We keep an internal config as self.config is being used in LLM
        self._internal_config = (
            self.config if isinstance(component_config, LLMConfig) else component_config
        )

        # Setup default route
        if default_route:
            self._internal_config._default_route = self._get_route_name(
                default_route.routes_to
            )

            # Check if the calculated name exists in our processed routes
            if self._internal_config._default_route not in self.routes_dict:
                raise ValueError(
                    f"Default route '{self._internal_config._default_route}' must be one of the specified routes."
                )

        self.default_route = self._internal_config._default_route

        # Initialize internal state
        self._current_payload: Optional[str] = None
        self._speaker = ""  # who spoke the text being routed, if known
        self._done = True  # whether the text being routed ends its turn
        # the last interim text routed and where it went (turn, text, routes)
        self._interim = (0, "", [])
        self._route_funcs: Dict[str, Callable] = {}

    def _get_route_name(
        self, entity: Union[Topic, Action, List[Topic], List[Action]]
    ) -> str:
        """Helper to generate a unique string name for a route destination."""
        if isinstance(entity, list):
            # Sort to ensure consistent naming regardless of list order
            # Recursive call is safe because we don't support mixed lists or nested lists
            names = sorted([self._get_route_name(e) for e in entity])
            return "_and_".join(names)
        elif isinstance(entity, Topic):
            return entity.name
        elif isinstance(entity, Action):
            return entity.action_name
        raise ValueError(f"Unsupported route entity type: {type(entity)}")

    def _config_routes(
        self,
        inputs: List[Topic],
        routes: List[Route],
        component_name: str,
        by_decision: bool,
        by_vectors: bool,
    ) -> List[Topic]:
        """Configure routes

        :param by_decision: Whether a decision model routes
        :param by_vectors: Whether a vector DB routes
        """
        route_topics = []

        for route in routes:
            route_name = self._get_route_name(route.routes_to)

            # Check for duplicate names
            if route_name in self.routes_dict:
                raise ValueError(
                    f"Duplicate route detected: '{route_name}'. Routes must have unique destination names."
                )

            # NOTE: A vector DB needs samples, an LLM reads samples or description
            # and only a decision model can answer a route's question
            if not (
                route.samples or (route.description and not by_vectors) or by_decision
            ):
                raise ValueError(
                    f"Route '{route_name}' has nothing this router can route by. A vector DB needs samples, an LLM samples or a description, and only a decision model answers a question."
                )

            # Determine the type of the route target (Topic/List[Topic] OR Action/List[Action])
            targets = (
                route.routes_to
                if isinstance(route.routes_to, list)
                else [route.routes_to]
            )

            # Identify if this is a Topic route or an Action route based on the first element
            is_action_route = isinstance(targets[0], Action)

            # Sanity check for mixed types, should not be needed with attrs type check
            if any(isinstance(t, Action) != is_action_route for t in targets):
                raise ValueError(f"Route '{route_name}' cannot mix Topics and Actions.")

            if is_action_route:
                # Create event topic for action route and add to list
                # augment action name to make it clear it's an internal topic
                event_topic = Topic(
                    name=f"internal_router_event/{component_name}/{route_name}",
                    msg_type="String",
                )
                # Add new event topic to list which will be sent to create publishers
                route_topics.append(event_topic)

                # Create a new route based on the new topic
                new_route = Route(
                    routes_to=event_topic,
                    samples=route.samples,
                    description=route.description,
                    question=route.question,
                    decision_threshold=route.decision_threshold,
                )
                self.routes_dict[event_topic.name] = (
                    new_route  # use the event topic name
                )

                # Create an OnAny event
                event = Event(event_topic)

                # Cast to actions to remove any type confusion
                action_targets = cast(List[Action], targets)

                # Replace any query topic inputs with event topic inputs for ALL actions
                # This is necessary to reduce the delay for event triggering
                for action in action_targets:
                    for input in inputs:
                        action.replace_input_topic(input, event_topic)

                # Keep event action/list(action) pair to be added to component later
                # Cast route.routes_to because the dict expects Action | List[Action]
                self._action_routes[event] = cast(
                    Union[Action, List[Action]], route.routes_to
                )
            else:
                for topic in targets:
                    # Add topic(s) to list which will be sent to create publishers
                    route_topics.append(topic)

                self.routes_dict[route_name] = route

        return route_topics

    def _deploy_local_model(self):
        """Deploy the local LLM, which only a router that routes with an LLM
        can route with"""
        if self.routing_mode is not RouterMode.LLM:
            raise RuntimeError(
                f"a router in {self.routing_mode.value} mode has no local model "
                "to route with"
            )
        super()._deploy_local_model()

    def custom_on_configure(self):
        self.get_logger().debug(f"Current Status: {self.health_status.value}")

        # initialize routes
        if self.routing_mode is RouterMode.LLM:
            self.get_logger().info("SemanticRouter starting in LLM (Agentic) Mode.")
            self._setup_llm_routes(self.routes_dict)
            # deploy local LLM when routing agentically without a model client
            if not self.model_client and self.config.enable_local_model:
                self._deploy_local_model()
        elif self.routing_mode is RouterMode.DECISION:
            self.get_logger().info("SemanticRouter starting in DECISION Mode.")
            self._setup_decision_routes(self.routes_dict)
        else:
            self.get_logger().info(
                "SemanticRouter starting in VECTOR (Embedding) Mode."
            )
            self._initialize_vector_routes()

        # NOTE: It is important to call super config AFTER setting routes as tools
        # in case of agentic routing so that system prompt is set correctly
        super().custom_on_configure()

        # Warmp up seperately for decision models
        if self.routing_mode is RouterMode.DECISION and self._internal_config.warmup:
            self._warmup()

    def custom_on_deactivate(self):
        """Deactivate component."""
        super().custom_on_deactivate()

    # =========================================================================
    # LOCKED METHODS (Public API Restrictions)
    # =========================================================================

    def set_component_prompt(self, template: Union[str, Path]) -> None:
        """
        LOCKED: The SemanticRouter does not use component prompts.
        """
        raise NotImplementedError(
            "SemanticRouter does not support custom component prompts. "
            "Routing is determined strictly by the input topic content and Route definitions."
        )

    def set_topic_prompt(self, input_topic: Topic, template: Union[str, Path]) -> None:
        """
        LOCKED: Input topics are routed as-is.
        """
        raise NotImplementedError(
            "SemanticRouter does not support topic-level prompts. "
            "Raw input is required for accurate semantic comparison."
        )

    def register_tool(
        self, tool, tool_description, send_tool_response_to_model=False
    ) -> None:
        """
        LOCKED: Tools are automatically generated from 'Route' objects.
        """
        raise NotImplementedError(
            "You cannot manually register tools with the SemanticRouter. "
            "Please provide 'Route' objects in the constructor, which are automatically converted to tools."
        )

    def add_documents(self, ids, metadatas, documents) -> None:
        """
        LOCKED: Document storage is managed via Route samples.
        """
        raise NotImplementedError(
            "Do not add documents manually. The router manages its own vector store "
            "based on the 'samples' provided in your Route objects."
        )

    def _publish_to_route(self, route_name: str, payload: Optional[str]):
        """Helper to publish payload to all topics associated with a route name."""
        route = self.routes_dict.get(route_name)
        if not route:
            self.get_logger().error(
                f"Attempted to publish to unknown route: {route_name}"
            )
            return

        # Record the route an interim text took
        if not self._done and route_name not in self._interim[2]:
            self._interim[2].append(route_name)

        # route.routes_to here is guaranteed to be Topic or List[Topic]
        # because _config_routes converts Actions to Event Topics.
        targets = (
            route.routes_to if isinstance(route.routes_to, list) else [route.routes_to]
        )

        for target in targets:
            # We strictly expect Topics here (either external or internal event topics)
            publisher = self.publishers_dict[target.name]
            if self._done:
                publisher.publish(payload, turn_id=self._turn, speaker=self._speaker)
            # An interim text only goes to StreamingString topics
            elif publisher.output_topic.msg_type is StreamingString:
                publisher.publish(
                    payload, turn_id=self._turn, speaker=self._speaker, done=False
                )

    def _initialize_vector_routes(self):
        """(VECTOR MODE) Create routes by saving route samples in the database."""
        self.get_logger().info("Initializing all routes in VECTOR MODE")
        for idx, (name, route) in enumerate(self.routes_dict.items()):
            route_to_add = {
                "collection_name": self._internal_config.router_name,  # type: ignore
                "distance_func": self._internal_config.distance_func,
                "documents": route.samples,
                "metadatas": [{"route_name": name} for _ in range(len(route.samples))],
                "ids": [f"{name}.{i}" for i in range(len(route.samples))],
            }
            # reset collection on the addition of first route if it exists
            if idx == 0:
                route_to_add["reset_collection"] = True

            self.db_client.add(route_to_add)

    def _setup_llm_routes(self, routes: Dict[str, Route]):
        """(LLM MODE) Configure LLM as the router."""
        self.get_logger().info("Initializing all routes in LLM (Agentic) MODE")
        # If a system prompt has been set by the user, keep it
        if self._internal_config._system_prompt:  # type: ignore
            return

        # Define a strict system prompt
        system_prompt = (
            "You are a strict semantic routing agent. You will receive input text. "
            "Analyze the intent and call the specific tool that matches that intent. "
            "Do not respond with text. Only call functions."
        )

        # Set it in the config
        self._internal_config._system_prompt = system_prompt

        for name, route in routes.items():
            self._register_route_tool(name, route)

    def _register_route_tool(self, route_name: str, route: Route):
        """Creates a tool and registers it via the parent class."""

        # Tool: Publish the buffered payload
        def route_action():
            if self._current_payload:
                self._publish_to_route(route_name, self._current_payload)

        # Tool Description: Use the description of the Route object, or its samples
        samples_str = ", ".join(f"'{s}'" for s in route.samples)
        description = {
            "type": "function",
            "function": {
                "name": f"route_to_{route_name}",
                "description": f"Route message to '{route_name}'. "
                + (route.description or f"Use this for intents like: {samples_str}"),
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }

        # Register tool
        self._route_funcs[description["function"]["name"]] = route_action
        self._internal_config._tool_descriptions.append(description)  # type: ignore

    def _setup_decision_routes(self, routes: Dict[str, Route]):
        """(DECISION MODE) Make the routes the options of one choice question,
        each described by its description or its samples. A route with a
        question of its own is not an option. Its question is asked in parallel"""
        self.get_logger().info("Initializing all routes in DECISION MODE")
        self._route_question: Dict[str, Dict] = {
            f"{name}?": {"type": "noul", "instructions": route.question}
            for name, route in routes.items()
            if route.question
        }
        # Prefer description to samples, only use them when description not there
        criteria = {
            name: route.description
            or "Use this for intents like: "
            + ", ".join(f"'{s}'" for s in route.samples)
            for name, route in routes.items()
            if not route.question
        }
        if criteria:
            self._route_question["route"] = {
                "type": "choice",
                "instructions": "Which route should handle this input?",
                "criteria": criteria,
            }

    def _vector_mode_execution_step(self):
        """Vector mode execution"""
        self.get_logger().debug("Executing VECTOR mode routing step")
        # get route
        db_input = {
            "collection_name": self._internal_config.router_name,  # type: ignore
            "query": self._current_payload,
            "n_results": 1,
        }
        result = self.db_client.query(db_input) if self.db_client else None

        # TODO: Add treatment of multiple results by using an averaging function
        if result:
            distance = result["output"]["distances"][0][0]

            # if default route is specified and distance is less than min
            # threshold, redirect to default route
            route_name = (
                self.default_route
                if self.default_route
                and distance > self._internal_config.maximum_distance  # type: ignore
                else result["output"]["metadatas"][0][0]["route_name"]
            )

            self.get_logger().debug(f"Routing payload to: {route_name}")

            # Publish to route
            self._publish_to_route(route_name, self._current_payload)

        else:
            self.health_status.set_fail_algorithm()

    def _llm_mode_execution_step(self, **kwargs):
        """LLM Mode Execution"""
        self.get_logger().debug("Executing LLM mode routing step")

        # Create inference input
        inference_input = self._create_input(**kwargs)

        if not inference_input:
            self.get_logger().warning("Input creation failed, skipping inference")
            return

        # Call inference
        result = self._call_inference(inference_input)

        # Response must return tool calls
        routed = False
        tool_calls = result.get("tool_calls", []) if result else []

        if tool_calls:
            for tool in tool_calls:
                fn_name = tool["function"]["name"]
                # Retrieve routing function
                if func := self._route_funcs.get(fn_name):
                    self.get_logger().debug(f"Routing payload to: {fn_name}")
                    func()
                    routed = True

        # Fallback to default route
        if not routed:
            self.get_logger().info("LLM did not trigger any route.")
            if self.default_route:
                self.get_logger().info(f"Using default route: {self.default_route}")
                self._publish_to_route(self.default_route, self._current_payload)
            else:
                self.health_status.set_fail_algorithm()

    def _decision_mode_execution_step(self):
        """Decision mode execution"""
        self.get_logger().debug("Executing DECISION mode routing step")
        result = self._call_inference({
            "state": self._current_payload,
            "questions": self._route_question,
        })
        output = result["output"] if result else {}
        answer = output.get("route")
        # A yes to a route's own question takes the route, whatever the choice
        asked = next(
            (
                name
                for name, route in self.routes_dict.items()
                if route.question
                and output
                and output[f"{name}?"]["noul"] >= route.decision_threshold
            ),
            None,
        )

        # apply confidence threshold with default route
        confident = (
            answer and answer["confidence"] >= self._internal_config.minimum_confidence  # type: ignore
        )
        # If the question route was answered then it takes precedence (in order)
        if asked:
            route_name = asked
        elif answer and (confident or not self.default_route):
            route_name = answer["choice"]
        elif self.default_route:
            self.get_logger().info(f"Using default route: {self.default_route}")
            route_name = self.default_route
        else:
            self.health_status.set_fail_algorithm()
            return

        self.get_logger().debug(f"Routing payload to: {route_name}")
        self._publish_to_route(route_name, self._current_payload)

    def _warmup(self):
        """Warm up and stat check"""
        if self.routing_mode is not RouterMode.DECISION:
            return super()._warmup()
        if self.model_client:
            self.model_client.inference({
                "state": "Hello robot.",
                "questions": self._route_question,
            })

    def _execution_step(self, **kwargs):
        """Execution step for Semantic Router component.
        :param kwargs:
        """
        trigger = kwargs.get("topic")
        if not trigger:
            return

        # Do not process text that is still being streamed. An interim text of
        # a turn is routed when `interim_routing` is enabled.
        msg = kwargs.get("msg")
        done = getattr(msg, "done", True)
        if not done and (
            getattr(msg, "stream", False)
            # interim routing is not applicable to llm routers
            or not getattr(self._internal_config, "interim_routing", False)
        ):
            return
        self._done = done
        self._turn = getattr(msg, "turn_id", 0)
        self._speaker = getattr(msg, "speaker", "")

        self.get_logger().debug(f"Received trigger on {trigger.name}")
        self._current_payload = self.trig_callbacks[trigger.name].get_output(whole=True)

        if not self._current_payload:
            return

        # Send same turn texts to the same route without rerouting
        routed = (self._turn, self._current_payload) == self._interim[:2]
        if routed and self._interim[2]:
            for route_name in self._interim[2]:
                self._publish_to_route(route_name, self._current_payload)
            return
        self._interim = (
            (self._turn, self._current_payload, []) if not done else (0, "", [])
        )

        self.get_logger().debug(f"Routing payload: {self._current_payload}")

        # VECTOR MODE Processing
        if self.routing_mode is RouterMode.VECTOR:
            self._vector_mode_execution_step()

        # LLM MODE
        elif self.routing_mode is RouterMode.LLM:
            self._llm_mode_execution_step(**kwargs)

        # DECISION MODE
        elif self.routing_mode is RouterMode.DECISION:
            self._decision_mode_execution_step()

    def _update_cmd_args_list(self):
        """
        Update launch command arguments
        """
        self.config = self._internal_config  # type: ignore
        super()._update_cmd_args_list()

        self.launch_cmd_args = [
            "--routes",
            self._get_routes_json(),
        ]

    def _get_routes_json(self) -> Union[str, bytes, bytearray]:
        """
        Serialize component routes to json.

        If a route destination is a Topic, it is serialized normally.

        :return: Serialized inputs
        :rtype:  str | bytes | bytearray
        """
        if not hasattr(self, "routes_dict"):
            return "[]"
        return json.dumps([route.to_json() for route in self.routes_dict.values()])
