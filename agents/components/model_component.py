from abc import abstractmethod
import inspect
import itertools
import json
import queue
import threading
from typing import (
    Any,
    Optional,
    Sequence,
    Union,
    List,
    Dict,
    Tuple,
    Type,
    Mapping,
    MutableMapping,
)
import msgpack
import numpy as np

from ..clients.model_base import ModelClient
from ..clients.roboml import RoboMLWSClient
from ..config import ModelComponentConfig
from ..ros import (
    ActionReturnType,
    ExecuteMethod,
    ServiceClientHandler,
    FixedInput,
    ModelCall,
    Topic,
    SupportedType,
    MutuallyExclusiveCallbackGroup,
    Event,
    component_action,
    component_fallback,
)
from ..utils import get_stamp
from .component_base import Component

# Python3.8 compatible NoneType
NoneType = type(None)


class ModelComponent(Component):
    """ModelComponent."""

    def __init__(
        self,
        inputs: Optional[Sequence[Union[Topic, FixedInput]]] = None,
        outputs: Optional[Sequence[Topic]] = None,
        model_client: Optional[ModelClient] = None,
        config: Optional[ModelComponentConfig] = None,
        trigger: Union[Topic, List[Topic], float, Event, NoneType] = 1.0,
        component_name: str = "model_component",
        **kwargs,
    ):
        # setup model client/local model
        self.model_client = model_client if model_client else None
        self.local_model = None

        # Service clients for calling the actions of other components
        self._component_clients: Dict[str, ServiceClientHandler] = {}

        self.handled_outputs: List[Type[SupportedType]]

        if not config:
            self.config = ModelComponentConfig()

        # Initialize Component
        super().__init__(
            inputs,
            outputs,
            config,
            trigger,
            component_name,
            **kwargs,
        )

        self._additional_model_clients: Optional[Dict[str, ModelClient]] = None

        # For publishing model calls when a recipe records the component
        self._calls_publisher = None
        self._call_ids = itertools.count(1)
        self._streamed_call = 0  # call whose answer is still being streamed
        # The topic and msg of each image, sound or video of the next call
        self._call_inputs: List[Tuple[str, Any]] = []

    @property
    def model_calls_topic(self) -> Topic:
        """Get the topic of the model calls

        :rtype: Topic
        """
        return Topic(name=f"{self.node_name}/model_calls", msg_type="ModelCall")

    @property
    def recording_topics(self) -> List[Topic]:
        """Get the topics a recording of the component adds to its inputs and outputs

        :rtype: List[Topic]
        """
        return [self.model_calls_topic]

    @property
    def additional_model_clients(self) -> Optional[Dict[str, ModelClient]]:
        """
        Get the dictionary of additional model clients registered to this component.

        :return: A dictionary mapping client names (str) to ModelClient instances, or None if not set.
        :rtype: Optional[Dict[str, ModelClient]]
        """
        return self._additional_model_clients

    @additional_model_clients.setter
    def additional_model_clients(self, value: Dict[str, ModelClient]) -> None:
        """
        Set additional model clients for the component.

        This property allows you to dynamically configure secondary or fallback model clients.
        These clients can be swapped in at runtime using :meth:`change_model_client`, enabling
        robustness strategies (e.g., falling back to a local model when a cloud model fails)
        or adaptive intelligence (switching models based on task complexity).

        :param value: A dictionary where keys are unique identifiers (names) for the clients and
                      values are the initialized :class:`~agents.clients.model_base.ModelClient` instances.
        :type value: Dict[str, ModelClient]

        :Example:

        ```python
            # Primary client (Cloud)
            primary_model = TransformersLLM(name="gpt4", checkpoint="gpt-4")
            primary_client = GenericHTTPClient(model=primary_model)

            # Backup client (Local)
            backup_model = OllamaModel(name="llama_local", checkpoint="llama3:8b")
            backup_client = OllamaClient(model=backup_model)

            # Initialize component with primary
            brain = LLM(..., model_client=primary_client)

            # Register backup
            brain.additional_model_clients = {"local_backup": backup_client}
        ```
        """
        self._additional_model_clients = value

    @component_fallback(
        description={
            "type": "function",
            "function": {
                "name": "fallback_to_local",
                "description": "Switch from the remote model client to the built-in local model for inference.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }
    )
    def fallback_to_local(self) -> ActionReturnType:
        """Switch from remote model_client to the built-in local model at runtime.

        The local model is deployed on first call (lazy initialization) to avoid
        consuming GPU memory until actually needed. If ``enable_local_model`` is
        not already set in config, it is enabled automatically.

        This is commonly used as a target for Actions in the Event system.

        :return: Whether the switch happened, with a confirmation message or
            why the local model could not be deployed.
        :rtype: ActionReturnType

        :Example:

        ```python

            from agents.ros import Action

            # Define an action to switch to the 'local model' available in each component
            switch_to_local = Action(
                method=brain.fallback_to_local,
            )

            # Trigger this action if the component fails (e.g. internet outage)
            brain.on_component_fail(action=switch_to_local, max_retries=3)
        ```
        """
        # Auto-enable local model in config if not already set
        if hasattr(self.config, "enable_local_model"):
            self.config.enable_local_model = True

        # Deploy local model if not already loaded
        try:
            self._deploy_local_model()
        except Exception as e:
            return False, f"Failed to deploy local model: {e}"

        # Deinitialize remote client
        if self.model_client:
            try:
                self.model_client.deinitialize()
            except Exception as e:
                self.get_logger().warning(f"Error deinitializing model client: {e}")
            self.model_client = None

        self.get_logger().info("Switched to local model for inference.")
        return (
            True,
            f"Component '{self.node_name}' switched to local model for inference.",
        )

    @component_action(
        description={
            "type": "function",
            "function": {
                "name": "change_model_client",
                "description": "Hot-swap the active model client with one from the registered additional clients.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "model_client_name": {
                            "type": "string",
                            "description": "Key of the desired client in additional_model_clients.",
                        },
                    },
                    "required": ["model_client_name"],
                },
            },
        }
    )
    def change_model_client(self, model_client_name: str) -> ActionReturnType:
        """
        Hot-swap the active model client at runtime.

        This method replaces the component's current ``model_client`` with one from the
        registered ``additional_model_clients``. It handles the safe de-initialization of the
        old client and initialization of the new one.

        This is commonly used as a target for Actions in the Event system.

        :param model_client_name: The key corresponding to the desired client in ``additional_model_clients``.
        :type model_client_name: str
        :return: Whether the swap happened, with a confirmation message or why
            not: no additional clients are registered, the requested client
            name is not found, or its initialization failed.
        :rtype: ActionReturnType

        :Example:

        ```python

            from agents.ros import Action

            # Define an action to switch to the 'remote_backup' client defined previously
            switch_to_backup = Action(
                method=brain.change_model_client,
                args=("remote_backup",)
            )

            # Trigger this action if the component fails (e.g. server down)
            brain.on_component_fail(action=switch_to_backup, max_retries=3)
        ```
        """
        if not self._additional_model_clients:
            return False, (
                "Cannot change model client as the component was not given any "
                "additional model clients at init."
            )
        new_client = self._additional_model_clients.get(model_client_name, None)
        if not new_client:
            return False, (
                f"No additional client named '{model_client_name}' is available. "
                f"Available clients: {list(self._additional_model_clients.keys())}"
            )

        self.get_logger().info(f"Changing model client to {model_client_name}")

        try:
            # Deinitialize any existing client
            if self.model_client:
                self.model_client.deinitialize()

            # Set the new client
            self.model_client = new_client
            self.model_client.initialize()  # initialize the new client
        except Exception as e:
            return (
                False,
                f"Error initializing new model client '{model_client_name}': {e}",
            )

        return True, (
            f"Component '{self.node_name}' switched to model client "
            f"'{model_client_name}'."
        )

    def inspect_component(self) -> str:
        """Return component info including additional model clients."""
        result = super().inspect_component()
        if self._additional_model_clients:
            result += (
                f"\nAdditional model clients: "
                f"{list(self._additional_model_clients.keys())}"
            )
        return result

    def custom_on_configure(self):
        """
        Create model client if provided and initialize model.
        """
        super().custom_on_configure()

        self.get_logger().debug(f"Current Status: {self.health_status.value}")

        # validate output topics if handled_outputs exist
        self.get_logger().info("Validating Model Component Output Topics")
        self._validate_output_topics()

        # get inference params
        self.inference_params = self.config.get_inference_params()

        # Publish the model calls when a recipe records the component
        if self.config._recorded:
            topic = self.model_calls_topic
            self._calls_publisher = self.create_publisher(
                topic.ros_msg_type, topic.name, topic.qos_profile.to_ros()
            )

        # Initialize model
        if self.model_client:
            self.model_client.check_connection()
            self.model_client.initialize()
            if isinstance(self.model_client, RoboMLWSClient):
                # create queues and threads for the websocket client
                self.req_queue = queue.Queue()
                self.resp_queue = queue.Queue()
                self.client_stop_event = threading.Event()
                self.model_client.request_queue = self.req_queue
                self.model_client.response_queue = self.resp_queue
                self.model_client.stop_event = self.client_stop_event
                self.client_thread = threading.Thread(
                    target=self.model_client._inference,
                    name="WebSocketClientThread",
                    daemon=True,
                )
                self.client_thread.start()

                # Create a fast timer for publishing websocket client outputs
                # asynchronously in case of streaming. The callback is implemented
                # in child components and gets executed in a blocking manner
                if getattr(self.config, "stream", None):
                    self.__stream_timer = self.create_timer(
                        timer_period_sec=0.001,
                        callback=self._handle_websocket_streaming,
                        callback_group=MutuallyExclusiveCallbackGroup(),
                    )
                    self.get_logger().debug(
                        "Started timer for handling websocket streaming"
                    )
                if self.config.warmup:
                    # TODO: warmup with websockets
                    self.get_logger().warning(
                        "Warmup cannot not be called with websocket client."
                    )
            else:
                self.get_logger().debug(f"Warming up: {self.config.warmup}")
                if self.config.warmup:
                    try:
                        # call warpup twice
                        self._warmup()
                        self._warmup()
                    except Exception as e:
                        self.get_logger().error(f"Error encountered in warmup: {e}")

    def custom_on_deactivate(self):
        """
        Destroy model client if it exists
        """
        # Deinitialize model
        if self.model_client:
            self.model_client.check_connection()
            self.model_client.deinitialize()
            if isinstance(self.model_client, RoboMLWSClient):
                # stop running thread
                self.client_stop_event.set()
                self.client_thread.join(timeout=10)
                # mark any pending tasks as finished
                while not self.resp_queue.empty():
                    try:
                        self.resp_queue.get_nowait()
                        self.resp_queue.task_done()
                    except queue.Empty:
                        break
                while not self.req_queue.empty():
                    try:
                        self.req_queue.get_nowait()
                        self.req_queue.task_done()
                    except queue.Empty:
                        break

        # Destroy any stream timer if it exists
        if hasattr(self, "__stream_timer"):
            self.destroy_timer(self.__stream_timer)

        if self._calls_publisher:
            self.destroy_publisher(self._calls_publisher)
            self._calls_publisher = None

    def _validate_output_topics(self) -> None:
        """
        Verify that output topics that are not handled, have pre-processing functions provided. We just check that there is a pre-processing function and do not check whether the functions have output of the corresponding type.
        """

        if hasattr(self, "publishers_dict") and hasattr(self, "handled_outputs"):
            for name, pub in self.publishers_dict.items():
                if pub.output_topic.msg_type not in self.handled_outputs and (
                    not self._external_processors
                ):
                    func_body = inspect.getsource(pub.output_topic.msg_type.convert)
                    raise TypeError(f"""{type(self).__name__} components can only handle output topics of type(s) {self.handled_outputs} automatically. Topic {name} is of type {pub.output_topic.msg_type}. EITHER provide a pre-processing function for this topic and attach it to the topic by calling the `add_publisher_preprocessor` on the component {self.node_name} OR provide a tool call that can provide structured inference output and attach it by calling `register_tool` on {self.node_name}. Make sure the output can be passed as parameter `output` to the following function:
{func_body}""")

    @property
    def warmup(self) -> bool:
        """Enable warmup of the model."""
        return self.config.warmup

    @warmup.setter
    def warmup(self, value: bool) -> None:
        """Enable warmup of the model."""
        self.config.warmup = value

    @abstractmethod
    def _create_input(self, *args, **kwargs) -> Union[Dict[str, Any], None]:
        """_create_input.

        :param args:
        :param kwargs:
        :rtype: dict[str, Any] | None
        """
        raise NotImplementedError(
            "_create_input method needs to be implemented by child components."
        )

    @abstractmethod
    def _execution_step(self, *args, **kwargs):
        """_execution_step.

        :param args:
        :param kwargs:
        """
        raise NotImplementedError(
            "_execution_step method needs to be implemented by child components."
        )

    @abstractmethod
    def _warmup(self, *args, **kwargs):
        """_warmup.

        :param args:
        :param kwargs:
        """
        raise NotImplementedError(
            "_warmup method needs to be implemented by child components."
        )

    @property
    def _component_methods(self) -> List[str]:
        """The actions of other components this component calls, each as
        "component_name.method_name". None by default"""
        return []

    def create_all_service_clients(self):
        """Create a client for each component whose actions this component calls"""
        super().create_all_service_clients()
        for method in self._component_methods:
            component_name = method.split(".")[0]
            if component_name not in self._component_clients:
                self._component_clients[component_name] = ServiceClientHandler(
                    self,
                    srv_name=f"{component_name}/execute_method",
                    srv_type=ExecuteMethod,
                )

    def destroy_all_service_clients(self):
        """Destroy the clients for other components' actions with the rest"""
        super().destroy_all_service_clients()
        for client in self._component_clients.values():
            self.destroy_client(client.client)

    def _call_component_method(
        self, component_name: str, method_name: str, **kwargs
    ) -> ActionReturnType:
        """Call an action of another component over its ExecuteMethod service,
        whatever process that component runs in.

        :return: Whether the action succeeded, with its message or why not
        :rtype: ActionReturnType
        """
        request = ExecuteMethod.Request()
        request.name = method_name
        request.kwargs_json = json.dumps(kwargs)
        try:
            response = self._component_clients[component_name].send_request(
                req_msg=request
            )
        except Exception as e:
            return False, str(e)
        if response is None:
            return False, "got no response from the component for given action"
        if not response.success:
            return False, response.error_msg
        return True, json.loads(
            response.response_json
        ) if response.response_json else ""

    def _deploy_local_model(self):
        """Deploy local model on demand. Override in subclasses."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement local model deployment."
        )

    @abstractmethod
    def _handle_websocket_streaming(self) -> Optional[Any]:
        """__handle_websocket_streaming.

        :param args:
        :param kwargs:
        """
        raise NotImplementedError(
            "__handle_websocket_streaming method needs to be implemented by child components."
        )

    def _call_inference(
        self, inference_input: Dict, unpack: bool = False
    ) -> Optional[MutableMapping]:
        """Call model inference, and publish the call when a recipe records the component"""
        if not self._calls_publisher:
            return self._infer(inference_input, unpack)

        call_id = next(self._call_ids)
        # Publish the request before the client changes its input
        self._publish_call(
            ModelCall.REQUEST, call_id, inference_input, self._call_inputs
        )
        # Keep the inputs of this call out of the next one
        self._call_inputs = []
        result = self._infer(inference_input, unpack)
        # Leave the answer of a streamed call to the end of its stream
        if getattr(self.config, "stream", False):
            self._streamed_call = call_id
            return result
        # Keep the answer of the model, without the request some clients return with it
        kept = ("output", "tool_calls", "thinking")
        # Publish answer
        self._publish_call(
            ModelCall.RESPONSE,
            call_id,
            {key: result[key] for key in kept if key in result} if result else None,
        )
        return result

    def _publish_call(
        self,
        kind: int,
        call_id: int,
        content: Optional[Mapping],
        inputs: Sequence[Tuple[str, Any]] = (),
    ) -> None:
        """Publish the request of a model call or the answer to it, when a recipe
        records the component

        :param kind: `ModelCall.REQUEST` or `ModelCall.RESPONSE`
        :param call_id: Number of the call
        :param content: The input of the call or its answer, None for a call that failed
        :param inputs: The topic and the message of each image, sound or video of
            a request
        """
        if not self._calls_publisher:
            return
        # get the model checkpoint
        model = (
            self.model_client.model_init_params.get("checkpoint")
            if self.model_client
            else getattr(self.config, "local_model_path", None)
        )
        # get the goal of the component's action, when it is serving one
        goal = self._main_goal_handle
        # Explicit publishing
        self._calls_publisher.publish(
            ModelCall.convert(
                kind,
                call_id=call_id,
                goal_id=goal.goal_id if goal else None,
                model=model or "",
                # Leave a note in place of each image, sound or video
                content=json.dumps(
                    content or {},
                    default=lambda value: (
                        f"<array {value.shape}>"
                        if isinstance(value, np.ndarray)
                        else f"<{len(value)} bytes>"
                        if isinstance(value, (bytes, bytearray))
                        else str(value)
                    ),
                ),
                inputs=[
                    (self.resolve_topic_name(topic), get_stamp(msg))
                    for topic, msg in inputs
                ],
                success=bool(content),
                stamp=self.get_ros_time(),
            )
        )

    def _infer(
        self, inference_input: Dict, unpack: bool = False
    ) -> Optional[MutableMapping]:
        """Call model inference"""
        if self.model_client:
            if isinstance(self.model_client, RoboMLWSClient):
                self.req_queue.put_nowait(inference_input)
                if getattr(self.config, "stream", None):
                    return
                else:
                    result = {}
                    try:
                        if not unpack:
                            result["output"] = self.resp_queue.get(
                                block=True, timeout=self.model_client.inference_timeout
                            )
                        else:
                            result["output"] = msgpack.unpackb(
                                self.resp_queue.get(
                                    block=True,
                                    timeout=self.model_client.inference_timeout,
                                )
                            )
                        return result
                    except queue.Empty:
                        self.get_logger().error(
                            "Did not receive result in websocket response queue"
                        )
                        # raise a fallback trigger via health status
                        self.health_status.set_fail_algorithm()
                        return None
            else:
                result = self.model_client.inference(inference_input)
                if not result:
                    # raise a fallback trigger via health status
                    self.health_status.set_fail_algorithm()
                return result
        elif self.local_model:
            if stream := getattr(self.config, "stream", None):
                result = self.local_model(inference_input, stream)
            else:
                result = self.local_model(inference_input)

            if not result:
                # raise a fallback trigger via health status
                self.health_status.set_fail_algorithm()
            return result
        else:
            self.get_logger().error("No model client or local model available")
            self.health_status.set_fail_component()

    def _publish(self, result: MutableMapping, **kwargs) -> None:
        """
        Publishes the given result to all registered publishers.

        :param result: A dictionary containing the data to be published.
        :type result: dict
        """
        output = result.pop("output")
        for publisher in self.publishers_dict.values():
            publisher.publish(output, **result, **kwargs)

    def _update_cmd_args_list(self):
        """
        Update launch command arguments
        """
        super()._update_cmd_args_list()

        self.launch_cmd_args = [
            "--model_client",
            self._get_model_client_json(),
        ]

        self.launch_cmd_args = [
            "--additional_model_clients",
            self._get_additional_model_clients_json(),
        ]

    def _get_model_client_json(self) -> Union[str, bytes, bytearray]:
        """
        Serialize component model client to json

        :return: Serialized inputs
        :rtype:  str | bytes | bytearray
        """
        if not self.model_client:
            return ""
        return json.dumps(self.model_client.serialize())

    def _get_additional_model_clients_json(self) -> Union[str, bytes, bytearray]:
        """
        Serialize component additional model clients to json

        :return: Serialized inputs
        :rtype:  str | bytes | bytearray
        """
        if not self._additional_model_clients:
            return ""

        serialized_clients = {}
        for client_name, client in self._additional_model_clients.items():
            serialized_clients[client_name] = client.serialize()

        return json.dumps(serialized_clients)
