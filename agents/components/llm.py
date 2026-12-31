import json
import threading
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, MutableMapping, Optional, Sequence, Union

from ..callbacks import TextCallback
from ..clients import GenericHTTPClient, OllamaClient, RoboMLWSClient
from ..clients.db_base import DBClient
from ..clients.model_base import ModelClient
from ..config import LLMConfig
from ..ros import (
    ActionPhase,
    ActionReturnType,
    BaseComponent,
    Detections,
    Detections3D,
    DetectionsMultiSource,
    Event,
    ExternalProcessorType,
    FixedInput,
    ModelCall,
    StreamingString,
    String,
    Topic,
    VoiceSignal,
    component_action,
    run_external_processor,
)
from ..utils import (
    ChatHistory,
    HeldReply,
    decode_json_values,
    estimate_tokens,
    get_prompt_template,
    matches_phrase,
    resolve_history_budget,
    strip_think_tokens,
    validate_func_args,
)
from ..utils.local_models import default_local_model
from ..utils.voice_signals import VoiceSignals
from .component_base import ComponentRunType
from .model_component import ModelComponent


class LLM(ModelComponent):
    """
    This component utilizes large language models (e.g Qwen) that can be used to process text data.

    :param inputs: The input topics or fixed inputs for the LLM component.
        This should be a list of Topic objects or FixedInput instances.
    :type inputs: list[Topic | FixedInput]
    :param outputs: The output topics for the LLM component.
        This should be a list of Topic objects. String type is handled automatically.
    :type outputs: list[Topic]
    :param model_client: The model client for the LLM component.
        This should be an instance of ModelClient. Optional if ``enable_local_model`` is set to True in the config.
    :type model_client: Optional[ModelClient]
    :param config: The configuration for the LLM component.
        This should be an instance of LLMConfig. If not provided, defaults to LLMConfig().
    :type config: LLMConfig
    :param db_client: An optional database client for the LLM component.
        If provided, this should be an instance of DBClient. Otherwise, it defaults to None.
    :type db_client: Optional[DBClient]
    :param trigger: The trigger value or topic for the LLM component.
        This can be a single Topic object, a list of Topic objects, or a float value for a timed component. Defaults to 1.
    :type trigger: Union[Topic, list[Topic], float]
    :param component_name: The name of the LLM component. This should be a string.
    :type component_name: str
    :param kwargs: Additional keyword arguments for the LLM.

    Example usage:
    ```python
    text0 = Topic(name="text0", msg_type="String")
    text1 = Topic(name="text1", msg_type="String")
    config = LLMConfig()
    model = OllamaModel(name='llama', checkpoint='llama3.2:3b')
    model_client = ModelClient(model=model)
    llm_component = LLM(inputs=[text0],
                        outputs=[text1],
                        model_client=model_client,
                        config=config,
                        component_name='llama_component')
    ```

    Example usage with local model:
    ```python
    text0 = Topic(name="text0", msg_type="String")
    text1 = Topic(name="text1", msg_type="String")
    config = LLMConfig(enable_local_model=True)
    llm_component = LLM(inputs=[text0],
                        outputs=[text1],
                        config=config,
                        component_name='local_llm')
    ```
    """

    @validate_func_args
    def __init__(
        self,
        *,
        inputs: List[Union[Topic, FixedInput]],
        outputs: List[Topic],
        model_client: Optional[ModelClient] = None,
        config: Optional[LLMConfig] = None,
        db_client: Optional[DBClient] = None,
        trigger: Union[Topic, List[Topic], float, Event] = 1.0,
        component_name: str,
        **kwargs,
    ):
        self.config: LLMConfig = config or LLMConfig()
        # set allowed inputs/outputs when parenting multimodal LLMs
        self.allowed_inputs = (
            kwargs["allowed_inputs"]
            if kwargs.get("allowed_inputs")
            else {
                "Required": [[String, StreamingString]],
                "Optional": [DetectionsMultiSource, Detections, Detections3D],
            }
        )
        self.handled_outputs = [String, StreamingString]

        if type(self) is LLM and not model_client:
            if not self.config.enable_local_model:
                raise RuntimeError(
                    "LLM component requires a model_client or enable_local_model=True in LLMConfig."
                )

        self.model_client = model_client

        self.db_client = db_client if db_client else None

        self.component_prompt = (
            get_prompt_template(self.config._component_prompt)
            if self.config._component_prompt
            else None
        )

        # The conversation, and the requests built from it.
        self.history = ChatHistory(self.config._system_prompt)
        # The budget is resolved from the model at configure
        self._history_budget = self.config.history_budget
        self._turn = 0  # turn of the text being answered
        self._interrupted_before = 0  # turn the user started on last interruption
        self._spoken_turn = 0  # turn of the last reply a speaker started
        self._signals: Optional[VoiceSignals] = None  # for hearing voice signals
        self._prepared: Optional[HeldReply] = None  # reply held for an interim text
        self._reply_lock = threading.Lock()  # keeps a held reply in order

        super().__init__(
            inputs,
            outputs,
            model_client,
            self.config,
            trigger,
            component_name,
            **kwargs,
        )

    def custom_on_configure(self):
        # deploy local LLM if enabled (only for LLM, not subclasses like MLLM)
        if (
            not self.model_client
            and self.config.enable_local_model
            and type(self) is LLM
        ):
            self._deploy_local_model()

        # configure the rest
        super().custom_on_configure()

        # resolve token budget
        self._history_budget = resolve_history_budget(
            self.config,
            self.model_client or self.local_model,
            self.config._system_prompt,
            self.config._tool_descriptions,
            self.get_logger(),
        )

        # add component prompt if set after init
        self.component_prompt = (
            get_prompt_template(self.config._component_prompt)
            if self.config._component_prompt
            else None
        )
        # add topic templates
        if self.config._topic_prompts:
            for topic_name, template in self.config._topic_prompts.items():
                callback = self.callbacks[topic_name]
                if isinstance(callback, TextCallback):
                    callback._template = get_prompt_template(template)

        # initialize db client
        if self.db_client:
            self.db_client.check_connection()
            self.db_client.initialize()

        # Interim generation does not work without streaming
        if not self.config.stream:
            self.config.interim_generation = False

        # A reply streamed by a websocket server cannot be held
        if self.config.interim_generation and isinstance(
            self.model_client, RoboMLWSClient
        ):
            self.get_logger().warning(
                "interim_generation is not available with RoboMLWSClient. "
                "Setting interim_generation to False."
            )
            self.config.interim_generation = False

        # initialize response buffers used for streaming
        if self.config.stream:
            # initialize think block state for streaming
            self._in_think_block: bool = False
            self._swallow_stream_ws: bool = False
            # initialize result buffers
            self.result_partial: List = []
            self.result_complete: List = []
            # issue a warning in case StreamingText type is not used in output
            streaming_string_topics = any(
                topic.msg_type is StreamingString for topic in self.out_topics
            )
            if not streaming_string_topics:
                self.get_logger().warning("""Consider using `StreamingString` msg_type in output topic(s) when streaming text responses from LLMs/MLLMs. Example:
    output_topic = Topic(name='<topic_name>', msg_type='StreamingString')""")

    def custom_on_activate(self):
        # Topic to hear the interruptions of the user when output is streaming
        if any(topic.msg_type is StreamingString for topic in self.in_topics):
            self._signals = VoiceSignals(self, self._voice_signal_callback)

        # activate the rest
        super().custom_on_activate()

    def custom_on_deactivate(self):
        if self._signals:
            self._signals.close()
            self._signals = None

        # deactivate db client
        if self.db_client:
            self.db_client.check_connection()
            self.db_client.deinitialize()

        # deactivate the rest
        super().custom_on_deactivate()

    @property
    def _component_methods(self) -> List[str]:
        """The component actions registered as tools"""
        return self.config._component_tool_names

    def create_all_service_clients(self):
        """Override create all clients in the LLM"""
        # the clients for the components whose actions are tools
        super().create_all_service_clients()

        # Add the component actions to external processors, for tool calling
        for tool_name in self.config._component_tool_names:
            comp_name, method_name = tool_name.split(".")
            self._external_processors[method_name] = (
                [partial(self._execute_component_method, comp_name, method_name)],
                ExternalProcessorType.FUNCTION,
            )

    def _execute_component_method(
        self,
        component_name: str,
        method_name: str,
        **kwargs: Dict,
    ) -> str:
        """Call a component action as a tool and give its result as the tool
        result the model sees"""
        tool_name = f"{component_name}.{method_name}"
        success, message = self._call_component_method(
            component_name, method_name, **kwargs
        )
        if not success:
            return f"Error: {tool_name} failed with error: {message}"
        return message or f"{tool_name} executed successfully"

    @validate_func_args
    def add_documents(
        self, ids: List[str], metadatas: List[Dict], documents: List[str]
    ) -> None:
        """Add documents to vector DB for Retrieval Augmented Generation (RAG).

        ```{important}
        Documents can be provided after parsing them using a document parser. Checkout various document parsers, available in packages like [langchain_community](https://github.com/langchain-ai/langchain-community/tree/main/libs/community/langchain_community/document_loaders/parsers)
        ```

        :param ids: List of unique string ids for each document
        :type ids: list[str]
        :param metadatas: List of metadata dicts for each document
        :type metadatas: list[dict]
        :param documents: List of documents which are to be store in the vector DB
        :type documents: list[str]
        :rtype: None
        """

        if not self.db_client:
            raise AttributeError(
                "db_client needs to be set in component for add_documents to work"
            )

        db_input = {
            "collection_name": self.config.collection_name,
            "distance_func": self.config.distance_func,
            "ids": ids,
            "documents": documents,
            "metadatas": metadatas,
        }
        self.db_client.add(db_input)

    def _strip_think_tokens(self, text: str) -> str:
        """Strip <think>...</think> blocks from model output."""
        if self.config.strip_think_tokens:
            stripped = strip_think_tokens(text)
            if not stripped and "<think>" in text:
                self.get_logger().warning(
                    "Model output was an unterminated <think> block — generation"
                    " likely hit max_new_tokens before an answer was produced."
                    " Increase max_new_tokens or disable thinking in the model."
                )
            return stripped
        return text

    def _deploy_local_model(self):
        """Deploy local LLM model on demand."""
        if self.local_model is not None:
            return  # already deployed
        from ..utils.local_llm import LocalLLM

        self.local_model = LocalLLM(
            model_path=self.config.local_model_path
            or default_local_model(
                "llm",
                self.config.device_local_model,
                logger_name=self.node_name,
            ),
            device=self.config.device_local_model,
            ncpu=self.config.ncpu_local_model,
            model_options=self.config.local_model_options,
        )

    def _handle_rag_query(self, query: str) -> Optional[str]:
        """Internal handler for retrieving documents for RAG.
        :param query:
        :type query: str
        :rtype: str | None
        """
        if not self.db_client:
            raise AttributeError(
                "db_client needs to be set in component for RAG to work"
            )
        # get documents
        db_input = {
            "collection_name": self.config.collection_name,
            "query": query,
            "n_results": self.config.n_results,
        }
        result = self.db_client.query(db_input)
        if result:
            # add metadata as string if asked
            rag_docs = (
                "\n".join(
                    f"{str(meta)}, {doc}"
                    for meta, doc in zip(
                        result["output"]["metadatas"],
                        result["output"]["documents"],
                        strict=True,
                    )
                )
                if self.config.add_metadata
                else "\n".join(doc for doc in result["output"]["documents"])
            )
            return rag_docs

    def _start_turn(
        self,
        utterance: str,
        content: str,
        images: Sequence = (),
        image_sources: Sequence[str] = (),
    ) -> List[Dict]:
        """Add the turn to the history and build the messages of its call, if history
        is enabled, else history is this turn alone"""
        if not self.config.chat_history:
            self.history.reset()
        self.history.add_turn(utterance, content, images, image_sources, self._turn)
        return self._request()

    # What the model is asked when turns are summarized out of the history
    _SUMMARY_PROMPT = (
        "Summarize the conversation below for your own later reference: what "
        "the user asked, what was answered and done, and the names, numbers, "
        "places and decisions worth remembering. Fold in the summary so far if "
        "there is one. Be brief. Reply with the summary only."
    )

    def _summarize(self, conversation: str) -> Optional[str]:
        """One call on the model folding the turns dropped from the history
        into a summary, or None when it gives nothing, which lets the turns go"""
        if isinstance(self.model_client, RoboMLWSClient):
            self.get_logger().warning(
                "history_compaction='summarize' is not available over a websocket "
                "client, the dropped turns are forgotten"
            )
            return None
        request = {
            "query": [
                {"role": "system", "content": self._SUMMARY_PROMPT},
                {"role": "user", "content": conversation},
            ],
            "temperature": self.config.temperature,
            "max_new_tokens": self.config.max_new_tokens,
            "stream": False,
        }
        try:
            result = (
                self.model_client.inference(request)
                if self.model_client
                else self.local_model(request)
            )
        except Exception as e:
            self.get_logger().warning(f"Summarizing the chat history failed: {e}")
            return None
        if not result or not result.get("output"):
            self.get_logger().warning(
                "Summarizing the chat history gave nothing, the dropped turns are "
                "forgotten"
            )
            return None
        return self._strip_think_tokens(result["output"])

    def _request(self) -> List[Dict]:
        """The messages of a call on the conversation, trimmed to the history
        size and the budget"""
        extra = (
            estimate_tokens(json.dumps(self.config._tool_descriptions))
            if self.config._tool_descriptions
            else 0
        )
        messages = self.history.request(
            budget=self._history_budget,
            max_turns=self.config.history_size,
            image_turns=self.config.history_images,
            image_tokens=self.config.image_tokens,
            extra_tokens=extra,
            summarizer=(
                self._summarize
                if self.config.history_compaction == "summarize"
                else None
            ),
        )
        budget = self._history_budget
        if budget and len(self.history.turns) == 1:
            size = self.history.tokens(
                self.config.history_images, self.config.image_tokens, extra
            )
            if size > budget:
                self.get_logger().warning(
                    f"The request takes about {size} tokens with no earlier turn "
                    f"left to drop, over the history_budget of {budget}. The "
                    "system prompt, the tool descriptions and the images of this "
                    "turn alone are over the budget."
                )
        return messages

    def _handle_tool_calls(self, result: MutableMapping) -> Optional[MutableMapping]:
        """Internal handler for tool calling"""
        if not result.get("tool_calls"):
            self.get_logger().warning(
                "Tools have been provided but no tool calls found in model response."
            )
            return result

        response_flags = []
        # tool calls of the assistant message and the messages with their
        # results, added to the history once all the calls ran
        calls = []
        tool_messages = []

        # make tool calls
        for i, tool in enumerate(result["tool_calls"]):
            tool_name = tool["function"]["name"]
            function_to_call = self._external_processors[tool_name][0][0]

            try:
                arg_json = decode_json_values(tool["function"]["arguments"])
                function_response = run_external_processor(
                    self.node_name,
                    tool_name,
                    function_to_call,
                    arg_json,
                    processor_type=ExternalProcessorType.FUNCTION,
                )
            except Exception as e:
                self.get_logger().error(f"Exception in tool calling. {e}")
                return result

            # make last function call output the publishable output
            result["output"] = function_response

            # NOTE: OpenAI-compatible servers match each result to its call by id
            call_id = tool.get("id") or f"call_{i}"
            calls.append({
                "id": call_id,
                "type": "function",
                "function": {
                    "name": tool_name,
                    "arguments": tool["function"]["arguments"],
                },
            })
            tool_messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": function_response,
            })

            # check for response flags
            response_flags.append(self.config._tool_response_flags[tool_name])

        # Add the calls to the assistant message and their results to the history
        self.history.add_tool_calls(calls)
        for tool_message in tool_messages:
            self.history.add_tool_result(
                tool_message["tool_call_id"], tool_message["content"]
            )

        # make call to model again if any tool requires response to be sent back
        if any(response_flags):
            self.get_logger().debug(f"Input from component:\n{self.history.as_text()}")

            input = {
                "query": self._request(),
                **self.config._get_inference_params(),
            }
            result = self._call_inference(input)
            # the model's reply to the results, handled as its first reply
            if result:
                result["output"] = self._strip_think_tokens(result["output"])
                self.history.add_reply(result["output"])
            return result

        else:
            # return result with its output set to last function response
            return result

    def _extract_query_and_context(self, kwargs, context: dict) -> Optional[str]:
        """Extract the query from the trigger topic and initialize context."""
        if trigger := kwargs.get("topic"):
            query = self.trig_callbacks[trigger.name].get_output(whole=True)
            # If the user heard no reply to what they said last and went on
            # speaking, answer both together
            if kwargs.get("unheard") and self.history.turns:
                query = f"{self.history.turns.pop().utterance} {query}"
            context[trigger.name] = query
            return query
        return None

    def _should_reset_chat(self, query: Optional[str]) -> bool:
        """Check if the chat should be reset based on the query."""
        return self.config.chat_history and matches_phrase(
            query, self.config.history_reset_phrase
        )

    def _create_input(self, *_, **kwargs) -> Optional[Dict[str, Any]]:
        """Create inference input for LLM models
        :param args:
        :param kwargs:
        :rtype: dict[str, Any]
        """
        # context dict to gather all String inputs for use in system prompt
        context = {}

        # set llm query as trigger
        query = self._extract_query_and_context(kwargs, context)

        # aggregate all inputs that are available
        for i in self.callbacks.values():
            if (item := i.get_output(whole=True)) is None:
                continue
            msg_type = i.input_topic.msg_type
            # set trigger equal to a topic with type String if trigger not found
            if msg_type in (String, StreamingString):
                query = query or item
                context[i.input_topic.name] = item
            elif msg_type in [DetectionsMultiSource, Detections, Detections3D]:
                context[i.input_topic.name] = item

        if query is None:
            return None

        # what the user said, as the history keeps it
        utterance = query

        # get RAG results if enabled in config and if docs retrieved
        rag_result = self._handle_rag_query(query) if self.config.enable_rag else None

        # set component prompt template
        query = (
            self.component_prompt.render(context) if self.component_prompt else query
        )

        # attach rag results to templated query if available
        query = f"{rag_result}\n{query}" if rag_result else query

        messages = self._start_turn(utterance, query)

        self.get_logger().debug(f"Input from component:\n{self.history.as_text()}")

        input = {
            "query": messages,
            **self.inference_params,
        }

        # Add any tools, if registered
        if self.config._tool_descriptions:
            input["tools"] = self.config._tool_descriptions

        return input

    def _voice_signal_callback(self, msg) -> None:
        """Cut the reply short when the user interrupts and keep the part of it
        that was spoken"""
        if msg.kind == VoiceSignal.INTERRUPTED:
            self._interrupted_before = msg.turn_id
        elif msg.kind == VoiceSignal.AGENT_STARTED:
            self._spoken_turn = msg.turn_id
        elif msg.kind == VoiceSignal.AGENT_STOPPED and not msg.complete:
            if msg.turn_id == self._turn:
                # part generated of a stopped reply is not spoken
                self._interrupted_before = max(
                    self._interrupted_before, msg.turn_id + 1
                )
            # Keep only the spoken part of that turn's reply in the history
            if msg.turn_id or not self._turn:
                self.history.set_reply(msg.text, msg.turn_id)

    def __publish_part(
        self, text: str, turn: int, held: Optional[HeldReply], done: bool = False
    ):
        """Publishes a part of a streamed reply, or holds it back with the reply"""
        publish = partial(
            self._publish, {"output": text}, stream=True, done=done, turn_id=turn
        )
        if held and held.parts is not None:
            held.parts.append(publish)
        else:
            publish()

    def __process_stream_token(
        self, token: str, turn: int, held: Optional[HeldReply] = None
    ):
        """
        Processes a single token from a stream based on the break_character config.
        """
        # Ignore empty tokens
        if not token:
            return
        if self.config.strip_think_tokens:
            if "<think>" in token:
                self._in_think_block = True
                return
            if "</think>" in token:
                self._in_think_block = False
                # swallow the whitespace models emit after the think block
                self._swallow_stream_ws = True
                return
            if self._in_think_block:
                return
            if self._swallow_stream_ws:
                token = token.lstrip()
                if not token:
                    return
                self._swallow_stream_ws = False
        if self.config.break_character:
            self.result_partial.append(token)
            if self.config.break_character in token:
                self.result_complete += self.result_partial
                self.__publish_part("".join(self.result_partial), turn, held)
                self.result_partial = []
        else:
            self.result_complete.append(token)
            # Publish tokens as they arrive
            self.__publish_part(token, turn, held)
            self.result_partial = []

    def __finalize_stream(self, turn: int, held: Optional[HeldReply] = None):
        """
        Finalizes the stream by publishing any remaining partial results and
        appending the complete message to the message history.
        """
        # A held reply to a text the user went on from leaves nothing
        if held and held.dropped:
            return
        if self._in_think_block:
            self.get_logger().warning(
                "Model output was an unterminated <think> block — generation"
                " likely hit max_new_tokens before an answer was produced."
                " Increase max_new_tokens or disable thinking in the model."
            )
        self._in_think_block = False
        self._swallow_stream_ws = False
        # Empty the buffers before publishing, for the next reply to start clean
        rest = "".join(self.result_partial)
        reply = "".join(self.result_complete) + rest
        self.history.add_reply(reply)
        self._publish_call(ModelCall.RESPONSE, self._streamed_call, {"output": reply})
        self.result_partial = []
        self.result_complete = []

        # Mark the end of the reply, with what remains of it or an empty text
        self.__publish_part(rest, turn, held, done=True)

    def _handle_websocket_streaming(self) -> Optional[List]:
        """Handle streaming output from a websocket client"""
        # TODO: End a reply when the connection is lost, the client stops
        # without sending the terminator
        try:
            token = self.resp_queue.get(block=True)
            if token and token != self.config.response_terminator:
                self.__process_stream_token(token, self._turn)
            elif token:  # Token is the response_terminator, finalize stream
                self.__finalize_stream(self._turn)
        except Exception as e:
            self.get_logger().error(str(e))
            # raise a fallback trigger via health status
            self.health_status.set_fail_algorithm()

    def __handle_streaming_generator(
        self, result: MutableMapping, turn: int, held: Optional[HeldReply] = None
    ) -> Optional[List]:
        """Handle streaming output"""
        stream = result["output"]
        self.result_partial, self.result_complete = [], []
        self._in_think_block = self._swallow_stream_ws = False
        try:
            for token in stream:
                # A held reply is released or dropped between two tokens
                with self._reply_lock:
                    if held and held.dropped:
                        return
                    # if the user interrupted end reply here
                    if turn and turn < self._interrupted_before:
                        self.__publish_part("", turn, held, done=True)
                        return
                    # Handle ollama client result format
                    if isinstance(self.model_client, OllamaClient):
                        token = token["message"]["content"]
                    # Handle OpenAI style API result format
                    elif isinstance(self.model_client, GenericHTTPClient):
                        token = token["choices"][0]["delta"]["content"]
                    self.__process_stream_token(token, turn, held)

            # finalize stream after the generator is exhausted
            with self._reply_lock:
                self.__finalize_stream(turn, held)
        except Exception as e:
            self.get_logger().error(str(e))
            # raise a fallback trigger via health status
            self.health_status.set_fail_algorithm()
            # Finalize a broken stream
            if self.result_complete or self.result_partial:
                with self._reply_lock:
                    self.__finalize_stream(turn, held)
            self._in_think_block = False
            self._swallow_stream_ws = False
        finally:
            # Finalize the generator even when iteration was abandoned by an
            # exception (so the iterator doesnt wait for garbage collection)
            if close := getattr(stream, "close", None):
                close()

    def _execution_step(self, *args, **kwargs):  # noqa: C901
        """_execution_step.

        :param args:
        :param kwargs:
        """

        msg = kwargs.get("msg")
        done = getattr(msg, "done", True)
        text = getattr(msg, "data", "")
        turn = getattr(msg, "turn_id", 0)
        # Whether the user interrupted before hearing any of the reply to what
        # they said last. Only known with a speaker that reports its speech
        interrupted = 0 < self._turn < max(self._interrupted_before, turn)
        unheard = interrupted and self._spoken_turn not in (0, self._turn)
        with self._reply_lock:
            held = self._prepared
            # A turn that did not end here should leave nothing behind
            if held and held.turn < turn:
                held.dropped = True
                if self.history.turns and self.history.current.turn_id == held.turn:
                    self.history.turns.pop()
                self._prepared = held = None
                unheard = False
            # the reply prepared for this text, if there is one
            prepared = held if held and (held.turn, held.text) == (turn, text) else None
            # Do not process incomplete streams
            if not done and (
                getattr(msg, "stream", False)
                or not self.config.interim_generation
                or prepared
                or turn < self._turn
                or (turn == self._turn and not held)
                or unheard
                or self._should_reset_chat(text)
            ):
                return
            # The turn is over with the text its reply was prepared for
            if prepared:
                prepared.release()
                self._prepared = None
                return
            # A reply prepared for another text is dropped
            if held:
                held.dropped = True
            self._prepared = held = None if done else HeldReply(turn, text)
            self._turn = turn
        # A text of a later turn interrupts the replies to the turns before it
        self._interrupted_before = max(self._interrupted_before, turn)
        kwargs["unheard"] = unheard

        if self.run_type is ComponentRunType.EVENT and (trigger := kwargs.get("topic")):
            self.get_logger().debug(f"Received trigger on topic {trigger.name}")
            # The reset phrase is matched with the text as it arrived
            said = (
                self.trig_callbacks[trigger.name].get_output(
                    whole=True, templated=False
                )
                if trigger.msg_type is StreamingString
                else text
            )
            if self._should_reset_chat(said):
                self.history.reset()
                self.get_logger().debug("Chat history reset by the reset phrase")
                return

        else:
            time_stamp = self.get_ros_time().sec
            self.get_logger().debug(f"Sending at {time_stamp}")

        # create inference input
        inference_input = self._create_input(*args, **kwargs)
        # call model inference
        if not inference_input:
            self.get_logger().warning("Input not received, not calling model inference")
            return

        # conduct inference
        result = self._call_inference(inference_input)

        if result:
            if self.config.stream:
                self.__handle_streaming_generator(result, turn, held)
                return

            result["output"] = self._strip_think_tokens(result["output"])
            self.history.add_reply(result["output"])

            # handle tool calls
            if self.config._tool_descriptions:
                result = self._handle_tool_calls(result)

            # raise a fallback trigger via health status
            if not result:
                self.health_status.set_fail_component()
                return

            # publish inference result
            self._publish(result, turn_id=turn)

    @component_action(
        description={
            "type": "function",
            "function": {
                "name": "reset_history",
                "description": (
                    "Make the component forget its conversation so far, keeping "
                    "its system prompt. Use it to start a conversation over."
                ),
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }
    )
    def reset_history(self) -> ActionReturnType:
        """Forget the conversation, keeping the system prompt. The same as the
        reset phrase, for events, recipes and the planner.

        :return: Whether the history was reset, and a message
        :rtype: ActionReturnType
        """
        self.history.reset()
        return True, "Chat history reset"

    @component_action(
        description={
            "type": "function",
            "function": {
                "name": "get_history",
                "description": (
                    "Read the component's conversation so far, a line per "
                    "message, to learn what it has been asked and has answered."
                ),
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        },
        phase=ActionPhase.PLANNING,
    )
    def get_history(self) -> ActionReturnType:
        """The conversation as kept, as text.

        :return: Whether there is a conversation, and its text
        :rtype: ActionReturnType
        """
        if not self.history.turns and not self.history.summary:
            return True, "The chat history is empty"
        return True, self.history.as_text()

    @validate_func_args
    def set_topic_prompt(self, input_topic: Topic, template: Union[str, Path]) -> None:
        """Set prompt template on any input topic of type string. The template of a
        `StreamingString` topic can also use `speaker`, the name of who spoke the text,
        which is empty when not known.

        :param input_topic: Name of the input topic on which the prompt template is to be applied
        :type input_topic: Topic
        :param template: Template in the form of a valid jinja2 string or a path to a file containing the jinja2 string.
        :type template: Union[str, Path]
        :rtype: None

        Example usage:
        ```python
        llm_component = LLM(inputs=[text0],
                            outputs=[text1],
                            model_client=model_client,
                            config=config,
                            component_name='llama_component')
        llm_component.set_topic_prompt(text0, template="Please answer the following: {{ text0 }}")
        ```

        Example usage with the name of the speaker:
        ```python
        llm_component.set_topic_prompt(
            text0, template="{% if speaker %}{{ speaker }} says: {% endif %}{{ text0 }}"
        )
        ```
        """
        if callback := self.callbacks.get(input_topic.name):
            if not callback:
                raise TypeError("Specified input topic does not exist")
            if not isinstance(callback, TextCallback):
                raise TypeError(
                    f"Prompt can only be set for a topic of type String, {callback.input_topic.name} is of type {callback.input_topic.msg_type}"
                )
            self.config._topic_prompts[input_topic.name] = template

    @validate_func_args
    def set_component_prompt(self, template: Union[str, Path]) -> None:
        """Set component level prompt template which can use multiple input topics.

        :param template: Template in the form of a valid jinja2 string or a path to a file containing the jinja2 string.
        :type template: Union[str, Path]
        :rtype: None

        Example usage:
        ```python
        llm_component = LLM(inputs=[text0],
                            outputs=[text1],
                            model_client=model_client,
                            config=config,
                            component_name='llama_component')
        llm_component.set_component_prompt(template="You can see the following items: {{ detections }}. Please answer the following: {{ text0 }}")
        ```
        """
        self.config._component_prompt = template

    @validate_func_args
    def set_system_prompt(self, prompt: str) -> None:
        """Set system prompt for the model, which defines the models 'personality'.

        :param prompt: string or a path to a file containing the string.
        :type template: Union[str, Path]
        :rtype: None

        Example usage:
        ```python
        llm_component = LLM(inputs=[text0],
                            outputs=[text1],
                            model_client=model_client,
                            config=config,
                            component_name='llama_component')
        llm_component.set_system_prompt(prompt="You are an amazing and funny robot. You answer all questions with short and concise answers.")
        ```
        """
        self.config._system_prompt = prompt
        self.history.system_prompt = prompt

    @validate_func_args
    def register_tool(
        self,
        tool: Callable,
        tool_description: Dict,
        send_tool_response_to_model: bool = False,
    ) -> None:
        """Register a tool with the component which can be called by the model. If the send_tool_response_to_model flag is set to True than the output of the tool is sent back to the model and final output of the model is sent to component publishers (i.e. the model "uses" the tool to give a more accurate response.). If the flag is set to False than the output of the tool is sent to publishers of the component.

        :param tool: An arbitrary function that needs to be called. The model response will describe a call to this function.
        :type tool: Callable
        :param tool_description: A dictionary describing the function. This dictionary needs to be made in the format shown [here](https://ollama.com/blog/tool-support). Also see usage example.
        :type tool_description: dict
        :param send_tool_response_to_model: Whether the model should be called with the tool response. If set to false the tool response will be sent to component publishers. If set to true, the response will be sent back to the model and the final response from the model will be sent to the publishers. Default is False.
        :param send_tool_response_to_model: bool
        :rtype: None

        Example usage:
        ```python
        def my_arbitrary_function(first_param: str, second_param: int) -> str:
            return f"{first_param}, {second_param}"

        my_func_description = {
                  'type': 'function',
                  'function': {
                    'name': 'my_arbitrary_function',
                    'description': 'Description of my arbitrary function',
                    'parameters': {
                      'type': 'object',
                      'properties': {
                        'first_param': {
                          'type': 'string',
                          'description': 'Description of the first param',
                        },
                        'second_param': {
                          'type': 'int',
                          'description': 'Description of the second param',
                        },
                      },
                      'required': ['first_param', 'second_param'],
                    },
                  },
                }

        my_component.register_tool(tool=my_arbitrary_function, tool_description=my_func_description, send_tool_response_to_model=False)
        ```
        """
        if self.model_client and not self.model_client.supports_tool_calls:
            raise TypeError(
                f"The provided model client ({self.model_client.__class__.__name__}) does not support tool calling."
            )
        if self.config.stream:
            raise TypeError(
                "Tools cannot be registered for a component with streaming output. Please set stream option to False."
            )
        # Check if tool is a component action
        if hasattr(tool, "__self__") and isinstance(tool.__self__, BaseComponent):
            component_name = tool.__self__.node_name  # type: ignore
            self.config._component_tool_names.append(
                f"{component_name}.{tool.__name__}"
            )

        else:
            self._external_processors[tool_description["function"]["name"]] = (
                [tool],
                ExternalProcessorType.FUNCTION,
            )
        self.config._tool_descriptions.append(tool_description)
        self.config._tool_response_flags[tool_description["function"]["name"]] = (
            send_tool_response_to_model
        )

    def _update_cmd_args_list(self):
        """
        Update launch command arguments
        """
        super()._update_cmd_args_list()

        self.launch_cmd_args = [
            "--db_client",
            self._get_db_client_json(),
        ]

    def _get_db_client_json(self) -> Union[str, bytes, bytearray]:
        """
        Serialize component routes to json

        :return: Serialized inputs
        :rtype:  str | bytes | bytearray
        """
        if not self.db_client:
            return ""
        return json.dumps(self.db_client.serialize())

    def _warmup(self):
        """Warm up and stat check"""
        import time

        message = {"role": "user", "content": "Hello robot."}
        inference_input = {"query": [message], **self.inference_params}

        # Run inference once to warm up and once to measure time
        if self.model_client:
            self.model_client.inference(inference_input)
        elif hasattr(self, "local_model"):
            self.local_model(inference_input)

        inference_input = {"query": [message], **self.config._get_inference_params()}
        start_time = time.time()
        if self.model_client:
            result = self.model_client.inference(inference_input)
        elif hasattr(self, "local_model"):
            result = self.local_model(inference_input)
        else:
            result = None
        elapsed_time = time.time() - start_time

        if result:
            self.get_logger().warning(f"Model Output: {result['output']}")
            self.get_logger().warning(
                f"Approximate Inference time: {elapsed_time} seconds"
            )
        else:
            self.get_logger().error("Model inference failed during warmup.")
