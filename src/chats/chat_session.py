from __future__ import annotations

import json, re
from typing import TYPE_CHECKING, Callable, TypeAlias
from copy import deepcopy
import asyncio
import functools

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from openai.types.chat import ChatCompletionMessage, ChatCompletion
from openai.types.chat import ChatCompletionToolUnionParam
from openai.types import ChatModel

from src.utils.definition import ConversationMode, ToolType
from src.utils.tool_utils import generate_schema

from src.utils import Logger

if TYPE_CHECKING:
    from src.agent.agent_service import AIService
    from src.agent.agent_toolbox import Toolbox, UndoRecord

StateProvider: TypeAlias = Callable[[str], str | None]
# Filter callback: (user_id, all_tool_schemas) -> filtered_tool_schemas
ToolFilter: TypeAlias = Callable[[str | None, list[ChatCompletionToolUnionParam]], list[ChatCompletionToolUnionParam]]

class ChatSession:
    __service: AIService | None
    __tool_box: Toolbox | None
    
    __client: OpenAI
    __model_name: ChatModel | str
    __instructions: str | None = None
    __init_histories: list[ChatCompletionMessageParam]
    __histories: list[ChatCompletionMessageParam]
    
    __tool_schemas: list[ChatCompletionToolUnionParam]
    __state_provider: StateProvider | None
    __tool_filter: ToolFilter | None
    __use_native_tools: bool
    
    __user_id: str | None = None
    __user_name: str | None = None
    
    def __init__(
        self, client: OpenAI, model_name: ChatModel | str, 
        instructions: str | None = None, 
        user_id: str | None = None,
        user_name: str | None = None,
        histories: list[ChatCompletionMessageParam] | None = None,
        tool_schemas: list[ChatCompletionToolUnionParam] | None = None,
        state_provider: StateProvider | None = None,
        tool_filter: ToolFilter | None = None,
        use_native_tools: bool = True
    ):
        # Service & Toolbox
        self.__service = None
        self.__tool_box = None
        
        # AI Client
        self.__client = client
        self.__model_name = model_name
        self.__instructions = instructions
        
        # User name & id
        self.__user_id = user_id
        self.__user_name = user_name
        
        # Tool Schemas, Filter & Execution Mode
        self.__tool_schemas = list(tool_schemas) if tool_schemas is not None else []
        self.__state_provider = state_provider
        self.__tool_filter = tool_filter
        self.__use_native_tools = use_native_tools
        
        # Histories
        self.__init_histories = []
        self.__init_histories = self._get_init_histories()
        
        self.__histories = list(histories) if histories is not None else []
        if not self.__histories:
            Logger.info(f"Initializing chat session history for user '{user_name}'")
            self.__histories.extend(self.__init_histories)
        else:
            # Update instructions
            if self.__histories[0]["role"] == "system":
                if self.__instructions and self.__instructions != self.__histories[0]["content"]:
                    self.__histories[0]["content"] = self.__instructions
    
    @staticmethod
    async def run_blocking(func, *args, **kwargs):
        """Auxiliary tool: Add synchronized functions to a thread pool for execution."""
        loop = asyncio.get_running_loop()
        # Use partial fixed parameters to assign the task to a pre-defined Executor for execution.
        return await loop.run_in_executor(None, functools.partial(func, *args, **kwargs))
    
    def _get_init_histories(self) -> list[ChatCompletionMessageParam]:
        init_histories = []
        if self.__instructions:
            init_histories.append(
                {"role": "system", "content": self.__instructions}
            )
        if self.__user_name:
            init_histories.append(
                {"role": "system", "content": f"The name of the user is '{self.__user_name}'. You can call the user by his or her name."}
            )
        return init_histories

    def pass_service(self, service: AIService, toolbox: Toolbox | None = None):
        self.__service = service
        if toolbox:
            self.__tool_box = toolbox
    
    @property
    def model_name(self) -> str:
        return self.__model_name
    
    def set_model_name(self, model_name: ChatModel | str):
        self.__model_name = model_name
    
    def set_use_native_tools(self, enabled: bool):
        self.__use_native_tools = enabled
    
    @property
    def user_id(self) -> str:
        return self.__user_id
    
    @property
    def user_name(self) -> str:
        return self.__user_name
    
    def set_user_name(self, user_name: str | None = None) -> bool:
        modified = False
        if user_name:
            modified = user_name != self.__user_name
            self.__user_name = user_name
        
        if modified:
            Logger.info(f"User name has changed to '{user_name}'")
        return modified
    
    @property
    def histories(self) -> list[ChatCompletionMessageParam]:
        return self.__histories.copy()
    
    # -- Tool Filtering & Prefills --
    def _get_active_schemas(self) -> list[ChatCompletionToolUnionParam]:
        """Return dynamically filtered tool schemas for the current turn."""
        if self.__tool_filter is not None:
            return self.__tool_filter(self.__user_id, self.__tool_schemas)
        return self.__tool_schemas
    
    def _get_prefills(self) -> dict[str, object]:
        prefills: dict[str, object] = {}
        if self.__user_name is not None:
            prefills["user_name"] = self.__user_name
        if self.__user_id is not None:
            prefills["user_id"] = self.__user_id
        return prefills

    def _build_prompt_tool_instruction(
        self, active_schemas: list[ChatCompletionToolUnionParam]
    ) -> str:
        """Render active tool schemas into a prompt-based JSON action protocol."""
        tool_descriptions: list[str] = []
        for idx, schema in enumerate(active_schemas, start=1):
            fn = schema.get("function", {})
            fn_name = fn.get("name", "")
            fn_desc = fn.get("description", "").strip()
            params = fn.get("parameters", {})
            tool_descriptions.append(
                f"{idx}. \"{fn_name}\"\n"
                f"   - Description: {fn_desc}\n"
                f"   - Parameters JSON Schema: {json.dumps(params, ensure_ascii=False)}"
            )

        tools_block = "\n".join(tool_descriptions) if tool_descriptions else "None"

        return (
            "## Tool-Calling Protocol (Prompt-Based JSON Actions)\n"
            "You MUST respond with ONLY a single valid JSON object per turn (no markdown fences, no extra text).\n\n"
            f"Available Tools:\n{tools_block}\n\n"
            "Allowed JSON Action Formats:\n"
            "- To invoke a tool:\n"
            '  {"action": "call_tool", "tool": "<tool_name>", "arguments": {<tool_arguments>}}\n'
            "- When you are ready to give the final response to the user:\n"
            '  {"action": "finish", "course_ids": ["<relevant_course_id>", ...], "answer": "<final response text>"}\n\n'
            "Rules:\n"
            "- Only call tools listed in Available Tools above.\n"
            "- Output ONLY raw JSON."
        )

    @staticmethod
    def _parse_json_action(raw_text: str) -> dict[str, object]:
        """Extract and parse a JSON action object from raw LLM text output."""
        text = raw_text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)

        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]

        parsed = json.loads(text, strict=False)
        if not isinstance(parsed, dict):
            raise ValueError("Model JSON action must be an object.")
        return parsed
    
    # -- Native Tool Calls Handler --
    def handle_tool_calls(
        self, message: ChatCompletionMessage,
        histories: list[ChatCompletionMessageParam],
        undo_stack: list[UndoRecord] | None = None,
        allowed_names: set[str] | None = None
    ) -> bool:
        
        # Prepare prefills
        prefills = self._get_prefills()
        tool_executed = False
        
        if message.tool_calls:
            histories.append(message.model_dump(exclude_none=True))
            
            for call in message.tool_calls:
                name = call.function.name
                args_text = call.function.arguments
                
                if allowed_names is not None and name not in allowed_names:
                    result = f"Tool '{name}' is not permitted in the current conversation state."
                    Logger.warning(f"[TOOLBOX] Blocked disallowed tool call: '{name}'")
                elif self.__tool_box:
                    succeeded, result = self.__tool_box.process_tool(
                        name, args_text, prefills=prefills, undo_stack=undo_stack
                    )
                else:
                    succeeded = False
                    result = "Sorry, the tool proccessor is currently unavailable now. Please report to the user."
                    Logger.warning(f"[TOOLBOX] {result}")
                
                histories.append({"role": "tool", "tool_call_id": call.id, "content": result})
            
            tool_executed = True
        
        return tool_executed
    
    def _build_messages(
        self,
        histories: list[ChatCompletionMessageParam],
        active_schemas: list[ChatCompletionToolUnionParam]
    ) -> list[ChatCompletionMessageParam]:
        messages = histories.copy()

        dynamic_system_blocks: list[str] = []

        # 1. Domain state from external provider
        if self.__state_provider and self.__user_id:
            state_prompt = self.__state_provider(self.__user_id)
            if state_prompt:
                dynamic_system_blocks.append(state_prompt)

        # 2. Prompt-based JSON tool instructions when native tools= is disabled
        if not self.__use_native_tools:
            dynamic_system_blocks.append(
                self._build_prompt_tool_instruction(active_schemas)
            )

        if dynamic_system_blocks:
            state_message: ChatCompletionMessageParam = {
                "role": "system",
                "content": "\n\n".join(dynamic_system_blocks),
            }
            insert_at = next(
                (
                    i for i, message in enumerate(messages)
                    if message.get("role") != "system"
                ),
                len(messages)
            )
            messages.insert(insert_at, state_message)

        return messages
    
    async def send_chat(
        self, prompt: str, new_user_name: str | None = None,
        max_tool_rounds: int = 5,
        trace_out: list[dict[str, object]] | None = None,
    ) -> str | None:
        """
        Engage chat with the AI in a continuous chat session asynchronously

        Args:
            prompt (str): The prompt

        Returns:
            str | None: The chat response text if success, else None
        """
        return await self.run_blocking(
            self.send_chat_sync, prompt, new_user_name, max_tool_rounds, trace_out
        )
    
    def send_chat_sync(
        self, prompt: str, new_user_name: str | None = None,
        max_tool_rounds: int = 5,
        trace_out: list[dict[str, object | dict[str, object]]] | None = None,
    ) -> str | None:
        """
        Engage chat with the AI in a continuous chat session.
        Supports both native OpenAI `tools=` and prompt-based JSON action loops.

        Args:
            prompt (str): The prompt

        Returns:
            str | None: The chat response text if success, else None
        """
        # User name
        name_modified = self.set_user_name(new_user_name)
        if name_modified:
            self.__histories.append({"role": "system", "content": f"Note that the name of the user has changed to '{new_user_name}'."})
        
        # Make a copy of the histories when prompting
        histories = self.__histories.copy()
        histories.append({"role": "user", "content": prompt})
        
        # Per-call undo stack populated lazily as tools are invoked
        undo_stack: list[UndoRecord] = []
        Logger.info(f"The AI is thinking... (use_native_tools={self.__use_native_tools})")
        
        try:
            # Accumulate content from all assistant responses
            response_contents: list[str] = []
            
            # Limit the tool calling rounds
            for call_idx in range(1, max_tool_rounds + 1):
                is_final_turn = (call_idx == max_tool_rounds)
                active_schemas = [] if is_final_turn else self._get_active_schemas()
                allowed_names = {
                    s.get("function", {}).get("name", "")
                    for s in active_schemas
                }

                turn_messages = self._build_messages(histories, active_schemas)
                if is_final_turn and not self.__use_native_tools:
                    turn_messages.append({
                        "role": "system",
                        "content": 'FINAL TURN NOTICE: No more tool calls are allowed. You MUST output {"action": "finish", "course_ids": [...], "answer": "..."} right now.',
                    })
                
                api_kwargs: dict[str, object] = {
                    "model": self.__model_name,
                    "messages": turn_messages,
                    "temperature": 0.2 if not self.__use_native_tools else 0.3,
                    "max_tokens": 2048,
                    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
                    "stream": False,
                }
                if self.__use_native_tools and active_schemas:
                    api_kwargs["tools"] = active_schemas
                    api_kwargs["tool_choice"] = "auto"
                Logger.info(f"Engaging chat with {len(active_schemas)} tools")

                response: ChatCompletion = self.__client.chat.completions.create(**api_kwargs)
                
                choice = response.choices[0]
                response_message = choice.message
                
                Logger.info("The AI responded!")
                Logger.info(f"Finish Reason: {choice.finish_reason}")
                if response.usage:
                    Logger.info(f"Completion Tokens: {response.usage.completion_tokens}")
                    
                # When truncated, no tools are executed, and the results of the current round are not saved.
                # Restore all tool states on truncation
                if choice.finish_reason == "length":
                    Logger.warning("AI response was truncated due to token limit.")
                    if self.__tool_box:
                        self.__tool_box.rollback(undo_stack)
                    return None
                
                # ==============================================================
                # Branch A: Native OpenAI SDK `tools=` mode
                # ==============================================================
                if self.__use_native_tools:
                    # Collect content even when tool_calls exist
                    if response_message.content:
                        response_contents.append(response_message.content)
                    
                    # Handle tool calls
                    if response_message.tool_calls:
                        self.handle_tool_calls(
                            response_message, histories,
                            undo_stack=undo_stack,
                            allowed_names=allowed_names,
                        )
                        continue
                    
                    # Add the AI's respones to the histories
                    histories.append(response_message.model_dump(exclude_none=True))
                    
                    # Copy back the histories if succeeded
                    self.__histories = histories.copy()
                    del histories
                    
                    return "\n".join(response_contents) or ""

                # ==============================================================
                # Branch B: Prompt-Based JSON Action mode (Lab Q1-Q4 compliant)
                # ==============================================================
                raw_content = response_message.content or ""
                step_trace: dict[str, object | dict[str, object]] = {
                    "model_call": call_idx,
                    "raw_model_output": raw_content,
                    "parsed_action": None,
                    "tool_name": None,
                    "tool_arguments": None,
                    "tool_observation": None,
                }

                try:
                    action_obj = self._parse_json_action(raw_content)
                    step_trace["parsed_action"] = action_obj
                except Exception as parse_err:
                    step_trace["error"] = f"JSON parse error: {parse_err}"
                    if trace_out is not None:
                        trace_out.append(step_trace)
                    histories.append({"role": "assistant", "content": raw_content})
                    histories.append({
                        "role": "user",
                        "content": "Observation: Invalid JSON format. Respond ONLY with a valid JSON object matching the schema.",
                    })
                    continue

                action_type = action_obj.get("action")

                if action_type == "finish":
                    if trace_out is not None:
                        trace_out.append(step_trace)
                    final_answer = str(action_obj.get("answer", ""))
                    histories.append({"role": "assistant", "content": raw_content})
                    self.__histories = histories.copy()
                    return final_answer

                if action_type == "call_tool":
                    tool_name = str(action_obj.get("tool", ""))
                    tool_args = action_obj.get("arguments")
                    step_trace["tool_name"] = tool_name
                    step_trace["tool_arguments"] = tool_args

                    if tool_name not in allowed_names:
                        obs_str = json.dumps(
                            {
                                "status": "error",
                                "message": f"Tool '{tool_name}' is unknown or not allowed right now. Allowed: {sorted(allowed_names)}",
                            },
                            ensure_ascii=False,
                        )
                    elif not isinstance(tool_args, dict):
                        obs_str = json.dumps(
                            {"status": "error", "message": "'arguments' must be a JSON object."},
                            ensure_ascii=False,
                        )
                    elif self.__tool_box:
                        _succeeded, obs_str = self.__tool_box.process_tool(
                            tool_name,
                            json.dumps(tool_args, ensure_ascii=False),
                            prefills=self._get_prefills(),
                            undo_stack=undo_stack,
                        )
                    else:
                        obs_str = json.dumps(
                            {"status": "error", "message": "Toolbox unavailable."},
                            ensure_ascii=False,
                        )

                    try:
                        step_trace["tool_observation"] = json.loads(obs_str)
                    except Exception:
                        step_trace["tool_observation"] = obs_str

                    if trace_out is not None:
                        trace_out.append(step_trace)

                    histories.append({"role": "assistant", "content": raw_content})
                    histories.append({
                        "role": "user",
                        "content": f"Tool Observation ({tool_name}):\n{obs_str}",
                    })
                    continue

                # Unknown action value
                step_trace["error"] = f"Unsupported action: {action_type}"
                if trace_out is not None:
                    trace_out.append(step_trace)
                histories.append({"role": "assistant", "content": raw_content})
                histories.append({
                    "role": "user",
                    "content": "Observation: Unknown 'action'. Must be 'call_tool' or 'finish'.",
                })
            
            raise RuntimeError("Maximum tool calling rounds exceeded")
            
        except Exception as err:
            Logger.warning("Chat API Error")
            Logger.warning(f"{err.__class__.__name__}: {err}")
            # Restore all tool states on any API or runtime exception
            if self.__tool_box:
                self.__tool_box.rollback(undo_stack)
            return None
    
    def clear(self) -> bool:
        """Clears and re-initiates the chat history of the chat session"""
        if self.__histories:
            self.__histories.clear()
            self.__histories.extend(self.__init_histories)
            return True
        
        return False


if __name__ == "__main__":
    chat = ChatSession(client=None, model_name="classroom-llm", user_name="Test")
