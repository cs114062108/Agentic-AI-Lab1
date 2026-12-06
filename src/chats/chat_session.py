from __future__ import annotations

import json
from typing import TYPE_CHECKING
from copy import deepcopy

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from openai.types.chat import ChatCompletionMessage
from openai.types.chat import ChatCompletionToolUnionParam
from openai.types import ChatModel

from src.utils.definition import StudentProfile, ConversationMode, ToolType
from src.utils.tool_utils import generate_schema

from src.utils import Logger

if TYPE_CHECKING:
    from src.core.agent_service import AIService
    from src.core.agent_toolbox import Toolbox

class ChatSession:
    __service: AIService | None
    __tool_box: Toolbox | None
    
    __client: OpenAI
    __model_name: ChatModel | str
    __instructions: str | None = None
    __user_name: str | None = None
    __init_histories: list[ChatCompletionMessageParam]
    __histories: list[ChatCompletionMessageParam]
    
    __student_profile: StudentProfile
    
    __tool_schemas: list[ChatCompletionToolUnionParam]
    
    def __init__(
        self, client: OpenAI, model_name: ChatModel | str, 
        instructions: str | None = None, 
        user_name: str | None = None,
        histories: list[ChatCompletionMessageParam] | None = None,
        tool_schemas: list[ChatCompletionToolUnionParam] | None = None,
        student_profile: StudentProfile | None = None
    ):
        # Service & Toolbox
        self.__service = None
        self.__tool_box = None
        
        # AI Client
        self.__client = client
        self.__model_name = model_name
        self.__instructions = instructions
        
        self.__user_name = user_name
        
        # Tool Schemas
        self.__tool_schemas = list(tool_schemas) if tool_schemas is not None else []
        
        # Student Profile
        self.__student_profile = student_profile if student_profile is not None else StudentProfile()
        
        # Histories
        self.__init_histories = []
        self.__init_histories = self._get_init_histories()
        
        self.__histories = list(histories) if histories is not None else []
        if not self.__histories:
            Logger.info(f"Initializing chat session history for user '{user_name}'")
            self.__histories.extend(self.__init_histories)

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
    
    def set_model_name(self, model_name: ChatModel | str):
        self.__model_name = model_name
    
    @property
    def student_profile(self) -> StudentProfile:
        return self.__student_profile
    
    def get_conversation_mode(self) -> ConversationMode:
        if self.__student_profile.is_ready:
            return "planning"
        
        return "gathering"
    
    @property
    def histories(self) -> list[ChatCompletionMessageParam]:
        return self.__histories.copy()
    
    # -- Tool Call --
    def _get_prefills(self) -> dict[str, object]:
        prefills: dict[str, object] = {}
        if self.__user_name is not None:
            prefills["user_name"] = self.__user_name
        return prefills

    def handle_tool_call(
        self, message: ChatCompletionMessage,
        histories: list[ChatCompletionMessageParam]
    ) -> bool:
        
        # Prepare prefills
        prefills = self._get_prefills()
        
        tool_executed = False
        if message.tool_calls:
            histories.append(message.model_dump(exclude_none=True))
            
            for call in message.tool_calls:
                name = call.function.name
                args_text = call.function.arguments
                if self.__tool_box:
                    succeeded, result = self.__tool_box.process_tool(name, args_text, prefills=prefills)
                else:
                    succeeded = False
                    result = "Sorry, the tool proccessor is currently unavailable now. Please report to the user."
                    Logger.warning(f"[TOOLBOX] {result}")
                histories.append({"role": "tool", "tool_call_id": call.id, "content": result})
            
            tool_executed = True
        
        return tool_executed
    
    def _build_messages(
        self,
        histories: list[ChatCompletionMessageParam]
    ) -> list[ChatCompletionMessageParam]:

        messages = histories.copy()

        mode = self.get_conversation_mode()
        profile_data = json.dumps(
            self.__student_profile.to_dict(),
            ensure_ascii=False
        )

        if mode == "gathering":
            state_instruction = (
                f"CONVERSATION MODE: {mode}\n"
                "Collect the missing student information through conversation. "
                "Use update_student_profile when the student provides information. "
                "Do not recommend courses yet. "
                f"Missing fields: {self.__student_profile.missing_fields()}"
            )
        else:
            state_instruction = (
                f"CONVERSATION MODE: {mode}\n"
                "The student profile is complete. You may now search and "
                "recommend courses using the available tools."
            )

        state_message: ChatCompletionMessageParam = {
            "role": "system",
            "content": (
                f"{state_instruction}\n"
                f"Current student profile: {profile_data}"
            )
        }

        Logger.info(f"CONVERSATION MODE: {mode}")
        
        # Place dynamic state before the conversation content to avoid the cumulative repetition of system messages in each turn.
        insert_at = next(
            (
                i for i, message in enumerate(messages)
                if message.get("role") != "system"
            ),
            len(messages)
        )

        messages.insert(insert_at, state_message)

        return messages
    
    def send_chat(self, prompt: str) -> str | None:
        """Engage chat with the AI in a continuous chat session

        Args:
            prompt (str): The prompt

        Returns:
            str | None: The chat response text if success, else None
        """
        # Make a copy of the histories when prompting
        histories = self.__histories.copy()
        histories.append({"role": "user", "content": prompt})
        
        # Take snapshots via Toolbox before executing any turns/tools
        prefills = self._get_prefills()
        snapshots = self.__tool_box.take_snapshots(prefills) if self.__tool_box else {}
        
        Logger.info("The AI is thinking...")
        
        try:
            # Limit the tool calling rounds
            max_tool_rounds = 5
            
            # Accumulate content from all assistant responses
            response_contents: list[str] = []
            
            for _ in range(max_tool_rounds + 1):
                response = self.__client.chat.completions.create(
                    model=self.__model_name,
                    messages=self._build_messages(histories),
                    temperature=0.3,
                    max_tokens=2048,
                    stream=False,
                    tools=self.__tool_schemas, tool_choice="auto"
                )
                
                choice = response.choices[0]
                response_message = choice.message
                
                Logger.info("The AI responded!")
                Logger.info(f"Finish Reason: {choice.finish_reason}")
                Logger.info(f"Completion Tokens: {response.usage.completion_tokens}")
                    
                # When truncated, no tools are executed, and the results of the current round are not saved.
                # Restore all tool states on truncation
                if choice.finish_reason == "length":
                    Logger.warning("AI response was truncated due to token limit.")
                    if self.__tool_box:
                        self.__tool_box.restore_snapshots(snapshots, prefills)
                    return None
                
                # Collect content even when tool_calls exist
                if response_message.content:
                    response_contents.append(response_message.content)
                
                # Handle tool calls
                if response_message.tool_calls:
                    self.handle_tool_call(response_message, histories)
                    continue
            
                # Add the AI's respones to the histories
                histories.append(response_message.model_dump(exclude_none=True))
                
                # Copy back the histories if succeeded
                self.__histories = histories.copy()
                del histories
                
                return "\n".join(response_contents) or ""
            
            raise RuntimeError("Maximum tool calling rounds exceeded")
            
        except Exception as err:
            Logger.warning("Chat API Error")
            Logger.warning(f"{err.__class__.__name__}: {err}")
            # Restore all tool states on any API or runtime exception
            if self.__tool_box:
                self.__tool_box.restore_snapshots(snapshots, prefills)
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
