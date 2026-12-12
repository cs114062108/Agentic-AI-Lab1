from __future__ import annotations

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from openai.types.chat import ChatCompletionToolUnionParam
from openai.types import ChatModel

import os
import json

from src.data.api import *
from src.utils import Logger, RESULTS_DIR, load_instructions
from src.chats import ChatSession
from src.utils.definition import StudentProfile, ProfileData, ConversationMode
from src.agent.agent_toolbox import Toolbox

from src.core.services import profile_manager

class AIService:
    __client: OpenAI | None
    __model_name: ChatModel | str
    __instructions: str
    __chat_sessions: dict[str, ChatSession]
    
    __toolbox: Toolbox
    __session_histories: dict[str, list[ChatCompletionMessageParam]]
    __tool_schemas: list[ChatCompletionToolUnionParam]
    
    def __init__(self, use_native_tools: bool = True):
        self.__chat_sessions = {}
        self.__model_name = LLM_MODEL or "qwen2.5:3b"
        self.__use_native_tools = use_native_tools
        
        Logger.info(f"Initializing with model name {self.__model_name}, use_native_tools={self.__use_native_tools}")
        
        # Instructions & Course Catalog
        self.__instructions = load_instructions().strip()
        
        # Histories
        self.__session_histories = {}
        self.load_all_histories()
        
        # Tools
        tools_init = []
        self.__toolbox = Toolbox(tools=tools_init)
        self.__tool_schemas = self.__toolbox.tool_schemas
        
        try:
            base_url = LLM_BASE_URL or "http://127.0.0.1:8000/v1"
            Logger.info(f"LLM Base URL: {base_url}")
            api_key = os.getenv("LLM_API_KEY", "classroom-internal")
            timeout = float(os.getenv("LLM_TIMEOUT", "120"))
            
            self.__client = OpenAI(
                base_url=base_url,
                api_key=api_key,
                timeout=timeout,
                max_retries=0,
            )
        except Exception as err:
            Logger.warning("Failed instantiating AI client")
            Logger.warning(f"{err.__class__.__name__}: {err}")
            self.__client = None
    
    @property
    def model_name(self) -> ChatModel | str:
        return self.__model_name

    @property
    def use_native_tools(self) -> bool:
        return self.__use_native_tools

    def set_use_native_tools(self, enabled: bool):
        """Switch between native OpenAI `tools=` and prompt-based JSON actions across all sessions."""
        self.__use_native_tools = enabled
        for session in self.__chat_sessions.values():
            session.set_use_native_tools(enabled)
        Logger.info(f"AIService switched use_native_tools={enabled}")

    def _filter_tools_for_user(
        self,
        user_id: str | None,
        all_schemas: list[ChatCompletionToolUnionParam],
    ) -> list[ChatCompletionToolUnionParam]:
        """
        Dynamically filter which tools are exposed to the LLM based on user/session context.
        For Q1-Q4 standalone lab queries, expose only course lookup tools (`search_courses`, `get_course`).
        """
        if user_id and user_id.startswith("lab_q"):
            allowed = {"search_courses", "get_course"}
            return [
                s for s in all_schemas
                if s.get("function", {}).get("name") in allowed
            ]
        return all_schemas
    
    def _build_student_state_prompt(self, user_id: str) -> str:
        """State provider callback injected into ChatSession."""
        profile = profile_manager.get_or_create_user_profile(user_id)
        mode: ConversationMode = "planning" if profile.is_ready else "gathering"
        profile_data = json.dumps(profile.to_dict(), ensure_ascii=False)

        if mode == "gathering":
            state_instruction = (
                f"CONVERSATION MODE: {mode}\n"
                "Collect the missing student information through conversation. "
                "Use update_student_profile when the student provides information. "
                "Do not recommend courses yet. "
                f"Missing fields: {profile.missing_fields()}"
            )
        else:
            state_instruction = (
                f"CONVERSATION MODE: {mode}\n"
                "The student profile is complete. You may now search and "
                "recommend courses using the available tools."
            )

        Logger.info(f"CONVERSATION MODE: {mode}")
        return f"{state_instruction}\nCurrent student profile: {profile_data}"

    # --- Ephemeral Role Session Factory (for Q2/Q3 Multi-Agent Teams without touching user histories) ---
    def create_ephemeral_role_session(
        self,
        role_id: str,
        role_instructions: str,
        model_name: str = "qwen2.5:7b",
        allowed_tools: set[str] | None = None,
        use_native_tools: bool = False,
    ) -> ChatSession:
        """
        Create an isolated, non-persisted ChatSession for a specialized team role
        (e.g., Specialist A, Specialist B, Manager) without polluting user chat histories.
        """
        def role_tool_filter(
            _uid: str | None,
            all_schemas: list[ChatCompletionToolUnionParam],
        ) -> list[ChatCompletionToolUnionParam]:
            if not allowed_tools:
                return []
            return [
                s for s in all_schemas
                if s.get("function", {}).get("name") in allowed_tools
            ]

        session = ChatSession(
            self.__client,
            model_name,
            instructions=role_instructions,
            user_id=role_id,
            user_name=role_id,
            histories=[],
            tool_schemas=self.__tool_schemas,
            state_provider=None,
            tool_filter=role_tool_filter,
            use_native_tools=use_native_tools,
        )
        session.pass_service(self, toolbox=self.__toolbox)
        return session
    
    # --- Standard Multi-User Chat Engage API ---
    def get_chat_session(self, user_id: str, user_name: str | None = None) -> ChatSession:
        if user_id not in self.__chat_sessions:
            prev_histories = self.__session_histories.get(user_id, [])
            if prev_histories:
                Logger.info(f"Previous history for user '{user_id}' found.")
            
            new_chat = ChatSession(
                self.__client, self.__model_name, 
                instructions=self.__instructions, 
                user_name=user_name,
                user_id=user_id,
                histories=prev_histories,
                tool_schemas=self.__tool_schemas,
                state_provider=self._build_student_state_prompt,
                tool_filter=self._filter_tools_for_user,
                use_native_tools=self.__use_native_tools
            )
            new_chat.pass_service(self, toolbox=self.__toolbox)
            
            self.__chat_sessions[user_id] = new_chat
            Logger.info(f"Created new chat session for user '{user_id}' with model [{self.__model_name}].")
        
        return self.__chat_sessions[user_id]
    
    def chat_engage_sync(
        self, user_id: str, prompt: str,
        auto_save: bool = True, user_name: str | None = None,
        max_tool_rounds: int = 5,
        trace_out: list[dict[str, object | dict[str, object]]] | None = None,
    ) -> str:
        chat_session = self.get_chat_session(user_id, user_name)
        respond = chat_session.send_chat_sync(
            prompt, user_name,
            max_tool_rounds=max_tool_rounds,
            trace_out=trace_out,
        )
        if respond is not None:
            if auto_save:
                self.save_all_histories()
            return respond
        else:
            return "❌ Some error occured when calling the AI. Please check the log message."
    
    async def chat_engage(
        self, user_id: str, prompt: str,
        auto_save: bool = True, user_name: str | None = None,
        max_tool_rounds: int = 5,
        trace_out: list[dict[str, object | dict[str, object]]] | None = None,
    ) -> str:
        chat_session = self.get_chat_session(user_id, user_name)
        respond = await chat_session.send_chat(
            prompt, user_name,
            max_tool_rounds=max_tool_rounds,
            trace_out=trace_out,
        )
        if respond is not None:
            if auto_save:
                self.save_all_histories()
            return respond
        else:
            return "❌ Some error occured when calling the AI. Please check the log message."
    
    def reset_user(self, user_id: str, auto_save = True):
        self.clear_chat_histories(user_id, auto_save=False)
        
        profile = profile_manager.get_profile(user_id)
        if profile is not None:
            profile.reset()
            Logger.info(f"Profile reseted for user '{user_id}'")
        
        if auto_save:
            self.save_all_histories()
    
    def clear_chat_histories(self, user_id: str, auto_save = True) -> bool:
        if user_id in self.__chat_sessions:
            cleared = self.__chat_sessions[user_id].clear()
            if cleared:
                Logger.info(f"Chat session cleared for user '{user_id}'")
            else:
                Logger.info(f"Chat session for user '{user_id}' is empty")
            
            if auto_save:
                self.save_all_histories()
                
            return cleared
        
        if user_id in self.__session_histories:
            cleared = False
            if self.__session_histories[user_id]:
                self.__session_histories[user_id].clear()
                cleared = True
            
            if auto_save:
                self.save_all_histories()
            
            return cleared
            
        return False
    
    # --- Chat History ---
    def get_chat_histories(self, user_id: str) -> list[ChatCompletionMessageParam]:
        if user_id in self.__chat_sessions:
            return self.__chat_sessions[user_id].histories
        
        if user_id in self.__session_histories:
            return self.__session_histories[user_id]
        
        Logger.info(f"No recent chat histories found for user '{user_id}'")
        return []
    
    def get_user_profile_data(self, user_id: str) -> ProfileData:
        return profile_manager.get_user_profile_data(user_id)
    
    # --- Save to json file and load ---
    def save_chat_histories(self, user_id: str, file_name: str):
        if not file_name:
            Logger.warning("File name is empty")
            return
        
        if not file_name.endswith(".json"):
            file_name += ".json"
        
        histories = self.get_chat_histories(user_id)
        if not histories:
            Logger.info(f"Chat history for user '{user_id}' is empty or not found, don't save")
            return
        
        dat: dict[str, object] = {}
        dat["model_name"] = self.__model_name
        dat["instructions"] = self.__instructions
        dat["user_id"] = user_id
        dat["histories"] = histories
        
        profile = profile_manager.get_profile(user_id)
        profile_dat: ProfileData = {}
        if profile:
            profile_dat = profile.to_dict()
        else:
            Logger.info(f"No profile for user '{user_id}'")
        dat["profile"] = profile_dat
        
        json_path = RESULTS_DIR / file_name
        try:
            with json_path.open("w", encoding="utf-8") as file:
                json.dump(dat, file, indent=2, ensure_ascii=False)
            Logger.info(f"Chat history for user '{user_id}' with model [{self.__model_name}] saved to file '{file_name}'")
        except Exception as err:
            Logger.warning(f"Failed saving the exported history & profile")
            Logger.warning(f"{err.__class__.__name__}: {err}")
    
    def save_all_histories(self):
        dat: dict[str, object] = {}
        dat["model_name"] = self.__model_name
        dat["instructions"] = self.__instructions
        
        for user_id, chat_session in self.__chat_sessions.items():
            self.__session_histories[user_id] = chat_session.histories
        dat["histories"] = self.__session_histories
        
        profile_dats: dict[str, ProfileData] = profile_manager.get_all_profile_datas()
        dat["profiles"] = profile_dats
        
        json_path = RESULTS_DIR / "histories.json"
        with json_path.open("w", encoding="utf-8") as file:
            json.dump(dat, file, indent=2, ensure_ascii=False)
    
    def load_all_histories(self):
        dat: dict[str, object] = {}
        
        json_path = RESULTS_DIR / "histories.json"
        if os.path.exists(json_path):
            Logger.info("Previous histories exists, load it")
            with json_path.open("r", encoding="utf-8") as file:
                dat = json.load(file)
        
        self.__session_histories = dat.get("histories", {})
        
        profile_dats: dict[str, ProfileData] = dat.get("profiles", {})
        profile_manager.load_in_profile_dats(profile_dats)
    
    # -- Test --
    def print_available_models(self):
        available_models = sorted(m.id for m in self.__client.models.list().data)
        print("Available models:")
        for name in available_models:
            print(" -", name)

if __name__ == "__main__":
    import sys
    argv = sys.argv
    argc = len(argv)

    exp = 1
    use_native_tools: bool = True

    if argc > exp+1:
        sys.stderr.write(f"Usage: python {argv[0]} [use_native_tools]\n")
        sys.exit(1)

    if argc == exp+1:
        use_native_tools = argv[1] != "0"

    print(f"Use Native Tools: {use_native_tools}")

    AgentService = AIService(use_native_tools=use_native_tools)
    AgentService.print_available_models()

    print()
    chat_session = AgentService.get_chat_session(user_id="Test", user_name="Test")
    active_schemas = chat_session._get_active_schemas()
    tool_instructions = chat_session._build_prompt_tool_instruction(active_schemas)
    print(f"Tool insturctions:\n{tool_instructions}")

    md_path = RESULTS_DIR / "tool_instructions.md"
    with md_path.open("w", encoding="utf-8") as file:
        file.write(tool_instructions)
