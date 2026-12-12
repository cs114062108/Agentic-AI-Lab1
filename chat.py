from __future__ import annotations

from typing import Callable

from src.agent.agent_service import AIService
from src.utils import Logger

import os, sys
import json

from src.data.api import *

# ANSI color codes
_COLORS = {
    "CYAN": "\033[36m",  # cyan
    "GREEN": "\033[32m",  # green
    "YELLOW": "\033[33m",  # yellow
    "RED": "\033[31m",  # red
    "BLUE": "\033[34m", # blue
    "RESET": "\033[0m",
}
RESET = _COLORS["RESET"]
CYAN = _COLORS["CYAN"]
GREEN = _COLORS["GREEN"]
YELLOW = _COLORS["YELLOW"]
RED = _COLORS["RED"]
BLUE = _COLORS["BLUE"]

# Use native tools
argv = sys.argv
argc = len(argv)
exp = 1

use_native_tools: bool = True

if argc > exp+1:
    sys.stderr.write(f"Usage: python {argv[0]} [use_native_tools]\n")
    sys.exit(1)

if argc == exp+1:
    use_native_tools = argv[1] != "0"

Logger.info(f"Use Native Tools: {use_native_tools}")

# Instantiate Agent Service
AgentService = AIService(use_native_tools=use_native_tools)

def main() -> int:
    Logger.info("---Start Test---")

    test_user_name = "Test User"
    user_name = USER_NAME or ""
    
    another = False
    if user_name:
        inp = input(f"{BLUE}Start as user {YELLOW}'{user_name}'{BLUE}? {CYAN}({GREEN}y{CYAN}/{RED}n{CYAN}): {RESET}").strip()
        if inp.lower() == "n":
            another = True
    
    if (not user_name) or another:
        user_name = input(f"{BLUE}Enter user name: {RESET}").strip()
        if not user_name:
            user_name = test_user_name
    
    Logger.info(f"Current user: {user_name}")

    check_command: Callable[[str, str], bool] = lambda msg, cmd: (msg == cmd) or msg.startswith(f"{cmd} ")
    
    try:
        while True:
            message = input(">> ")
            if message.startswith("!"):
                message = message[1:]
                if check_command(message, "exit"):
                    break
                elif check_command(message, "history"):
                    histories = AgentService.get_chat_histories(user_name)
                    print(f"{CYAN}Histories Retrieved:{RESET}")
                    if histories: histories = histories[1:]
                    histories_text = json.dumps(histories, indent=2, ensure_ascii=False)
                    print(histories_text)
                elif check_command(message, "profile"):
                    profile = AgentService.get_user_profile_data(user_name)
                    print(f"{CYAN}Profile Retrieved:{RESET}")
                    profile_text = json.dumps(profile, indent=2, ensure_ascii=False)
                    print(profile_text)
                elif check_command(message, "save"):
                    file_name = input(f"{YELLOW}Enter File Name: {RESET}").strip()
                    AgentService.save_chat_histories(user_name, file_name)
                elif check_command(message, "clear"):
                    cleared = AgentService.clear_chat_histories(user_name)
                    if cleared:
                        print(f"{GREEN}Histories Cleared and Reseted!{RESET}")
                    else:
                        print(f"{RED}History is already empty!{RESET}")
                elif check_command(message, "reset"):
                    AgentService.reset_user(user_name)
                    print(f"{GREEN}Histories and Profile Reseted!{RESET}")
                else:
                    splited = message.split()
                    print(
                        f"{RED}The {BLUE}command {YELLOW}'{splited[0] if splited else message}' {RED}is not defined!{RESET}"
                    )
            else:
                response = AgentService.chat_engage_sync(user_id=user_name, prompt=message, user_name=user_name)
                print(response)
        Logger.info("---Test End---")
    except (KeyboardInterrupt, EOFError):
        Logger.info("---Test Interrupted---")
    

if __name__ == "__main__":
    import sys
    
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        print(f"{RED}UUUUUUUAAAAAAAAAAAAHHHHHHHHH!!!!!!!!{RESET}", file=sys.stderr)
