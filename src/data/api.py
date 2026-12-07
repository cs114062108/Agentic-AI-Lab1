from __future__ import annotations
import os
from dotenv import load_dotenv

# Load in environmemt variables
load_dotenv()

# LLM
LLM_MODEL = os.getenv("LLM_MODEL")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")

# Test user name
USER_NAME = os.getenv("USER_NAME")

# All for import
__all__ = [
    "LLM_MODEL",
    "LLM_BASE_URL",
    "USER_NAME"
]
