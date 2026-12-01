from __future__ import annotations
from typing import Optional, Any, TYPE_CHECKING, TypeVar, ParamSpec, Generic, Callable, Coroutine
from functools import wraps
import json

from openai.types.chat import ChatCompletionToolUnionParam
from openai.types import FunctionDefinition
from src.utils.definition import FuncInfo, FuncParam

from src.extension import errors

from src.utils.tool_utils import generate_schema

TOOL_T = TypeVar('TOOL_T')

class Tool(Generic[TOOL_T]):
    __func: TOOL_T
    __restore_func: Callable | Coroutine | None
    __schema: ChatCompletionToolUnionParam
    __prefills_list: list[str] | None
    name: str
    
    def __init__(self, func: TOOL_T, name: str | None = None, prefills_list: list[str] | None = None):
        # Tool func
        self.__func = func
        
        # Tool name
        if name:
            self.name = name
        else:
            self.name = self.__func.__name__
        
        # Prefills
        self.__prefills_list = prefills_list.copy() if prefills_list else None
        
        # Restore
        self.__restore_func = None
        
        # Schemas
        self.__schema = generate_schema(self.__func, name=self.name, prefills_list=self.prefills_list)
    
    @property
    def schema(self) -> ChatCompletionToolUnionParam:
        return self.__schema.copy()
    
    @property
    def prefills_list(self) -> list[str] | None:
        if self.__prefills_list is not None:
            return self.__prefills_list.copy()
        return None
    
    def has_prefills(self) -> bool:
        if self.prefills_list is None:
            return False
        
        if self.prefills_list == []:
            return False
        
        return True
    
    def __call__(self, *args, **kwargs) -> str:
        return self.__func(*args, **kwargs)
    
    async def __await__(self):
        pass
    
    def restorer(self, func: Callable | Coroutine):
        """Decorator that adds a function as the tool's restorer"""
        self.__restore_func = func
        
        return func
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}('{self.name}')"

class ToolCog(Generic[TOOL_T]):
    """
    Class that collects and manages tool functions from a cog file
    """
    tool_names: list[str]
    tool_schemas: list[ChatCompletionToolUnionParam]
    tools: list[Tool[TOOL_T]]
    name: str
    
    def __init__(self, name: str):
        """
        Arg:
            name (str):
                The name of the cog
        """
        self.name = name
        self.tool_names = []
        self.tool_schemas = []
        self.tools = []
    
    def tool(self, name: str | None = None, prefills: list[str] | None = None) -> Callable[[TOOL_T], Tool[TOOL_T]]:
        """Customized decorator that adds a function to the tool cog object as a tool
        
        Args:
            name (str, None): The name of the tool. If none, it will be the name of the function.
            prefills (list[str], None): Name of the arguments that must be prefilled by Python script but not by agent.
        """
        def decorator(func: TOOL_T) -> Tool[TOOL_T]:
            func_name = name if name else func.__name__
            
            if func_name not in self.tool_names:
                self.tool_names.append(func_name)
                
                tool: Tool[TOOL_T] = Tool(func, name=func_name, prefills_list=prefills)
                self.tools.append(tool)
                
                self.tool_schemas.append(tool.schema)
                
            return tool
        
        return decorator
    
    def show(self):
        print(f"Cog name: {self.name}")
        print(f"Cog tool names: {self.tool_names}")
        print(f"Cog tools: {self.tools}")
        schemas_text = json.dumps(self.tool_schemas, indent=2, ensure_ascii=False)
        print(f"Cog tool schemas:\n{schemas_text}")
