import inspect
from typing import Callable, Literal

from pprint import pprint

import asyncio

# Tools

TOOL_REGISTRY={}

def tool(category: str, name: str|None=None):
    def decorator(func: Callable):
        tool_name=name or func.__name__
        signature=inspect.signature(func)

        arguments={}

        for arg_name, param in signature.parameters.items():
            arguments[arg_name]={
                "type": inspect.formatannotation(param.annotation) if param.annotation!=inspect.Parameter.empty else "Any",
                "required": param.default==inspect.Parameter.empty,
                "default":param.default if param.default!=inspect.Parameter.empty else None
            }
        # print(arguments)
        if category not in TOOL_REGISTRY.keys():
            TOOL_REGISTRY[category]={}
        TOOL_REGISTRY[category][tool_name]={
            "name":tool_name,
            "signature":signature,
            "category":category,
            "description":inspect.getdoc(func) or "",
            "arguments":arguments,
            "function":func
        }

        return func
    return decorator

@tool(category="arithmetic")
def add(a: int, b: float=0.0):
    """This function adds two values"""
    return a+b

@tool(category="weather")
def get_weather(city: str):
    return {
        "city":city,
        "max_temp":20,
        "min_temp":9,
        "unit":"celcius"
    }

@tool(category="arithmetic")
def multiply(a: int, b: float=0.0):
    """This function multiplies two values"""
    return a*b

def list_tools(category: Literal["arithmetic"]):
    return "\n\n".join(
        f"function_name: {item['name']}\narguments: {item['signature']}\n"
        f"{item['description']}"
        for cat, tools in TOOL_REGISTRY.items()
        if category is None or cat == category
        for item in tools.values()
    )

list_tools_schema={
    "type": "function",
    "function": {
        "name": "list_tools",
        "description":"Discover available tools by category",
        "parameters": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": "Category of tools to discover",
                    "enum":list(TOOL_REGISTRY.keys())
                }
            },
            "required":["category"]
        }
    }
}

async def execute_tool(function_name: str, arguments: dict):
    name=function_name
    function={
            "get_weather":get_weather,
            "add":add,
            "multiply":multiply
        }
    if name not in function:
        return f"'{name}' not available"
    
    if inspect.iscoroutinefunction(function[name]):
        result=function[name](**arguments)
    else:
        result=await asyncio.to_thread(
            function[name], **arguments
        )
    
    try:
        if inspect.isawaitable(result):
            result=await result
        return result
    except Exception as e:
        return (str(e))

execute_tool_schema={
    "type": "function",
    "function": {
        "name": "execute_tool",
        "description":"Execute the function",
        "parameters": {
            "name": "object",
            "properties": {
                "function_name": {
                    "type": "string",
                    "description": "The name of the function to execute"
                },
                "arguments": {
                    "type":"object",
                    "description": "Object of the arguments to execute the function with"
                }
            },
            "required":["name", "arguments"]
        }
    }
}

# print(list_tools("arithmetic"))