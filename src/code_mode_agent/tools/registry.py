import inspect
from typing import Callable, Literal

from pprint import pprint

import asyncio

from pydantic import validate_call, ValidationError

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
async def add(a: float, b: float):
    """This function adds two values"""
    try:
        if isinstance(a, (float)) and isinstance(b, (float)):
            return a+b
        else:
            a=float(a)
            b=float(b)
            return a+b
    except ValueError as e:
        return {"error":True, "result": str(e), "received":f"{a=}, {b=}"}
    except Exception as e:
        print(e, type(e))

@tool(category="weather")
async def get_weather(city: str):
    return {
        "city":city,
        "max_temp":20,
        "min_temp":9,
        "unit":"celcius"
    }

@tool(category="arithmetic")
async def multiply(a: int, b: float=0.0):
    """This function multiplies two values"""
    return a*b

@validate_call
async def list_tools(category: Literal["arithmetic"]):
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

@validate_call
async def execute_tool(function_name: str, arguments: dict):
    name=function_name
    function={
            "get_weather":get_weather,
            "add":add,
            "multiply":multiply
        }
    if name not in function:
        return f"'{name}' not available"
    
    try:
        if inspect.iscoroutinefunction(function[name]):
            result=function[name](**arguments)
        else:
            result=await asyncio.to_thread(
                function[name], **arguments
            )
    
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

if __name__=="__main__":
    ...
    # print(asyncio.run(add("2.5", "4.9271")))
    # try:
    #     print(asyncio.run(list_tools(name="2ha")))
    #     ...
    # except ValidationError as e:
    #     print(e.errors(include_url=False, include_input=False))
    # except Exception as e:
    #     print(type(e))
# print(list_tools("arithmetic"))
