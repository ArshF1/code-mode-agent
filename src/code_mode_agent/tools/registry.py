import inspect
from typing import Callable, Literal

from pprint import pprint

import asyncio

from pydantic import validate_call, ValidationError

TOOL_REGISTRY={}
function={}

def tool(category: str, name: str|None=None):
    def decorator(func: Callable):
        tool_name=name or func.__name__
        signature=inspect.signature(func)

        function[tool_name]=validate_call(func)

        arguments={}
        internal_parameters = {"approval"}

        for arg_name, param in signature.parameters.items():
            if arg_name in internal_parameters:
                continue
            arguments[arg_name]={
                "type": inspect.formatannotation(param.annotation) if param.annotation!=inspect.Parameter.empty else "Any",
                "required": param.default==inspect.Parameter.empty,
                "default":param.default if param.default!=inspect.Parameter.empty else None
            }
        if category not in TOOL_REGISTRY.keys():
            TOOL_REGISTRY[category]={}

        public_signature=signature.replace(parameters=[
                param
                for param in signature.parameters.values()
                if param.name not in internal_parameters
            ])
        
        TOOL_REGISTRY[category][tool_name]={
            "name":tool_name,
            "signature":public_signature,
            "internal_signature":signature,
            "category":category,
            "description":inspect.getdoc(func) or "",
            "arguments":arguments,
            "function":func
        }

        return func
    return decorator

@validate_call
async def list_tools(category: Literal["arithmetic", "weather", "email"]):
    return "\n\n".join(
        f"function_name: {item['name']}\narguments: {item['signature']}\n"
        f"{item['description']}"
        for cat, tools in TOOL_REGISTRY.items()
        if category is None or cat == category
        for item in tools.values()
    )

def get_list_tools_schema():
    return {
        "type": "function",
        "function": {
            "name": "list_tools",
            "description": "Discover available tools by category",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Category of tools to discover",
                        "enum": list(TOOL_REGISTRY.keys())
                    }
                },
                "required": ["category"]
            }
        }
    }

@validate_call
async def execute_tool(function_name: str, arguments: dict):
    name=function_name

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
    
    except ValidationError as e:
        errors=e.errors(include_url=False)
        valid_keys=[
            error["loc"][0]
            for error in errors
            if error["loc"] and error["type"]=="missing_argument"
        ]
        # pprint(errors)
        return {
            "error":"Argument validation failed",
            "function_name":function_name,
            "arguments_received":arguments,
            "missing_arguments":valid_keys or None,
            "unexpected_arguments":[{".".join(map(str,error["loc"])):error["msg"]} for error in errors if error["type"]=="unexpected_keyword_argument"] or None,
            "invalid_arguments":[{".".join(map(str,error["loc"])):error["msg"]} for error in errors if error["type"] not in ("missing_argument", "unexpected_keyword_argument")] or None

        }
    except Exception as e:
        return {"error":str(e)}

execute_tool_schema={
    "type": "function",
    "function": {
        "name": "execute_tool",
        "description":"Execute the function",
        "parameters": {
            "type": "object",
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
            "required":["function_name", "arguments"]
        }
    }
}

async def tool_caller(name: str, arguments: dict):
    function={
        "list_tools":list_tools,
        "execute_tool":execute_tool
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
    except ValidationError as e:
        return e.errors(include_url=False, include_input=False)
    except Exception as e:
        return (e, str(e))

if __name__=="__main__":
    ...

