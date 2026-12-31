# Inference
from ollama import AsyncClient, ChatResponse

# Annotations
from typing import AsyncIterator

# Async
import asyncio

# Tools
from code_mode_agent.tools.registry import (
    get_list_tools_schema, execute_tool_schema, tool_caller,
    execute_tool
)

# Extras
import json
from pprint import pprint

class OLLAMA:
    def __init__(self) -> None:
        self.ollama_client=AsyncClient()

    async def converse(self, model:str, system:str, messages: list[dict], query: str, options:dict, think:bool|str=False, tools:list|None=None, max_iterations: int=5):
        try:
            token_input=0
            token_cached_input=0
            token_output=0

            conversation=[{"role":"system", "content":system}, *messages, {"role":"user", "content":query}]

            for value in range(max_iterations+1):
                print(f"[ITERATION]: {value+1}")

                if value>=max_iterations:
                    # print([f"{tool['tool_name']}->{tool['content']}" for tool in conversation if tool["role"]=="tool"])
                    tool_responses="\n\n".join([f"{tool['tool_name']}->{tool['content']}" for tool in conversation if tool["role"]=="tool"])
                    request_messages=[
                        {"role":"system", "content": system+"The tool loop budget has been exhausted. All tools have been disabled. You must answer with the information you have. If the information is insufficient, acknowledge it."},
                        *messages,
                        {"role":"user", "content":f"{query}\nThe tool responses are {tool_responses.strip()}.\nThe tool loop budget has been exhausted so generate me a final answer."}
                    ]
                    # pprint(request_messages)
                response: AsyncIterator[ChatResponse]=await self.ollama_client.chat(
                    model=model,
                    messages=conversation if value<max_iterations else request_messages,
                    tools=tools if value<max_iterations else None,
                    think=think,
                    stream=True,
                    options=options
                )

                thinking_response=str()
                assistant_response=str()

                tool_calls=[]

                done=False
                done_reason=None

                async for chunk in response:
                    msg=chunk.message

                    if msg.thinking:
                        thinking_response+=msg.thinking
                        yield {"type":"thinking", "content":msg.thinking}

                    if msg.content:
                        assistant_response+=msg.content
                        yield {"type":"token", "content":msg.content}

                    if msg.tool_calls:
                        tool_calls.extend(msg.tool_calls)

                    if chunk.done:
                        done=chunk.done
                        done_reason=chunk.done_reason

                    token_input+=chunk.prompt_eval_count or 0
                    token_cached_input+=getattr(chunk, "prompt_eval_cached_count", None) or 0
                    token_output+=chunk.eval_count or 0

                if tool_calls:
                    HITL_FUNCTIONS={}
                    tool_assistant_response={"role":"assistant", "content":assistant_response, "tool_calls":[{"function": {"name": tool.function.name, "arguments": tool.function.arguments}} for tool in tool_calls]}
                    # if thinking_response:
                        # tool_assistant_response["thinking"]=thinking_response
                    conversation.append(tool_assistant_response)
                    
                    for index, tool_call in enumerate(tool_calls):
                        name=tool_call.function.name
                        args=tool_call.function.arguments
                        
                        yield {"type":"tool_exec", "tool_name":name, "args":args}
                        result=await tool_caller(name=name, arguments=args)
                        if isinstance(result, dict) and "type" in result and result["type"]=="approval":
                            HITL_FUNCTIONS[f"{args["function_name"]}_{index}"]=args["arguments"]
                            yield result
                        else:
                            conversation.append({"role":"tool", "tool_name":name, "content":json.dumps(result, default=str)})
                        # pprint(conversation)
                        yield {"type":"tool", "tool_name": name, "result":result, "usage":{"input":token_input, "cached":token_cached_input, "output":token_output}}
                    else:
                        if HITL_FUNCTIONS:
                            yield {"type":"HITL", "query":query, "thinking":thinking_response, "response": assistant_response, "HITL":HITL_FUNCTIONS, "done":done, "done_reason":done_reason, "usage":{"input":token_input, "cached":token_cached_input, "output":token_output}}
                            pprint(conversation)
                            return
                else:
                    break
            yield {"type":"done", "query":query, "thinking":thinking_response, "response": assistant_response, "done":done, "done_reason":done_reason, "usage":{"input":token_input, "cached":token_cached_input, "output":token_output}}
                    
        except Exception as e:
            yield {"type":"error", "error":str(e), "query":query, "thinking":thinking_response, "response": assistant_response, "done":done, "done_reason":done_reason, "usage":{"input":token_input, "cached":token_cached_input, "output":token_output}}
            return
        except KeyboardInterrupt as e:
            yield {"type":"error", "error":str(e), "query":query, "thinking":thinking_response, "response": assistant_response, "done":done, "done_reason":done_reason, "usage":{"input":token_input, "cached":token_cached_input, "output":token_output}}
            return

async def ollama_model_selector(name: str):
    tools=[get_list_tools_schema(), execute_tool_schema]
    model={
        "granite4.2:3b": {
            "think":"low",
            "tools": tools,
            "options": {"num_ctx":8_192}
        },
        "lfm3:1.7b-nvfp4": {
            "think":True,
            "tools":tools,
            "options": {"num_ctx":32_768, "temperature":0.4}
        },
        "bonsai-2": {
            "think":True,
            "tools":tools,
            "options": {"num_ctx":32_768}
        },
        "bonsai-2:4b": {
            "think":True,
            "tools":tools,
            "options": {"num_ctx":32_768}
        },
        "default": {
            "tools":None,
            "options": {"num_ctx":8_192}
        }
    }

    if name in model:
        return model[name]
    else:
        return model["default"]

async def main():
    inference_provider=OLLAMA()
    # model="lfm3:1.7b-nvfp4"
    # model="granite4.2:3b"
    model="bonsai-2"

    print()

    response=inference_provider.converse(
        model=model,
        system="Your name is Maya. You are a tool call tester agent. Call the tools requested by the user and test it with any values. Ask the user for which tool to test, if the user hasn't specified.",
        messages=[],
        query="Hi",
        **await ollama_model_selector(model),
        max_iterations=20
    )
    debug=True
    async for chunk in response:
        # print(chunk)
        response_type=chunk["type"]
        match response_type:
            case "thinking":
                if debug:
                    print(f"\033[36m{chunk['content']}\033[0m", end="", flush=True)

            case "token":
                print(chunk["content"], end="", flush=True)

            case "tool_exec":
                if debug:
                    print()
                    print(f"[TOOL EXEC]-> {chunk}")

            case "tool":
                print(f"[TOOL CALL]-> {chunk}")

            case "done":
                print()
                print(chunk)

            case "error":
                print(f"[ERROR]-> {chunk}")

    # print(get_list_tools_schema())
    # print(await execute_tool(function_name="add", arguments={}))
    # print(await execute_tool(function_name="add", arguments={"c":10}))
    # print(await execute_tool(function_name="add", arguments={"a":10}))
    # print(await execute_tool(function_name="add", arguments={"a":10, "b":10, "c":20}))
    # print(await execute_tool(function_name="add", arguments={"a":10, "b":10}))
    # print(await execute_tool(function_name="add", arguments={"b":10, "c":20}))
    # print(await execute_tool(function_name="add", arguments={"b":"a", "c":0}))
if __name__=="__main__":
    asyncio.run(main())