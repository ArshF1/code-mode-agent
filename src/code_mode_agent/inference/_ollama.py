# Inference
from ollama import AsyncClient, ChatResponse

# Annotations
from typing import AsyncIterator

# Async
import asyncio

# Tools
from code_mode_agent.tools.maths import add
from code_mode_agent.tools.registry import (
    list_tools, list_tools_schema,
    execute_tool, execute_tool_schema
)

# Extras
import inspect
import json
from pprint import pprint

class INFERENCE_PROVIDER:
    def __init__(self) -> None:
        self.ollama_client=AsyncClient()

    async def converse(self, model:str, system:str, messages: list[dict], query: str, tools:list|None=None, max_iterations: int=5):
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
                    pprint(request_messages)
                response: AsyncIterator[ChatResponse]=await self.ollama_client.chat(
                    model=model,
                    messages=conversation if value<max_iterations else request_messages,
                    tools=tools if value<max_iterations else None,
                    stream=True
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
                    for tool_call in tool_calls:
                        name=tool_call.function.name
                        args=tool_call.function.arguments
                        
                        yield {"type":"tool_exec", "tool_name":name, "args":args}
                        conversation.append({"role":"assistant", "content":assistant_response, "tool_calls":[{"function": {"name": name, "arguments": args}}]})
                        result=await tool_caller(name=name, arguments=args)
                        conversation.append({"role":"tool", "tool_name":name, "content":json.dumps(result, default=str)})
                        # pprint(conversation)
                        yield {"type":"tool", "tool_name": name, "result":result, "usage":{"input":token_input, "cached":token_cached_input, "output":token_output}}
                else:
                    break
            pprint(conversation)
            yield {"type":"done", "query":query, "thinking":thinking_response, "response": assistant_response, "done":done, "done_reason":done_reason, "usage":{"input":token_input, "cached":token_cached_input, "output":token_output}}
                    
        except Exception as e:
            yield {"type":"error", "error":str(e), "query":query, "thinking":thinking_response, "response": assistant_response, "done":done, "done_reason":done_reason, "usage":{"input":token_input, "cached":token_cached_input, "output":token_output}}
            return

async def tool_caller(name: str, arguments: dict):
    function={
        "list_tools":list_tools,
        "execute_tool":execute_tool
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

async def main():
    inference_provider=INFERENCE_PROVIDER()
    response=inference_provider.converse(
        model="lfm3:1.7b-nvfp4",
        system="Your name is Maya. You have access to list_tools. It takes in specific categories and lists the functionalities for that category.",
        messages=[{"role":"user", "content":"What is your name?"}, {"role":"assistant", "content":"My name is Maya"}],
        query="What is 7262+292?",
        tools=[list_tools_schema, execute_tool_schema],
        max_iterations=20
    )
    async for chunk in response:
        # print(chunk)
        response_type=chunk["type"]
        match response_type:
            case "thinking":
                # print(chunk["content"], end="", flush=True)
                ...
                
            case "token":
                print(chunk["content"], end="", flush=True)

            case "tool_exec":
                print()
                print(f"[TOOL]-> {chunk}")

            case "tool":
                print(f"[TOOL CALL]-> {chunk}")

            case "done":
                print()
                # print(chunk)

            case "error":
                print(f"[ERROR]-> {chunk}")

if __name__=="__main__":
    asyncio.run(main())