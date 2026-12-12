from ollama import AsyncClient, ChatResponse
from collections.abc import AsyncIterator

import asyncio
import json
import inspect

from pprint import pprint

from code_mode_agent.tools.maths import add
from code_mode_agent.sandbox import Sandbox, AsyncMonty

class Provider:
    def __init__(self):
        self.async_client=AsyncClient()
        pool=AsyncMonty(min_processes=1, max_processes=4, pre_warm=2, stream_async_calls=True, checkout_timeout=10, request_timeout=20)
        tools={"add":add}
        self.sandbox=Sandbox(pool=pool, tools=tools)

        self.model_mapper={
            "lfm3:1.7b-nvfp4":{"think":True, "tools":[self.sandbox.execute], "options":{"num_ctx":16384}}
        }
        self.SYSTEM_PROMPT="Your name is Maya. Use the execute tool for executing python codes. The functions that are already available are add(a: int, b: int)-> dict"
        self.messages=[{"role":"system", "content":self.SYSTEM_PROMPT}]
    
    async def tool_caller(self, name: str, **arguments):
        function={
            "execute": self.sandbox.execute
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
    
    async def converse(self, model: str="lfm3:1.7b-nvfp4"):
        await self.sandbox.start()
        output_tokens=0
        input_tokens=0
        tool_active=False

        show_thinking=False

        while True:
            if not tool_active:
                if input_tokens>0 or output_tokens>0:
                    print()
                    print({"input_tokens":input_tokens, "output_tokens":output_tokens})
                output_tokens=0
                input_tokens=0
                query=input("\nuser: ")
                match query:
                    case "/bye" | "/exit":
                        await self.sandbox.close()
                        break
                        
                    case "/memory":
                        pprint(self.messages)
                        continue
                    
                    case "/clear":
                        self.messages.clear()
                        self.messages.append({"role":"system", "content":self.SYSTEM_PROMPT})
                        print("Memory cleared!")
                        continue
                    
                    case "/cmd":
                        print("/bye or /exit -> exits the conversation\n"
                              "/memory       -> shows the conversation context\n"
                              "/clear        -> clears the conversation history")
                        continue

                    case _:
                        self.messages.append({"role":"user", "content":query})
                        print("assistant: ", end="", flush=True)

            response: AsyncIterator[ChatResponse]=await self.async_client.chat(
                model=model,
                messages=self.messages,
                stream=True,
                **self.model_mapper[model]
            )

            assistant_response=""

            tools=[]
            async for res in response:
                thinking=res.message.thinking
                content=res.message.content
                tool_calls=res.message.tool_calls
                prompt_eval_count=res.prompt_eval_count
                eval_count=res.eval_count
                done=res.done
                done_reason=res.done_reason

                if thinking and show_thinking:
                    print(f"\033[36m{thinking}\033[0m", end="", flush=True)

                if content:
                    print(content, end="", flush=True)
                    assistant_response+=content

                if tool_calls:
                    tools.extend(tool_calls)
                
                if done:
                    self.messages.append({"role":"assistant", "content":assistant_response, "tool_calls":[{
                        "function": {
                            "name":tool.function.name,
                            "arguments":tool.function.arguments
                        }
                        for tool in tools
                    }] if tools else None})
                    # print(f"\ndone reason-> {done_reason}")
                    input_tokens+=prompt_eval_count or 0
                    output_tokens+=eval_count or 0
                    break

            tool_active=bool(tools)
            if tools:
                for tool in tools:
                    name=tool.function.name
                    arguments=tool.function.arguments
                    result=await self.tool_caller(name, **arguments)
                    print(f"{name}:{arguments}->{result}")
                    self.messages.append({"role":"tool", "tool_name":name, "content":json.dumps(result)})
            # print({"prompt_count":prompt_eval_count, "output_count":eval_count})

async def main():
    provider=Provider()
    await provider.converse()
    # await provider.tool_caller("add", a=4, b=2)

if __name__=="__main__":
    asyncio.run(main())