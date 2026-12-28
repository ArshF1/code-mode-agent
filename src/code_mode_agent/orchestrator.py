# Inference imports
from code_mode_agent.inference._ollama import OLLAMA, ollama_model_selector
from code_mode_agent.inference._aws import BEDROCK

# Async imports
import asyncio

class CHAT:
    def __init__(self) -> None:
        self.ollama=OLLAMA()
        self.aws=BEDROCK()

        self.PROVIDER={
            "ollama": {"function":self.ollama, "selector":ollama_model_selector},
            "aws":{"function":self.aws, "selector":""}
        }

    async def converse(self, provider: str, model: str, system: str, messages: list[dict], query: str, max_iterations:int=20):
        async for chunk in self.PROVIDER[provider]["function"].converse(
            model=model,
            system=system,
            messages=messages,
            query=query,
            **await self.PROVIDER[provider]["selector"](name=model),
            max_iterations=max_iterations
        ):
            yield chunk

async def main():
    chat=CHAT()
    async for chunk in chat.converse(
        provider="ollama", model="bonsai-2:4b",
        system="You are maya. You have access to certain tools. Use them as per the user request. " \
        "For list_tools functions, check the enum values supported. If the request can be fulfilled, then only call list_tools else acknowledge the user.",
        messages=[],
        query="Do you have access to any email tool",
        max_iterations=20
    ):
        match chunk["type"]:
            case "thinking":
                print(f"\033[36m{chunk['content']}\033[0m", end="", flush=True)

            case "tool_exec":
                print(chunk)

            case "tool":
                print(chunk)

            case "HITL":
                print(f"[HITL]: {chunk}")
            case "done":
                print(chunk["response"])
                print(chunk["usage"])

if __name__=="__main__":
    asyncio.run(main())
