# Inference imports
from code_mode_agent.inference._ollama import OLLAMA, ollama_model_selector

# Async imports
import asyncio

class CHAT:
    def __init__(self) -> None:
        self.ollama=OLLAMA()

        self.PROVIDER={
            "ollama": {"function":self.ollama, "selector":ollama_model_selector},
            "aws":{"function":"", "selector":""}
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
        provider="ollama", model="bonsai-2",
        system="You are maya", messages=[], query="What is the weather in Lucknow",
        max_iterations=20
    ):
        match chunk["type"]:
            case "tool_exec":
                print(chunk)

            case "tool":
                print(chunk)
            
            case "done":
                print(chunk["response"])

if __name__=="__main__":
    asyncio.run(main())
