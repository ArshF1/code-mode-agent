from pydantic_monty import AsyncMonty, CollectString
import asyncio

from collections.abc import Callable

class Sandbox:
    def __init__(self, pool: AsyncMonty, tools: dict[str|Callable]|None=None):
        self.pool=pool
        self.tools=tools
    
    async def start(self):
        await self.pool.__aenter__()

    async def close(self):
        await self.pool.__aexit__(None, None, None)

    async def execute(self, code: str):
        collector=CollectString()
        async with self.pool.checkout() as session:
            try:
                result=await session.feed_run(
                    code=code,
                    external_lookup=self.tools,
                    print_callback=collector
                )
                return {"output":collector.output, "result":result}\
                if result is not None else {"output":collector.output}
            except Exception as e:
                return str(e)

def add(a, b):
    return a+b

def test():
    import os
    print(os.name)
    return os.name

async def main():
    try:
        pool=AsyncMonty(min_processes=1, max_processes=4, pre_warm=2, stream_async_calls=True,request_timeout=20.0, checkout_timeout=10.0)
        sandbox=Sandbox(pool=pool, tools={"add":add, "test":test})
        await sandbox.start()
        while True:
            user_query=input("code-> ").replace("\\n", "\n")
            if user_query=="bye":
                break
            result=await sandbox.execute(code=f'''{user_query}''')
            print(result)
    except KeyboardInterrupt:
        print("Closing the agent!")
    finally:
        await sandbox.close()

if __name__=="__main__":
    asyncio.run(main())
