# Sandbox
from microsandbox import Sandbox, SandboxAlreadyExistsError

# Async
import asyncio

async def main():
    async with await Sandbox.connect_or_create(
        "agent-sandbox",
        image="python:3.12",
        replace=True,
        ephemeral=True,
        idle_timeout=300,
        cpus=1,
        max_cpus=2,
        memory=256,
        max_memory=512
    ) as sandbox:

        result = await sandbox.shell(
            "ls"
        )

        return {
            "output":result.stdout_text,
            "error": result.stderr_text,
            "exit_code":result.exit_code
        }

if __name__=="__main__":
    result=asyncio.run(main())
    print(result)