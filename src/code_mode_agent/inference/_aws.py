# Inference provider
import boto3

# AWS annotations
from typing import cast
from mypy_boto3_bedrock_runtime.client import BedrockRuntimeClient

# Async
import asyncio

# Tools
from code_mode_agent.tools.registry import (
    get_list_tools_schema, execute_tool_schema, tool_caller
)

class BEDROCK:
    def __init__(self) -> None:
        self.aws_client=cast(BedrockRuntimeClient, boto3.client("bedrock-runtime", region_name="ap-south-1"))

    async def converse(self, model:str, system:str, messages: list[dict], query: str, options:dict, think:bool|str=False, tools:list|None=None, max_iterations: int=5):
        try:
            token_input=0
            token_cached_input=0
            token_output=0

            conversation=[*messages, {"role":"user", "content":query}]

            for value in range(max_iterations+1):
                print(f"[ITERATION]: {value+1}")

                if value>=max_iterations:
                    ...

                response=await asyncio.to_thread(
                    self.aws_client.converse_stream,
                    modelId=model,
                    messages=[{"role":msg["role"], "content":[{"text":msg["content"]}]} for msg in conversation],

                )
                response["stream"]
        except Exception as e:
            ...

async def aws_model_selector(name: str):
    tools=[get_list_tools_schema(), execute_tool_schema]
