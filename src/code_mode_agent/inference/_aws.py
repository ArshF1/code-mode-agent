# Inference provider
import boto3

# Async
import asyncio

class BEDROCK:
    def __init__(self) -> None:
        self.client=boto3.client("bedrock-runtime", region_name="ap-south-1")

    async def converse(self, model:str, system:str, messages: list[dict], query: str, options:dict, think:bool|str=False, tools:list|None=None, max_iterations: int=5):
        try:
            ...
        except Exception as e:
            ...
