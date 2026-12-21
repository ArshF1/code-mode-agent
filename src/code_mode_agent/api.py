# API
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse

# API runner
import uvicorn

# Valuations
from pydantic import BaseModel

app=FastAPI(
    title="code-mode-agent",
    description="API with multi user support"
)

class chat_payload(BaseModel):
    user_id: str
    chat_id: str
    model: str="lfm3:1.7b-nvfp4"
    system: str
    messages: list[dict[str, str|list[dict[str, str]]]]=[]
    query: str
    max_iterations: int=20

@app.get("/")
async def greet():
    return JSONResponse(
        content={"msg":"Hello user"},
        status_code=200
    )

if __name__=="__main__":
    uvicorn.run(app, host="0.0.0.0", port=8942)
