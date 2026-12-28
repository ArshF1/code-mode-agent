from .registry import tool

# @tool(category="email")
async def send_email(From: str, To: str, subject: str, body: str, approval: None|bool=None):
    if approval is None:
        return {"type":"approval", "status":"approval", "msg":"Approval required"}

    if approval:
        return {"status":"approved", "msg":"Success"}
    return {"status":"rejected", "msg":"Failure"}
