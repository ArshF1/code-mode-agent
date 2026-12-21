from .registry import tool

@tool(category="arithmetic")
async def add(a: float, b: float):
    """This function adds two values"""
    try:
        if isinstance(a, (float, int)) and isinstance(b, (float, int)):
            return a+b
        else:
            a=float(a)
            b=float(b)
            return a+b
    except ValueError as e:
        return {"error":True, "result": str(e), "received":f"{a=}, {b=}"}
    except Exception as e:
        return {"error": True, "result": str(e)}

@tool(category="arithmetic")
async def multiply(a: int, b: float=0.0):
    """This function multiplies two values"""
    try:
        if isinstance(a, (float, int)) and isinstance(b, (float, int)):
            return a*b
        else:
            a=float(a)
            b=float(b)
            return a*b
    except ValueError as e:
        return {"error":True, "result": str(e), "received":f"{a=}, {b=}"}
    except Exception as e:
        return {"error": True, "result": str(e)}