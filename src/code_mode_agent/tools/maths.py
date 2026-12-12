def add(a: int, b: int)-> int:
    try:
        return {"error":False, "result": a+b}
    except Exception as e:
        return {"error":True, "result": str(e)}