def add(numbers:list[int]=[])-> dict:
    try:
        return {"error":False, "result": sum(numbers)}
    except Exception as e:
        return {"error":True, "result": str(e)}