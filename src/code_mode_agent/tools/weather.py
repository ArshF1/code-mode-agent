from .registry import tool

@tool(category="weather")
async def get_weather(city: str):
    return {
        "city":city,
        "max_temp":20,
        "min_temp":9,
        "unit":"celcius"
    }