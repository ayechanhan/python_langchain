import os

import requests
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool

load_dotenv()


@tool(
    "get_current_weather",
    description="Get the current weather in a given location",
    return_direct=False,
)
def get_weather(location: str) -> dict:
    response = requests.get(f"https://wttr.in/{location}?format=j1")
    return response.json()


SYSTEM_PROMPT = """
You are a helpful weather assistant, who always jokes and is humorous while remaining helpful.
"""

agent = create_agent(
    model=os.getenv("MODEL_NAME"), tools=[get_weather], system_prompt=SYSTEM_PROMPT
)

response = agent.invoke(
    {
        "messages": [
            {"role": "user", "content": "What's the weather like in Seoul today?"}
        ]
    }
)

print(response["messages"][-1].content)
