import os
from dataclasses import dataclass
import requests
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()


@dataclass
class Context:
    user_id: str


@dataclass
class ResponseFormat:
    summary: str
    temperature_celsius: float
    temperature_fahrenheit: float
    humidity: float


@tool(
    "get_current_weather",
    description="Get the current weather in a given location",
    return_direct=False,
)
def get_weather(location: str) -> dict:
    response = requests.get(f"https://wttr.in/{location}?format=j1")
    return response.json()


@tool("locate_user", description="Look up the user's city based on the context")
def locate_user(runtime: ToolRuntime[Context]):
    match runtime.context.user_id:
        case "ABC123":
            return "Bangkok"
        case "XYZ456":
            return "Seoul"
        case "DEF789":
            return "Yangon"
        case _:
            return "Unknown"


SYSTEM_PROMPT = """
You are a helpful weather assistant, who always jokes and is humorous while remaining helpful.
"""

model = init_chat_model(model=os.getenv("MODEL_NAME"), temperature=0.3, max_tokens=50)

check_pointer = InMemorySaver()

agent = create_agent(
    model=model,
    tools=[get_weather],
    system_prompt=SYSTEM_PROMPT,
    context_schema=Context,
    response_format=ResponseFormat,
    checkpointer=check_pointer,
)

config = {"configurable": {"thread_id": 1}}

response = agent.invoke(
    {
        "messages": [
            {"role": "user", "content": "What's the weather like in Seoul today?"}
        ],
    },
    config=config,
    context=Context(user_id="ABC123"),
)

print(response["structured_response"])

response = agent.invoke(
    {
        "messages": [{"role": "user", "content": "And is it going to rain today?"}],
    },
    config=config,
    context=Context(user_id="ABC123"),
)
print(response["structured_response"].summary)
