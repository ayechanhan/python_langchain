from dataclasses import dataclass
from time import time
from dotenv import load_dotenv
import os

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.messages import HumanMessage, AIMessage, SystemMessage

load_dotenv()


class Hook(AgentMiddleware):

    def __init__(self):
        super().__init__()
        self.start_time = 0.0

    def before_agent_call(self, state: AgentState, runtime):
        self.start_time = time()
        print("Agent call started.")

    def before_model_call(self, state: AgentState, runtime):
        print("Model call started.")

    def after_agent_call(self, state: AgentState, runtime):
        print(
            f"Agent call finished. Total time: {time() - self.start_time:.2f} seconds."
        )


agent = create_agent(
    model=os.getenv("MODEL_NAME"),
    middleware=[Hook()],
)

response = agent.invoke(
    {
        "messages": [
            SystemMessage(content="You are a helpful assistant."),
            HumanMessage(content="Who is Kylian Mbappe?"),
        ]
    }
)

print(response["messages"][-1].content)
