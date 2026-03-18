from dataclasses import dataclass
from dotenv import load_dotenv
import os

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.agents.middleware import ModelRequest, ModelResponse, wrap_model_call
from langchain.messages import HumanMessage, AIMessage, SystemMessage

load_dotenv()

basic_model = init_chat_model(
    model=os.getenv("MODEL_NAME"), temperature=0.1, max_tokens=50
)
advanced_model = init_chat_model(
    model=os.getenv("MODEL_NAME"), temperature=0.7, max_tokens=100
)


@wrap_model_call
def dynamic_model_selection(request: ModelRequest, handler) -> ModelResponse:
    message_count = len(request.state["messages"])

    if message_count < 3:
        model = basic_model
    else:
        model = advanced_model

    request.override(model=model)

    return handler(request)


agent = create_agent(
    model=basic_model,
    middleware=[dynamic_model_selection],
)

response = agent.invoke(
    {
        "messages": [
            SystemMessage(content="You are a helpful assistant."),
            HumanMessage(content="Does hesitation lead to defeat?"),
        ]
    }
)

print(response["messages"][-1].content)
print(f"Model used: {response['messages'][-1].response_metadata['model_name']}")
