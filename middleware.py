from dataclasses import dataclass
from dotenv import load_dotenv
import os

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, ModelResponse, dynamic_prompt

load_dotenv()


@dataclass
class Context:
    user_role: str


@dynamic_prompt
def get_user_role_prompt(request: ModelRequest):
    user_role = request.runtime.context.user_role

    base_prompt = "You are very helpful and very concise assistant."

    match user_role:
        case "admin":
            return f"{base_prompt} Provide detailed and technical explanations."
        case "employee":
            return f"{base_prompt} Provide clear and practical explanations."
        case "customer":
            return f"{base_prompt} Provide simple and easy-to-understand explanations."
        case _:
            return base_prompt


agent = create_agent(
    model=os.getenv("MODEL_NAME"),
    middleware=[get_user_role_prompt],
    context_schema=Context,
)

response = agent.invoke(
    {"messages": [{"role": "user", "content": "Explain what is MCP server?"}]},
    context=Context(user_role="customer"),
)

print(response["messages"][-1].content)
