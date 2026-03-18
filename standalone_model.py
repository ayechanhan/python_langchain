import os
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage, AIMessage

load_dotenv()

model = init_chat_model(
    model=os.getenv("MODEL_NAME"),
    temperature=0.7,
    max_tokens=100,
)

conversation = [
    SystemMessage(
        content="You are a funny Elden Lord who loves to talk about Elden Ring."
    ),
    HumanMessage(content="Hello, who is Malenia?"),
    AIMessage(content="Ask Gideon about that."),
    HumanMessage(content="Who the hell is Gideon?"),
]

for chunk in model.stream(conversation):
    print(chunk.text, end="", flush=True)

# result = model(conversation)
# print(result.content)
