from dotenv import load_dotenv
import os
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware

load_dotenv()

agent = create_agent(
    model=os.getenv("MODEL_NAME"),
    middleware=[
        SummarizationMiddleware(
            model=os.getenv("MODEL_NAME"),
            max_token_before_summarization=100,
            messages_to_keep=20,
            summary_prompt="Summarize the following conversation in a concise manner, keeping the most important information and context. The summary should be no more than 50 words.",
        )
    ],
)


response = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Tell me about how France won the 2018 FIFA World Cup, including key players and moments.",
            }
        ]
    }
)

print(response["messages"][-1].content)
