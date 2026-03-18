from dotenv import load_dotenv
import os
from langchain.agents import create_agent
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools import create_retriever_tool

load_dotenv()
embeddings = HuggingFaceEmbeddings(model_name=os.getenv("EMBEDDINGS_MODEL_NAME"))

documents = [
    "Man Utd want to keep Bruno Fernandes at Old Trafford this summer - Paper talk and football transfer gossip",
    "Arne Slot has a 'really difficult' task to try and win Reds fans back says Jamie Carragher",
    "Chelsea suffered their joint-heaviest defeat in a two‑legged European tie, losing 8-2 on aggregate and 3-0 on the night to European champions Paris St‑Germain at Stamford Bridge.",
    "Manchester City's season stands on the brink following a demoralising Champions League exit at the hands of familiar foes Real Madrid.",
    "Arsenal face competition for Bayern Munich's Leon Goretzka,",
    "AC Milan are looking at Republic of Ireland forward Troy Parrott with the 24-year-old available for around £25m from AZ Alkmaar in the summer.",
    "Bodo/Glimt's dream run in this season's Champions League may be over, but they bow out with heads held high having made history.",
]

vectorstore = FAISS.from_texts(documents, embeddings)

retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

retriever_tool = create_retriever_tool(
    retriever,
    name="football_news_retriever",
    description="Search for relevant football news from the provided documents.",
)

agent = create_agent(
    model=os.getenv("MODEL_NAME"),
    tools=[retriever_tool],
    system_prompt="You are helpful assistant for football news. Use the retriever to find relevant news.",
)

result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "What are the latest news about Manchester United?",
            }
        ]
    }
)

print(result["messages"][-1].content)
