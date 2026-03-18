import os
from base64 import b64encode
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model

load_dotenv()

model = init_chat_model(
    model=os.getenv("MODEL_NAME"),
    max_tokens=100,
)

message = {
    "role": "user",
    "content": [
        {"type": "text", "text": "Describe content of this image."},
        {
            "type": "image",
            # "url": "https://e0.365dm.com/26/03/2048x1152/skysports-champions-league_7195819.jpg?20260317213419",
            "base64": b64encode(open("vini.jpeg", "rb").read()).decode("utf-8"),
            "mime_type": "image/jpeg",
        },
    ],
}

response = model.invoke([message])

print(response.content)
