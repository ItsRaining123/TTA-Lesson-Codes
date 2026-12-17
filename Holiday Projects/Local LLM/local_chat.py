import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="http://192.168.1.29:8888/v1",
    api_key= os.getenv("API_KEY_MRLI")
)

response = client.chat.completions.create(
    model="unsloth/Qwen3.5-9B-GGUF:BF16",
    messages=[
        {"role": "user", "content": "Give me two facts about Paris"},
        # {"role": "user", "content": "Name me 3 different cat breeds and give a short description about the breeds"}
    ],
)

# print(response)
print(response.choices[0].message.content) # We take out the message content