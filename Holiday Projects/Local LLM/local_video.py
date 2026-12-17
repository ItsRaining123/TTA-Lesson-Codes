import os
import time

import httpx
from dotenv import load_dotenv

load_dotenv()

studio = httpx.Client(
    base_url="http://192.168.100.12:8888", headers={"Authorization": "Bearer " + os.getenv("API_KEY")}, timeout=None
)

job = call("POST", "/v1/videos", json={"model": "unsloth/Wan2.2-TI2V-5B-GGUF", "prompt": ""}).json()