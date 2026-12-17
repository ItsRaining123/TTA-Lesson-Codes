import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="",
    api_key=os.getenv("API_KEY")
)

# Reference: https://github.com/QwenLM/Qwen3-TTS/blob/main/README.md
VOICES = ["Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ryan", "Aiden", "Ono_Anna", "Sohee"]
LANGUAGES = ["English", "Chinese", "Japanese", "Korean", "German", "French",
             "Russian", "Portuguese", "Spanish", "Italian"]


if st.button("Generate audio") and text:
    with st.spinner("Generating audio..."):
        speech = client.audio.speech.create(
            model="audio-cpp/audio.cpp-gguf/Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF",
            voice=voice,
            input=text,
            instructions=instructions,
            response_format="mp3",
            # client.audio.speech.create() has no 'language' parameter, so pass it in extra_body
            extra_body={"language": language}
        )
