import base64
import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="http://127.0.0.1:8888/v1",
    api_key= os.getenv("API_KEY")
)

st.title("My Image Describer")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


if prompt:
    st.session_state.messages.append({"role": "user", "content": user_content})

    with st.chat_message("user"):
        if prompt.text:
            st.markdown(prompt.text)
        if prompt.files:
            for uploaded_file in prompt.files:
                st.image(uploaded_file, caption=uploaded_file.name)

    with st.chat_message("assistant"):
        stream = client.chat.completions.create(
            model="unsloth/Qwen3.5-9B-GGUF:UD-IQ2_XXS",
            messages=st.session_state.messages,
            stream=True
        )
        response = st.write_stream(stream)

    st.session_state.messages.append({"role": "assistant", "content": response})