import base64
import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="http://192.168.1.29:8888/v1",
    api_key= os.getenv("API_KEY")
)

st.title("My Image Describer")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


prompt = st.chat_input(placeholder="Ask anything", accept_file=True, file_type=['jpg', 'jpeg', 'png'])

if prompt:
    user_content = []
    if prompt.text:
        user_content.append({
            "type": "text",
            "text": prompt.text
        })
    if prompt.files:
        for uploaded_file in prompt.files:
            if uploaded_file.type.startswith("image/"):
                img_b64 = base64.b64encode(uploaded_file.getvalue()).decode()
                user_content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data: {uploaded_file.type};base64,{img_b64}"
                    }
                })

    st.session_state.messages.append({"role": "user", "content": user_content})

    with st.chat_message("user"):
        if prompt.text:
            st.markdown(prompt.text)
        if prompt.files:
            for uploaded_file in prompt.files:
                st.image(uploaded_file, caption=uploaded_file.name)

    with st.chat_message("assistant"):
        stream = client.chat.completions.create(
            model="unsloth/Qwen3.5-9B-GGUF:BF16",
            messages=st.session_state.messages,
            stream=True
        )
        response = st.write_stream(stream)

    st.session_state.messages.append({"role": "assistant", "content": response})