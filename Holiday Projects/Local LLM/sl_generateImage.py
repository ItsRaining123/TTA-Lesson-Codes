import base64
import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="http://127.0.0.1:8888/v1",
    api_key=os.getenv("API_KEY")
)

st.title("My Image Generator")

if "messages" not in st.session_state:
    st.session_state.messages = []

# User messages hold the prompt text, assistant messages hold the image bytes
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            st.image(msg["content"])

prompt = st.chat_input(placeholder="Describe the image you want")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Generating image..."):
            result = client.images.generate(
                model="unsloth/Z-Image-GGUF",
                prompt=prompt,
                size="1024x1024",
                response_format="b64_json",
            )
        image_bytes = base64.b64decode(result.data[0].b64_json)
        st.image(image_bytes)
        st.download_button("Download image", image_bytes, file_name="image.png", mime="image/png")

    st.session_state.messages.append({"role": "assistant", "content": image_bytes})
