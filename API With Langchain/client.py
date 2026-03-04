import requests

import streamlit as st

def get_ollama_response(input_text):
    response = requests.post("http://localhost:8000/llama3.2/invoke", json={
        "input": {"input": input_text}
    })
    return response.json()["output"]["content"]



# streamlit

st.title("LangChain with Ollama LLaMA 3.2 API")
user_input = st.text_input("Enter a topic for the poem:")   
if st.button("Generate Poem"):
    if user_input:
        poem = get_ollama_response(user_input)
        st.subheader("Generated Poem:")
        st.write(poem)
    else:
        st.warning("Please enter a topic.")