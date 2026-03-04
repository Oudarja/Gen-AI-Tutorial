import os
from dotenv import load_dotenv
import streamlit as st
# from langchain.prompts.chat import ChatPromptTemplate
# from langchain.llms import Ollama

from langchain_ollama import ChatOllama



load_dotenv()

os.environ["LANGCHAIN_TRACING_V2"] = "true"

# Initialize LLaMA 3.2 via Ollama
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0,
)

# ai_msg = llm.invoke(messages)

st.title("LangChain Demo with Ollama LLaMA 3.2 3B")

input_text = st.text_input("Search the topic you want:")

if input_text:

    messages = [
        (
            "system",
            "You are a helpful assistant. Please respond to the user's queries.",
        )
        ,
        ("user", f"Question: {input_text}"),
    ]

    result =llm.invoke(messages)
    st.write("Answer:")
    st.write(result.content)
