from fastapi import FastAPI
from langserve import add_routes
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama


app = FastAPI(
    title="LangChain with Ollama LLaMA 3.2 API",
    description="API using LangChain + Ollama (LLaMA 3.2 3B)",
    version="1.0.0",
)

# Prompt template
prompt = ChatPromptTemplate.from_template(
    "Write me a poem about {input} with 100 words."
)

# Ollama chat model
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0,
)

# LangServe route
# prompt | llm creates an endpoint that first 
# formats the prompt and then calls the LLM
add_routes(
    app,
    prompt | llm,
    path="/llama3.2"
)
