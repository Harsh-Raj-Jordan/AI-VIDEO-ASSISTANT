# core/llm.py
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

def get_llm(temperature: float = 0.3) -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in environment / .env")

    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    kwargs = {
        "model": model,
        "api_key": api_key,
        "temperature": temperature,
    }
    if any(token in model.lower() for token in ("gpt-oss", "qwen", "deepseek")):
        kwargs["reasoning_format"] = "hidden"
        kwargs["reasoning_effort"] = "low"

    return ChatGroq(**kwargs)