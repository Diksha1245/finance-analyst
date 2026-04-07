# agents/llm_client.py
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from config.settings import settings


def get_llm(temperature: float = 0.1) -> OllamaLLM:
    """Return a configured Ollama LLM instance."""
    return OllamaLLM(
        base_url=settings.OLLAMA_BASE_URL,
        model=settings.LLM_MODEL,
        temperature=temperature,
    )


def llm_call(system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
    """Simple wrapper for a single LLM call."""
    llm = get_llm(temperature)
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    chain = prompt | llm
    result = chain.invoke({"input": user_prompt})
    return result if isinstance(result, str) else result.content
