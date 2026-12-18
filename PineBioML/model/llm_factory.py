import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from dotenv import load_dotenv

def get_llm(model_name: str = "gpt-4o-mini", temperature: float = 0.0, max_tokens: int = 1500,
            timeout_seconds: float = None, max_retries: int = None) -> ChatOpenAI:
    """
    Centralized factory for instantiating the LLM. 
    Supports gracefully falling back to a local Ollama instance 
    if the OpenAI quota is exhausted, configured via .env.
    """
    # Ensure env variables are loaded
    load_dotenv()

    # Determine provider (default to openai)
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    overrides = {}
    if timeout_seconds is not None:
        import math
        import httpx
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError('Model timeout must be a positive finite number of seconds')
        overrides['timeout'] = httpx.Timeout(timeout_seconds, connect=min(10.0, timeout_seconds))
    if max_retries is not None:
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError('Model retry count must be a nonnegative integer')
        overrides['max_retries'] = max_retries

    if provider == "ollama":
        # Fallback to local Ollama via OpenAI compatibility layer
        local_model = os.getenv("OLLAMA_MODEL", "llama3:8b").strip()
        base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1").strip()
        
        return ChatOpenAI(
            model_name=local_model,
            temperature=temperature,
            api_key="ollama", # placeholder needed for the client
            base_url=base_url,
            max_tokens=max_tokens,
            **{'timeout': 180.0, 'max_retries': 2, **overrides}
        )
    else:
        # Default behavior: OpenAI standard models
        return ChatOpenAI(
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            **overrides
        )

def get_embeddings():
    """
    Centralized factory for instantiating Embeddings.
    Defaults to OpenAIEmbeddings, but falls back to OllamaEmbeddings if configured.
    """
    load_dotenv()
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()

    if provider == "ollama":
        from langchain_community.embeddings import OllamaEmbeddings
        local_model = os.getenv("OLLAMA_MODEL", "llama3.1:8b").strip()
        # Note: OllamaEmbeddings uses base_url instead of openai's target.
        # It defaults to http://localhost:11434 but can be changed.
        base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").replace("/v1", "")
        return OllamaEmbeddings(model=local_model, base_url=base_url)
    else:
        return OpenAIEmbeddings()
