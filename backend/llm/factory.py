"""
AgentForge AI — LLM Factory
Unified interface for multiple LLM providers.
Supports: OpenAI, Groq, Gemini
"""

import logging
from typing import Optional

from langchain_core.language_models import BaseChatModel

from backend.config import Settings, get_settings

logger = logging.getLogger(__name__)


def create_llm(
    settings: Optional[Settings] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> BaseChatModel:
    """
    Factory function to create the correct LLM based on config.
    
    Args:
        settings: Application settings (uses global if not provided)
        temperature: Override default temperature
        max_tokens: Override default max tokens
        
    Returns:
        Configured LangChain ChatModel instance
        
    Raises:
        ValueError: If provider is unsupported or API key is missing
    """
    if settings is None:
        settings = get_settings()

    temp = temperature if temperature is not None else settings.temperature
    tokens = max_tokens if max_tokens is not None else settings.max_tokens

    provider = settings.llm_provider.lower()
    logger.info(f"Initializing LLM: provider={provider}, model={settings.model_name}")

    if provider == "openai":
        return _create_openai(settings, temp, tokens)
    elif provider == "groq":
        return _create_groq(settings, temp, tokens)
    elif provider == "gemini":
        return _create_gemini(settings, temp, tokens)
    else:
        raise ValueError(
            f"Unsupported LLM provider: '{provider}'. "
            "Choose from: openai, groq, gemini"
        )


def _create_openai(settings: Settings, temperature: float, max_tokens: int) -> BaseChatModel:
    """Create OpenAI ChatModel."""
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is not set in environment.")
    
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=settings.openai_api_key,
        streaming=True,
    )


def _create_groq(settings: Settings, temperature: float, max_tokens: int) -> BaseChatModel:
    """Create Groq ChatModel (ultra-fast inference)."""
    if not settings.groq_api_key:
        raise ValueError("GROQ_API_KEY is not set in environment.")
    
    from langchain_groq import ChatGroq

    return ChatGroq(
        model=settings.model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        groq_api_key=settings.groq_api_key,
        streaming=True,
    )


def _create_gemini(settings: Settings, temperature: float, max_tokens: int) -> BaseChatModel:
    """Create Google Gemini ChatModel."""
    if not settings.gemini_api_key:
        raise ValueError("GEMINI_API_KEY is not set in environment.")
    
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.model_name,
        temperature=temperature,
        max_output_tokens=max_tokens,
        google_api_key=settings.gemini_api_key,
    )


def create_embedding_model(settings: Optional[Settings] = None):
    """
    Create embedding model for RAG pipeline.
    Supports: OpenAI, HuggingFace
    """
    if settings is None:
        settings = get_settings()

    provider = settings.embedding_provider.lower()
    logger.info(f"Initializing embeddings: provider={provider}, model={settings.embedding_model}")

    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAI embeddings.")
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.openai_api_key,
        )
    elif provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    else:
        raise ValueError(
            f"Unsupported embedding provider: '{provider}'. "
            "Choose from: openai, huggingface"
        )
