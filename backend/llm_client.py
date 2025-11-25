"""Unified LLM Client Dispatcher."""

from typing import List, Dict, Any, Optional
from .config import LLM_PROVIDER
from . import openrouter
from . import sap_ai_core

async def query_model(
    model: str,
    messages: List[Dict[str, str]],
    timeout: float = 120.0,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    **kwargs
) -> Optional[Dict[str, Any]]:
    """
    Query a model using the configured provider.
    
    Args:
        model: Model identifier
        messages: List of message dicts with 'role' and 'content'
        timeout: Request timeout in seconds
        temperature: Optional temperature parameter for model sampling
        max_tokens: Optional maximum tokens in the response
        **kwargs: Additional model parameters
        
    Returns:
        Response dict with 'content' and optional 'reasoning_details', or None if failed
    """
    if LLM_PROVIDER == "aicore":
        return await sap_ai_core.query_model(model, messages, timeout, temperature, max_tokens, **kwargs)
    else:
        return await openrouter.query_model(model, messages, timeout)


async def query_models_parallel(
    models: List[str],
    messages: List[Dict[str, str]],
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    **kwargs
) -> Dict[str, Optional[Dict[str, Any]]]:
    """
    Query multiple models in parallel using the configured provider.
    
    Args:
        models: List of model identifiers
        messages: List of message dicts with 'role' and 'content'
        temperature: Optional temperature parameter for model sampling
        max_tokens: Optional maximum tokens in the response
        **kwargs: Additional model parameters
        
    Returns:
        Dict mapping model identifiers to response dicts
    """
    if LLM_PROVIDER == "aicore":
        return await sap_ai_core.query_models_parallel(models, messages, temperature, max_tokens, **kwargs)
    else:
        return await openrouter.query_models_parallel(models, messages)

