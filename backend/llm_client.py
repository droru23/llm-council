"""Unified LLM Client Dispatcher."""

from typing import List, Dict, Any, Optional
from .config import LLM_PROVIDER
from . import openrouter
from . import sap_ai_core

async def query_model(
    model: str,
    messages: List[Dict[str, str]],
    timeout: float = 120.0
) -> Optional[Dict[str, Any]]:
    """
    Query a model using the configured provider.
    """
    if LLM_PROVIDER == "aicore":
        return await sap_ai_core.query_model(model, messages, timeout)
    else:
        return await openrouter.query_model(model, messages, timeout)


async def query_models_parallel(
    models: List[str],
    messages: List[Dict[str, str]]
) -> Dict[str, Optional[Dict[str, Any]]]:
    """
    Query multiple models in parallel using the configured provider.
    """
    if LLM_PROVIDER == "aicore":
        return await sap_ai_core.query_models_parallel(models, messages)
    else:
        return await openrouter.query_models_parallel(models, messages)

