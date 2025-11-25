"""SAP AI Core (Generative AI Hub) client."""

import httpx
import time
from typing import List, Dict, Any, Optional
from .config import (
    SAP_AI_API_URL,
    SAP_AI_DEPLOYMENT_ID,
    SAP_AI_CLIENT_ID,
    SAP_AI_CLIENT_SECRET,
    SAP_AI_AUTH_URL,
    SAP_AI_RESOURCE_GROUP
)

# Token cache
_TOKEN_CACHE = {
    "access_token": None,
    "expires_at": 0
}


async def get_token() -> str:
    """
    Get SAP AI Core OAuth2 token, refreshing if expired.
    """
    global _TOKEN_CACHE
    now = time.time()
    
    if _TOKEN_CACHE["access_token"] and _TOKEN_CACHE["expires_at"] > now + 30:
        return _TOKEN_CACHE["access_token"]
        
    if not SAP_AI_AUTH_URL or not SAP_AI_CLIENT_ID or not SAP_AI_CLIENT_SECRET:
        raise ValueError("SAP AI Core credentials not configured")

    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{SAP_AI_AUTH_URL}/oauth/token",
            data={
                "grant_type": "client_credentials",
                "client_id": SAP_AI_CLIENT_ID,
                "client_secret": SAP_AI_CLIENT_SECRET
            },
            timeout=10.0
        )
        response.raise_for_status()
        data = response.json()
        
        _TOKEN_CACHE["access_token"] = data["access_token"]
        # Default to 1 hour expiration if not provided
        expires_in = data.get("expires_in", 3600)
        _TOKEN_CACHE["expires_at"] = now + expires_in
        
        return _TOKEN_CACHE["access_token"]


async def query_model(
    model: str,
    messages: List[Dict[str, str]],
    timeout: float = 120.0,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    **kwargs
) -> Optional[Dict[str, Any]]:
    """
    Query a model via SAP AI Core Orchestration service.
    
    Args:
        model: Model name to request via orchestration
        messages: List of message dicts with 'role' and 'content'
        timeout: Request timeout in seconds
        temperature: Optional temperature parameter for model sampling
        max_tokens: Optional maximum tokens in the response
        **kwargs: Additional model parameters for future extensibility
        
    Returns:
        Response dict with 'content' and optional 'reasoning_details', or None if failed
    """
    try:
        token = await get_token()
        
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "AI-Resource-Group": SAP_AI_RESOURCE_GROUP
        }
        
        # Construct endpoint URL
        # If SAP_AI_DEPLOYMENT_ID is provided, assume SAP_AI_API_URL is base URL
        # endpoint: {SAP_AI_API_URL}/v2/inference/deployments/{SAP_AI_DEPLOYMENT_ID}/completion
        if SAP_AI_DEPLOYMENT_ID and SAP_AI_API_URL:
            base = SAP_AI_API_URL.rstrip("/")
            endpoint = f"{base}/v2/inference/deployments/{SAP_AI_DEPLOYMENT_ID}/completion"
        elif SAP_AI_API_URL and "deployments" in SAP_AI_API_URL:
            # Assume full URL was provided
            endpoint = SAP_AI_API_URL
        else:
            # Fallback or error
            if not SAP_AI_API_URL:
                 raise ValueError("SAP_AI_API_URL is not defined")
            # Try appending default path if it looks like a base URL but no deployment ID
            endpoint = f"{SAP_AI_API_URL.rstrip('/')}/v2/inference/deployments"
            print(f"Warning: No SAP_AI_DEPLOYMENT_ID provided, using base URL: {endpoint}. This will likely fail.")

        # Construct Orchestration Payload
        # Standard SAP AI Core Orchestration payload structure
        
        # Build model_params conditionally - only include provided parameters
        model_params = {}
        if temperature is not None:
            model_params["temperature"] = temperature
        if max_tokens is not None:
            model_params["max_tokens"] = max_tokens
        # Add any additional kwargs to model_params
        model_params.update(kwargs)
        
        payload = {
            "orchestration_config": {
                "module_configurations": {
                    "llm_module_config": {
                        "model_name": model,
                        "model_params": model_params
                    },
                    "templating_module_config": {
                        "template": [
                            {"role": "user", "content": "{{?user_msg}}"}
                        ],
                        "defaults": {}
                    }
                }
            },
            "input_params": {
                "user_msg": messages[-1]["content"] if messages else ""
            }
        }
        
        # If previous messages exist, simple concatenation or more complex template handling is needed.
        # For simplicity in this quick fix, we just take the last user message.
        # Ideally, one should map the full conversation history to the template.

        
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                endpoint,
                headers=headers,
                json=payload
            )
            
            # Handle 4xx/5xx
            if response.status_code != 200:
                print(f"SAP AI Core Error ({response.status_code}): {response.text}")
                return None
                
            data = response.json()
            
            # Parse Orchestration Response
            # Structure:
            # {
            #   "orchestration_result": {
            #     "choices": [ { "message": { "content": "..." } } ]
            #   }
            # }
            # Or sometimes simplified depending on version.
            
            if 'orchestration_result' in data:
                orch_result = data['orchestration_result']
                if 'choices' in orch_result and len(orch_result['choices']) > 0:
                    message = orch_result['choices'][0]['message']
                    return {
                        'content': message.get('content'),
                        'reasoning_details': message.get('reasoning_details')
                    }
            
            # Fallback: check if it returned standard OpenAI format directly
            if 'choices' in data and len(data['choices']) > 0:
                message = data['choices'][0]['message']
                return {
                    'content': message.get('content'),
                    'reasoning_details': message.get('reasoning_details')
                }
            
            print(f"Unexpected response format from SAP AI Core: {data}")
            return None

    except Exception as e:
        print(f"Error querying SAP model {model}: {e}")
        return None


async def query_models_parallel(
    models: List[str],
    messages: List[Dict[str, str]],
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    **kwargs
) -> Dict[str, Optional[Dict[str, Any]]]:
    """
    Query multiple SAP models in parallel.
    
    Args:
        models: List of model names to query
        messages: List of message dicts with 'role' and 'content'
        temperature: Optional temperature parameter for model sampling
        max_tokens: Optional maximum tokens in the response
        **kwargs: Additional model parameters
        
    Returns:
        Dict mapping model names to response dicts
    """
    import asyncio
    
    tasks = [query_model(model, messages, temperature=temperature, max_tokens=max_tokens, **kwargs) for model in models]
    responses = await asyncio.gather(*tasks)
    
    return {model: response for model, response in zip(models, responses)}
