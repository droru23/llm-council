"""Configuration for the LLM Council."""

import os
from dotenv import load_dotenv

load_dotenv()

# Provider Configuration
# Options: "openrouter", "aicore"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openrouter")

# Default Model Parameters
# These are provided for documentation and can be used by calling code
# Parameters are optional when calling query_model() - only specify when needed
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 2000

# OpenRouter API key
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

# SAP AI Core Configuration
# Base URL for SAP AI Core (e.g. https://api.ai.internalprod.eu-central-1.aws.ml.hana.ondemand.com)
SAP_AI_API_URL = os.getenv("SAP_AI_API_URL")
# Optional: Orchestration Deployment ID if using orchestration (if not provided, checks SAP_AI_API_URL path)
SAP_AI_DEPLOYMENT_ID = os.getenv("SAP_AI_DEPLOYMENT_ID")
SAP_AI_CLIENT_ID = os.getenv("SAP_AI_CLIENT_ID")
SAP_AI_CLIENT_SECRET = os.getenv("SAP_AI_CLIENT_SECRET")
SAP_AI_AUTH_URL = os.getenv("SAP_AI_AUTH_URL")
SAP_AI_RESOURCE_GROUP = os.getenv("SAP_AI_RESOURCE_GROUP", "default")

# Council members - OpenRouter
COUNCIL_MODELS_OPENROUTER = [
    "openai/gpt-4o",
    "google/gemini-1.5-pro",
    "anthropic/claude-3.5-sonnet",
    "meta-llama/llama-3-70b-instruct",
]

# Council members - SAP AI Core
# These should match the model names supported by your Orchestration deployment
# Default list can be overridden by comma-separated string in env var
_aicore_models_str = os.getenv("COUNCIL_MODELS_AICORE", "anthropic--claude-4.5-sonnet,gpt-4o,gemini-2.5-pro")
COUNCIL_MODELS_AICORE = [m.strip() for m in _aicore_models_str.split(",") if m.strip()]

# Chairman model - OpenRouter
CHAIRMAN_MODEL_OPENROUTER = "google/gemini-1.5-pro"

# Chairman model - SAP AI Core
CHAIRMAN_MODEL_AICORE = os.getenv("CHAIRMAN_MODEL_AICORE", "gpt-4o")

# Data directory for conversation storage
DATA_DIR = "data/conversations"
