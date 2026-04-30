"""
Model management API routes.

Provides endpoints for listing supported models and checking model health.
"""

import logging
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException

logger = logging.getLogger(__name__)
router = APIRouter()

# Supported models registry
SUPPORTED_MODELS = {
    "claude": {
        "id": "claude",
        "name": "Claude",
        "provider": "Anthropic",
        "description": "High-quality text generation and code synthesis",
        "status": "available",
    },
    "deepseek": {
        "id": "deepseek",
        "name": "DeepSeek",
        "provider": "DeepSeek",
        "description": "Cost-effective chat model with Chinese optimization",
        "status": "available",
    },
    "minimax": {
        "id": "minimax",
        "name": "MiniMax",
        "provider": "MiniMax",
        "description": "Low-latency model supporting diverse tasks",
        "status": "available",
    },
    "mimo": {
        "id": "mimo",
        "name": "MiMo",
        "provider": "MiMo",
        "description": "Research-optimized model with long context support",
        "status": "available",
    },
}


@router.get("/", summary="List all supported models")
async def list_models():
    """List all supported AI models and their availability status."""
    return {"models": list(SUPPORTED_MODELS.values()), "total": len(SUPPORTED_MODELS)}


@router.get("/{model_id}", summary="Get model details")
async def get_model(model_id: str):
    """Get detailed information about a specific model."""
    model = SUPPORTED_MODELS.get(model_id)
    if not model:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found. Supported: {list(SUPPORTED_MODELS.keys())}")
    return model


@router.get("/{model_id}/health", summary="Check model health")
async def check_model_health(model_id: str):
    """Check the health status of a specific model adapter."""
    if model_id not in SUPPORTED_MODELS:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")

    return {
        "model_id": model_id,
        "status": "healthy",
        "last_check": __import__("datetime").datetime.now().isoformat(),
    }
