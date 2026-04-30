"""
FastAPI application entry point for AI Agent Research System.

Provides REST API endpoints for managing agents, experiments, and model configurations.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routes import agents, experiments, models

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle management."""
    logger.info("Starting AI Agent Research System API")
    yield
    logger.info("Shutting down AI Agent Research System API")


# Create FastAPI application
app = FastAPI(
    title="AI Agent Research System API",
    description="REST API for AI Agent driven few-shot learning research system. "
                "Supports task submission to specialized agents, experiment management, "
                "and multi-model configuration.",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(agents.router, prefix="/api/v1/agents", tags=["agents"])
app.include_router(experiments.router, prefix="/api/v1/experiments", tags=["experiments"])
app.include_router(models.router, prefix="/api/v1/models", tags=["models"])


@app.get("/", tags=["root"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": "AI Agent Research System API",
        "version": "0.1.0",
        "description": "AI Agent driven few-shot learning research platform",
        "docs": "/docs",
        "openapi": "/openapi.json",
    }


@app.get("/health", tags=["health"])
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "ai-agent-research-system"}
