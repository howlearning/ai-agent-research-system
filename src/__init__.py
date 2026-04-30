"""
AI Agent Research System

A multi-agent system for research and engineering development,
focused on Few-shot Image Classification experiments.
"""

__version__ = "0.1.0"
__author__ = "AI Agent Research Team"

# Core imports
try:
    from .core import message_bus, utils
    CORE_AVAILABLE = True
except ImportError as e:
    CORE_AVAILABLE = False
    CORE_IMPORT_ERROR = str(e)

# Agents import
try:
    from .agents import base
    AGENTS_AVAILABLE = True
except ImportError as e:
    AGENTS_AVAILABLE = False
    AGENTS_IMPORT_ERROR = str(e)

__all__ = [
    "core",
    "agents",
]