"""
Core modules for the AI Agent Research System.

This package contains fundamental components including:
- Message bus for agent communication
- Utility functions and data models
"""

# Try to import submodules
try:
    from . import message_bus
    MESSAGE_BUS_AVAILABLE = True
except ImportError as e:
    MESSAGE_BUS_AVAILABLE = False
    MESSAGE_BUS_IMPORT_ERROR = str(e)

try:
    from . import utils
    UTILS_AVAILABLE = True
except ImportError as e:
    UTILS_AVAILABLE = False
    UTILS_IMPORT_ERROR = str(e)

__all__ = [
    "message_bus",
    "utils",
]