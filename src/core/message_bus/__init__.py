"""
Message bus package for inter-agent communication.

Provides distributed messaging capabilities using Redis as the message broker.
"""

from .redis_bus import RedisMessageBus

__all__ = [
    "RedisMessageBus",
]