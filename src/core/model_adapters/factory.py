from typing import Dict, Any, Optional
import logging

from .base import BaseModelAdapter
from .claude_adapter import ClaudeAdapter
from .deepseek_adapter import DeepSeekAdapter
from .minimax_adapter import MiniMaxAdapter
from .mimo_adapter import MimoAdapter


class ModelAdapterFactory:
    """Factory class for creating model adapters."""

    _adapters = {
        'claude': ClaudeAdapter,
        'deepseek': DeepSeekAdapter,
        'minimax': MiniMaxAdapter,
        'mimo': MimoAdapter
    }

    @classmethod
    def register_adapter(cls, name: str, adapter_class: type) -> None:
        """Register a new adapter class."""
        cls._adapters[name] = adapter_class
        logging.getLogger(cls.__name__).info(f"Registered adapter: {name}")

    @classmethod
    async def create_adapter(cls, provider: str, config: Dict[str, Any]) -> Optional[BaseModelAdapter]:
        """
        Create a model adapter for the specified provider.

        Args:
            provider: Name of the model provider (claude, deepseek, minimax, mimo)
            config: Configuration dictionary for the adapter

        Returns:
            Instance of the model adapter or None if provider not supported
        """
        if provider not in cls._adapters:
            logging.getLogger(cls.__name__).error(f"Unsupported provider: {provider}")
            return None

        try:
            adapter_class = cls._adapters[provider]
            adapter = adapter_class(config)

            # Validate configuration
            if not await adapter.validate_config():
                logging.getLogger(cls.__name__).error(f"Invalid configuration for provider: {provider}")
                return None

            return adapter
        except Exception as e:
            logging.getLogger(cls.__name__).error(f"Failed to create adapter for {provider}: {str(e)}")
            return None

    @classmethod
    async def create_adapter_from_config(cls, config_manager, provider: Optional[str] = None) -> Optional[BaseModelAdapter]:
        """
        Create a model adapter using configuration manager.

        Args:
            config_manager: Configuration manager instance
            provider: Provider name (optional, will use default if not provided)

        Returns:
            Instance of the model adapter or None if error occurs
        """
        if not provider:
            provider = config_manager.get('default_provider', 'claude')

        if provider not in cls._adapters:
            logging.getLogger(cls.__name__).error(f"Unsupported provider: {provider}")
            return None

        config = config_manager.get_model_config(provider)
        if not config:
            logging.getLogger(cls.__name__).error(f"No configuration found for provider: {provider}")
            return None

        return await cls.create_adapter(provider, config)

    @classmethod
    def get_supported_providers(cls) -> list:
        """Get list of supported providers."""
        return list(cls._adapters.keys())

    @classmethod
    def get_adapter_info(cls, provider: str) -> Dict[str, Any]:
        """Get information about a specific adapter."""
        if provider not in cls._adapters:
            return {}

        adapter_class = cls._adapters[provider]
        return {
            'name': provider,
            'class': adapter_class.__name__,
            'provider_name': provider  # Use provider name as fallback
        }