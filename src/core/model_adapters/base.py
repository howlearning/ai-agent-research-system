from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import logging


class BaseModelAdapter(ABC):
    """Base class for all model adapters."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

    @abstractmethod
    async def generate_response(self, messages: list, **kwargs) -> Dict[str, Any]:
        """
        Generate a response from the model.

        Args:
            messages: List of messages in OpenAI format
            **kwargs: Additional parameters for the model

        Returns:
            Dictionary containing the response
        """
        pass

    @abstractmethod
    async def validate_config(self) -> bool:
        """
        Validate the adapter configuration.

        Returns:
            True if configuration is valid, False otherwise
        """
        pass

    def get_model_name(self) -> str:
        """Get the name of the model."""
        return self.config.get('model_name', 'unknown')

    def get_provider_name(self) -> str:
        """Get the name of the model provider."""
        return self.config.get('provider', 'unknown')

    def get_max_tokens(self) -> Optional[int]:
        """Get the maximum token limit for the model."""
        return self.config.get('max_tokens')

    def get_temperature(self) -> Optional[float]:
        """Get the temperature setting for the model."""
        return self.config.get('temperature', 0.7)