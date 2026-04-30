from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import logging

# Constants for common API configurations
DEFAULT_TIMEOUT = 30.0
VALIDATION_TIMEOUT = 10.0
DEFAULT_MAX_TOKENS = 4096
DEFAULT_TEMPERATURE = 0.7


class BaseModelAdapter(ABC):
    """Base class for all model adapters."""

    # Abstract properties that must be implemented by subclasses
    @property
    @abstractmethod
    def base_url(self) -> str:
        """Base URL for the API."""
        pass

    @property
    @abstractmethod
    def api_key(self) -> str:
        """API key for authentication."""
        pass

    @property
    @abstractmethod
    def model(self) -> str:
        """Model name."""
        pass

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self._validate_api_version()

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

    def _validate_api_version(self) -> None:
        """Validate API version configuration."""
        api_version = self.config.get('api_version')
        if api_version:
            # Add API version to base URL if not already present
            if not self.base_url.endswith(f'/v{api_version}') and not self.base_url.endswith('/v1'):
                # Version validation is handled by subclasses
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
        return self.config.get('temperature', DEFAULT_TEMPERATURE)

    def get_timeout(self) -> float:
        """Get timeout setting for API calls."""
        return self.config.get('timeout', DEFAULT_TIMEOUT)
