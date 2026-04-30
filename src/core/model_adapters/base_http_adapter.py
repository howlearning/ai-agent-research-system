import json
import httpx
from typing import Dict, Any, Optional, ClassVar
import logging
from abc import ABC, abstractmethod

from .base import BaseModelAdapter


class BaseHttpAdapter(BaseModelAdapter, ABC):
    """Base class for HTTP-based model adapters with connection pooling."""

    # HTTP client instance - shared across calls
    _client: Optional[httpx.AsyncClient] = None
    _client_class: ClassVar[type] = httpx.AsyncClient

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

    async def get_client(self) -> httpx.AsyncClient:
        """Get or create an HTTP client with connection pooling."""
        if self._client is None or getattr(self._client, 'is_closed', True):
            # Configure client with reasonable defaults
            limits = httpx.Limits(
                max_keepalive_connections=10,
                max_connections=20,
                keepalive_expiry=30.0
            )

            self._client = self._client_class(
                timeout=httpx.Timeout(
                    connect=5.0,
                    read=self.get_timeout(),
                    write=10.0,
                    pool=self.get_timeout()
                ),
                limits=limits,
                headers=self._get_default_headers()
            )

        return self._client

    def _get_default_headers(self) -> Dict[str, str]:
        """Get default headers for HTTP requests."""
        return {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json',
            'User-Agent': 'AI-Agent-Research-System/1.0'
        }

    async def close_client(self) -> None:
        """Close the HTTP client."""
        if self._client and getattr(self._client, 'is_closed', False):
            await self._client.aclose()
            self._client = None

    async def _make_request(
        self,
        method: str,
        endpoint: str,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Make HTTP request with proper error handling.

        Args:
            method: HTTP method (GET, POST, etc.)
            endpoint: API endpoint
            **kwargs: Additional request parameters

        Returns:
            Dictionary containing the response
        """
        client = await self.get_client()
        url = f'{self.base_url}{endpoint}'

        try:
            client = await self.get_client()
            response = await client.request(method, url, **kwargs)

            # Handle different status codes
            if response.status_code == 200:
                return {
                    'success': True,
                    'data': response.json(),
                    'status_code': response.status_code
                }
            elif response.status_code == 401:
                return {
                    'success': False,
                    'error': 'Authentication failed',
                    'status_code': response.status_code
                }
            elif response.status_code == 404:
                return {
                    'success': False,
                    'error': 'Resource not found',
                    'status_code': response.status_code
                }
            else:
                error_data = response.json() if response.content else {}
                return {
                    'success': False,
                    'error': error_data.get('error', {}).get('message', str(response.status_code)),
                    'status_code': response.status_code
                }

        except httpx.TimeoutException as e:
            self.logger.error(f"HTTP timeout: {str(e)}")
            return {
                'success': False,
                'error': f'Request timeout: {str(e)}',
                'status_code': None
            }
        except httpx.RequestError as e:
            self.logger.error(f"HTTP request error: {str(e)}")
            return {
                'success': False,
                'error': f'Request failed: {str(e)}',
                'status_code': None
            }
        except Exception as e:
            self.logger.error(f"Unexpected error: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'status_code': None
            }

    async def validate_config(self) -> bool:
        """Validate the adapter configuration."""
        # Basic validation
        if not self.api_key:
            self.logger.error("API key is empty")
            return False

        if not self.base_url:
            self.logger.error("Base URL is empty")
            return False

        if not self.model:
            self.logger.error("Model name is empty")
            return False

        # Test API connectivity
        try:
            result = await self._make_request('GET', '/models')
            return result['success']
        except Exception as e:
            self.logger.error(f"Failed to validate config: {str(e)}")
            return False

    async def __aenter__(self):
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.close_client()