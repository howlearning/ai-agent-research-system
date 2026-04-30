import json
import httpx
from typing import Dict, Any, Optional
import logging

from .base import BaseModelAdapter


class MiniMaxAdapter(BaseModelAdapter):
    """Adapter for MiniMax models."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.base_url = self.config.get('base_url', 'https://api.minimax.chat/v1')
        self.api_key = self.config.get('api_key')
        self.model = self.config.get('model', 'abab6.5-chat')

    async def validate_config(self) -> bool:
        """Validate MiniMax adapter configuration."""
        required_keys = ['api_key']
        for key in required_keys:
            if key not in self.config:
                self.logger.error(f"Missing required config: {key}")
                return False

        if not self.api_key:
            self.logger.error("API key is empty")
            return False

        try:
            # Test API connectivity
            async with httpx.AsyncClient(timeout=10.0) as client:
                headers = {
                    'Authorization': f'Bearer {self.api_key}',
                    'Content-Type': 'application/json'
                }
                response = await client.get(
                    f'{self.base_url}/text-embedding',
                    headers=headers,
                    params={'model': self.model}
                )
                if response.status_code in [200, 401]:  # 401 is valid (wrong model for embedding)
                    return True
                else:
                    self.logger.error(f"API test failed: {response.status_code}")
                    return False
        except Exception as e:
            self.logger.error(f"Failed to validate MiniMax config: {str(e)}")
            return False

    async def generate_response(self, messages: list, **kwargs) -> Dict[str, Any]:
        """Generate response from MiniMax model."""
        # Prepare request body
        request_body = {
            'model': self.model,
            'messages': messages,
            'max_tokens': kwargs.get('max_tokens', self.get_max_tokens() or 4096),
            'temperature': kwargs.get('temperature', self.get_temperature()),
            'stream': False,
            'use_search': self.config.get('use_search', False)
        }

        # Add optional parameters
        if 'top_p' in kwargs:
            request_body['top_p'] = kwargs['top_p']
        if 'frequency_penalty' in kwargs:
            request_body['frequency_penalty'] = kwargs['frequency_penalty']

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                headers = {
                    'Authorization': f'Bearer {self.api_key}',
                    'Content-Type': 'application/json'
                }
                response = await client.post(
                    f'{self.base_url}/text/chatcompletion_v2',
                    headers=headers,
                    json=request_body
                )

                if response.status_code == 200:
                    data = response.json()
                    return {
                        'success': True,
                        'content': data['reply'],
                        'model': self.model,
                        'usage': data.get('usage', {}),
                        'raw_response': json.dumps(data, default=str)
                    }
                else:
                    error_data = response.json()
                    return {
                        'success': False,
                        'error': error_data.get('error', {}).get('message', str(response.status_code)),
                        'content': '',
                        'model': self.model
                    }
        except Exception as e:
            self.logger.error(f"MiniMax API error: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'content': '',
                'model': self.model
            }