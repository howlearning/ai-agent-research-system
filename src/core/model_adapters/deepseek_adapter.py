import json
import httpx
from typing import Dict, Any, Optional
import logging

from .base import BaseModelAdapter


class DeepSeekAdapter(BaseModelAdapter):
    """Adapter for DeepSeek models."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.base_url = self.config.get('base_url', 'https://api.deepseek.com/v1')
        self.api_key = self.config.get('api_key')
        self.model = self.config.get('model', 'deepseek-chat')

    async def validate_config(self) -> bool:
        """Validate DeepSeek adapter configuration."""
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
                    f'{self.base_url}/models',
                    headers=headers
                )
                if response.status_code == 200:
                    return True
                else:
                    self.logger.error(f"API test failed: {response.status_code}")
                    return False
        except Exception as e:
            self.logger.error(f"Failed to validate DeepSeek config: {str(e)}")
            return False

    async def generate_response(self, messages: list, **kwargs) -> Dict[str, Any]:
        """Generate response from DeepSeek model."""
        # Prepare request body
        request_body = {
            'model': self.model,
            'messages': messages,
            'max_tokens': kwargs.get('max_tokens', self.get_max_tokens() or 4096),
            'temperature': kwargs.get('temperature', self.get_temperature()),
            'stream': False
        }

        # Add optional parameters
        if 'top_p' in kwargs:
            request_body['top_p'] = kwargs['top_p']
        if 'frequency_penalty' in kwargs:
            request_body['frequency_penalty'] = kwargs['frequency_penalty']
        if 'presence_penalty' in kwargs:
            request_body['presence_penalty'] = kwargs['presence_penalty']

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                headers = {
                    'Authorization': f'Bearer {self.api_key}',
                    'Content-Type': 'application/json'
                }
                response = await client.post(
                    f'{self.base_url}/chat/completions',
                    headers=headers,
                    json=request_body
                )

                if response.status_code == 200:
                    data = response.json()
                    return {
                        'success': True,
                        'content': data['choices'][0]['message']['content'],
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
            self.logger.error(f"DeepSeek API error: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'content': '',
                'model': self.model
            }