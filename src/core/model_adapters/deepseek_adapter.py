import json
from typing import Dict, Any, Optional
import logging

from .base_http_adapter import BaseHttpAdapter


class DeepSeekAdapter(BaseHttpAdapter):
    """Adapter for DeepSeek models."""

    @property
    def base_url(self) -> str:
        return self.config.get('base_url', 'https://api.deepseek.com/v1')

    @property
    def api_key(self) -> str:
        return self.config.get('api_key', '')

    @property
    def model(self) -> str:
        return self.config.get('model', 'deepseek-chat')

    async def validate_config(self) -> bool:
        """Validate DeepSeek adapter configuration."""
        # Basic validation is handled in BaseHttpAdapter
        if not await super().validate_config():
            return False

        # Additional DeepSeek specific validation
        api_version = self.config.get('api_version')
        if api_version:
            # Validate DeepSeek API version
            valid_versions = ['1']
            if api_version not in valid_versions:
                self.logger.error(f"Unsupported API version: {api_version}")
                return False

        return True

    async def generate_response(self, messages: list, **kwargs) -> Dict[str, Any]:
        """Generate response from DeepSeek model."""
        # Prepare request body
        request_body = {
            'model': self.model,
            'messages': messages,
            'max_tokens': kwargs.get('max_tokens', self.get_max_tokens() or self.config.get('default_max_tokens', 4096)),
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

        # Make request using BaseHttpAdapter
        result = await self._make_request('POST', '/chat/completions', json=request_body)

        if result['success']:
            data = result['data']
            return {
                'success': True,
                'content': data['choices'][0]['message']['content'],
                'model': self.model,
                'usage': data.get('usage', {}),
                'raw_response': json.dumps(data, default=str)
            }
        else:
            return {
                'success': False,
                'error': result['error'],
                'content': '',
                'model': self.model,
                'status_code': result['status_code']
            }