import json
from typing import Dict, Any, Optional
import logging
try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

from .base import BaseModelAdapter


class ClaudeAdapter(BaseModelAdapter):
    """Adapter for Claude models via Anthropic API."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.client = None
        self._model = self.config.get('model', 'claude-3-sonnet-20240229')

    @property
    def model(self) -> str:
        return self._model

    @property
    def base_url(self) -> str:
        return self.config.get('base_url', 'https://api.anthropic.com/v1')

    @property
    def api_key(self) -> str:
        return self.config.get('api_key', '')

    async def validate_config(self) -> bool:
        """Validate Claude adapter configuration."""
        if not ANTHROPIC_AVAILABLE:
            self.logger.error("anthropic package not installed")
            return False

        required_keys = ['api_key']
        for key in required_keys:
            if key not in self.config:
                self.logger.error(f"Missing required config: {key}")
                return False

        try:
            self.client = anthropic.Anthropic(
                api_key=self.config['api_key']
            )
            return True
        except Exception as e:
            self.logger.error(f"Failed to initialize Claude client: {str(e)}")
            return False

    async def generate_response(self, messages: list, **kwargs) -> Dict[str, Any]:
        """Generate response from Claude model."""
        if not self.client:
            raise RuntimeError("Claude client not initialized. Call validate_config first.")

        # Convert messages to Claude format
        claude_messages = []
        for msg in messages:
            if msg['role'] == 'system':
                claude_messages.append({
                    'role': 'user',
                    'content': f"System: {msg['content']}"
                })
            else:
                claude_messages.append({
                    'role': msg['role'],
                    'content': msg['content']
                })

        # Prepare request parameters
        request_params = {
            'model': self.model,
            'messages': claude_messages,
            'max_tokens': kwargs.get('max_tokens', self.get_max_tokens() or 4096),
            'temperature': kwargs.get('temperature', self.get_temperature()),
        }

        # Add stop sequences if provided
        if 'stop' in kwargs:
            request_params['stop_sequences'] = kwargs['stop']

        try:
            response = await self.client.messages.create(**request_params)

            return {
                'success': True,
                'content': response.content[0].text if response.content else '',
                'model': self.model,
                'usage': {
                    'input_tokens': response.usage.input_tokens,
                    'output_tokens': response.usage.output_tokens,
                    'total_tokens': response.usage.input_tokens + response.usage.output_tokens
                },
                'raw_response': json.dumps(response.model_dump(), default=str)
            }
        except Exception as e:
            self.logger.error(f"Claude API error: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'content': '',
                'model': self.model
            }