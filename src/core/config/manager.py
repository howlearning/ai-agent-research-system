import yaml
import json
from typing import Dict, Any, Optional
import os
from pathlib import Path
import logging


class ConfigManager:
    """Configuration manager for the application."""

    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or self._find_config_file()
        self.config = {}
        self.logger = logging.getLogger(self.__class__.__name__)

    def _find_config_file(self) -> str:
        """Find configuration file in common locations."""
        possible_paths = [
            'config.yaml',
            'config.yml',
            'configs/config.yaml',
            'configs/config.yml',
            'src/config.yaml',
            'src/config.yml'
        ]

        for path in possible_paths:
            if os.path.exists(path):
                return os.path.abspath(path)

        # Default config path
        return os.path.abspath('config.yaml')

    def load_config(self) -> Dict[str, Any]:
        """Load configuration from file."""
        if not os.path.exists(self.config_path):
            self.logger.warning(f"Config file not found: {self.config_path}")
            self.config = self._get_default_config()
            self._save_config()
            return self.config

        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                if self.config_path.endswith('.yaml') or self.config_path.endswith('.yml'):
                    self.config = yaml.safe_load(f) or {}
                else:
                    self.config = json.load(f) or {}

            # Merge with default config
            default_config = self._get_default_config()
            self.config = self._merge_configs(default_config, self.config)

            return self.config
        except Exception as e:
            self.logger.error(f"Failed to load config: {str(e)}")
            self.config = self._get_default_config()
            return self.config

    def _save_config(self) -> bool:
        """Save configuration to file."""
        try:
            os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
            with open(self.config_path, 'w', encoding='utf-8') as f:
                if self.config_path.endswith('.yaml') or self.config_path.endswith('.yml'):
                    yaml.safe_dump(self.config, f, default_flow_style=False, allow_unicode=True)
                else:
                    json.dump(self.config, f, indent=2, ensure_ascii=False)
            return True
        except Exception as e:
            self.logger.error(f"Failed to save config: {str(e)}")
            return False

    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by key."""
        keys = key.split('.')
        value = self.config

        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default

        return value

    def set(self, key: str, value: Any) -> None:
        """Set configuration value by key."""
        keys = key.split('.')
        current = self.config

        for k in keys[:-1]:
            if k not in current:
                current[k] = {}
            current = current[k]

        current[keys[-1]] = value

    def get_model_config(self, provider: str) -> Dict[str, Any]:
        """Get configuration for a specific model provider."""
        return self.get(f'models.{provider}', {})

    def get_all_providers(self) -> list:
        """Get all configured model providers."""
        return list(self.get('models', {}).keys())

    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            'models': {
                'claude': {
                    'provider': 'claude',
                    'model': 'claude-3-sonnet-20240229',
                    'max_tokens': 4096,
                    'temperature': 0.7
                },
                'deepseek': {
                    'provider': 'deepseek',
                    'model': 'deepseek-chat',
                    'base_url': 'https://api.deepseek.com/v1',
                    'max_tokens': 4096,
                    'temperature': 0.7
                },
                'minimax': {
                    'provider': 'minimax',
                    'model': 'abab6.5-chat',
                    'base_url': 'https://api.minimax.chat/v1',
                    'max_tokens': 4096,
                    'temperature': 0.7,
                    'use_search': False
                },
                'mimo': {
                    'provider': 'mimo',
                    'model': 'mimo-chat',
                    'base_url': 'https://api.mimo.run/v1',
                    'max_tokens': 4096,
                    'temperature': 0.7
                }
            },
            'default_provider': 'claude'
        }

    def _merge_configs(self, default: Dict[str, Any], user: Dict[str, Any]) -> Dict[str, Any]:
        """Merge default config with user config."""
        result = default.copy()

        for key, value in user.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._merge_configs(result[key], value)
            else:
                result[key] = value

        return result