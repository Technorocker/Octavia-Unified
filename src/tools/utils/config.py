# src/tools/utils/config.py
import os
from typing import Dict, Any, Optional


class ToolConfig:
    """Simple configuration manager using environment variables."""

    @staticmethod
    def get_tool_config(tool_name: str) -> Dict[str, Any]:
        """Get configuration for a specific tool from environment variables."""
        prefix = f"TOOLS_{tool_name.upper().replace('-', '_')}_"

        config = {}
        for key, value in os.environ.items():
            if key.startswith(prefix):
                config_key = key[len(prefix) :].lower()

                # Convert string booleans
                if value.lower() in ("true", "false"):
                    config[config_key] = value.lower() == "true"
                # Convert numbers
                elif value.isdigit():
                    config[config_key] = int(value)
                else:
                    config[config_key] = value

        return config

    @staticmethod
    def is_tool_enabled(tool_name: str) -> bool:
        """Check if a tool is enabled."""
        key = f"TOOLS_{tool_name.upper().replace('-', '_')}_ENABLED"
        return os.getenv(key, "true").lower() == "true"

    @staticmethod
    def get_api_key(service: str) -> Optional[str]:
        """Get API key for a service."""
        return os.getenv(f"{service.upper()}_API_KEY")
