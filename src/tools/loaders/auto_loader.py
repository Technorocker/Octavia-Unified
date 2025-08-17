# src/tools/loaders/auto_loader.py
import os
import importlib
import inspect
from typing import Dict
from ..base.base_tool import BaseTool
from ..registry.tool_registry import SmartToolRegistry

# ToolIntent import removed - handled in individual tool modules


class ToolAutoLoader:
    """Automatically discover and load tools from the implementations directory."""

    def __init__(self, registry: SmartToolRegistry):
        self.registry = registry
        self.implementations_path = "src.tools.implementations"

    async def discover_and_load_tools(self) -> Dict[str, BaseTool]:
        """Discover and load all tools from implementations directory."""
        loaded_tools = {}

        # Get the implementations directory path
        implementations_dir = os.path.join(
            os.path.dirname(__file__), "..", "implementations"
        )

        # Walk through all subdirectories
        for root, dirs, files in os.walk(implementations_dir):
            for file in files:
                if file.endswith(".py") and not file.startswith("__"):
                    module_path = self._get_module_path(root, file)
                    tools = await self._load_tools_from_module(module_path)
                    loaded_tools.update(tools)

        return loaded_tools

    def _get_module_path(self, root: str, filename: str) -> str:
        """Convert file path to module path."""
        # Convert file path to module import path
        rel_path = os.path.relpath(root, os.path.dirname(__file__))
        module_parts = ["src", "tools"] + rel_path.split(os.sep) + [filename[:-3]]
        return ".".join(part for part in module_parts if part and part != ".")

    async def _load_tools_from_module(self, module_path: str) -> Dict[str, BaseTool]:
        """Load tool classes from a module."""
        tools = {}

        try:
            module = importlib.import_module(module_path)

            # Find all BaseTool subclasses in the module
            for name, obj in inspect.getmembers(module, inspect.isclass):
                if (
                    issubclass(obj, BaseTool)
                    and obj != BaseTool
                    and not inspect.isabstract(obj)
                ):

                    # Check if the class has a create_instance method
                    if hasattr(obj, "create_instance"):
                        tool_instance = await obj.create_instance()
                        if tool_instance:
                            tools[tool_instance.name] = tool_instance

                            # Register intents if they exist
                            if hasattr(obj, "get_intents"):
                                intents = obj.get_intents()
                                for intent in intents:
                                    await self.registry.register_tool(
                                        tool_instance, intent
                                    )

        except Exception as e:
            print(f"Failed to load tools from {module_path}: {e}")

        return tools
