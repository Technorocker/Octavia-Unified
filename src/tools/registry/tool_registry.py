# src/tools/tool_registry.py (Enhanced)
from typing import Dict, List, Tuple, Optional
from ..base.base_tool import BaseTool
from .intent_manager import ToolIntent
from .tool_matcher import SemanticToolMatcher


class ToolRegistry:
    """Base tool registry for managing tools."""
    
    def __init__(self):
        self.tools: Dict[str, BaseTool] = {}
    
    async def register_tool(self, tool: BaseTool) -> bool:
        """Register a tool in the registry."""
        try:
            self.tools[tool.name] = tool
            return True
        except Exception:
            return False
    
    def get_tool(self, name: str) -> Optional[BaseTool]:
        """Get a tool by name."""
        return self.tools.get(name)
    
    def list_tools(self) -> List[str]:
        """List all registered tool names."""
        return list(self.tools.keys())


class SmartToolRegistry(ToolRegistry):
    """Enhanced tool registry with semantic matching."""

    def __init__(self):
        super().__init__()
        self.matcher = SemanticToolMatcher()

    async def register_tool(self, tool: BaseTool, intent: ToolIntent) -> bool:
        """Register tool with its semantic intent."""
        success = await super().register_tool(tool)
        if success:
            self.matcher.register_tool_intent(intent)
        return success

    def get_relevant_tools_for_query(self, user_query: str) -> Tuple[List[str], str]:
        """Get relevant tools and minimal context for a query."""
        relevant_tools_with_scores = self.matcher.find_relevant_tools(user_query)
        relevant_tool_names = [name for name, score in relevant_tools_with_scores]
        context = self.matcher.get_minimal_tool_context(relevant_tool_names)
        return relevant_tool_names, context


