# src/tools/registry/intent_manager.py
from dataclasses import dataclass
from typing import List, Dict


@dataclass
class ToolIntent:
    """Enhanced tool intent with better categorization."""

    tool_name: str
    capability: str  # Specific capability within the tool
    keywords: List[str]
    intent_patterns: List[str]
    examples: List[str]
    category: str
    priority: int = 1
    context_requirements: List[str] = (
        None  # Required context (e.g., "location", "time")
    )

    def __post_init__(self):
        if self.context_requirements is None:
            self.context_requirements = []


class IntentManager:
    """Manages and organizes tool intents."""

    def __init__(self):
        self.intents: Dict[str, List[ToolIntent]] = {}
        self.category_intents: Dict[str, List[ToolIntent]] = {}

    def register_intent(self, intent: ToolIntent):
        """Register a tool intent."""
        if intent.tool_name not in self.intents:
            self.intents[intent.tool_name] = []

        self.intents[intent.tool_name].append(intent)

        # Organize by category
        if intent.category not in self.category_intents:
            self.category_intents[intent.category] = []

        self.category_intents[intent.category].append(intent)

    def get_intents_for_tool(self, tool_name: str) -> List[ToolIntent]:
        """Get all intents for a specific tool."""
        return self.intents.get(tool_name, [])

    def get_intents_for_category(self, category: str) -> List[ToolIntent]:
        """Get all intents for a category."""
        return self.category_intents.get(category, [])
