# src/tools/tool_matcher.py
from typing import Dict, List, Tuple
import re
from .intent_manager import ToolIntent


class SemanticToolMatcher:
    """Intelligently matches user queries to appropriate tools using keyword and pattern matching."""

    def __init__(self):
        self.tool_intents: Dict[str, ToolIntent] = {}
        # Note: Using lightweight keyword matching instead of embeddings for now
        # Can be upgraded to use sentence transformers later if needed

    def register_tool_intent(self, intent: ToolIntent):
        """Register a tool's semantic intent patterns."""
        self.tool_intents[intent.tool_name] = intent

    def find_relevant_tools(
        self, user_query: str, max_tools: int = 3
    ) -> List[Tuple[str, float]]:
        """Find the most relevant tools for a user query using keyword and pattern matching."""
        keyword_matches = self._keyword_match(user_query)
        return keyword_matches[:max_tools] if keyword_matches else []

    def _keyword_match(self, user_query: str) -> List[Tuple[str, float]]:
        """Fast keyword-based matching for high-confidence cases."""
        query_lower = user_query.lower()
        matches = []

        for tool_name, intent in self.tool_intents.items():
            score = 0.0

            # Check direct keyword matches
            for keyword in intent.keywords:
                if keyword.lower() in query_lower:
                    score += 0.8

            # Check pattern matches
            for pattern in intent.intent_patterns:
                if re.search(pattern.lower(), query_lower):
                    score += 0.9

            if score > 0:
                matches.append((tool_name, min(score, 1.0)))

        return sorted(matches, key=lambda x: x[1], reverse=True)

    def get_minimal_tool_context(self, relevant_tools: List[str]) -> str:
        """Generate minimal tool context for only relevant tools."""
        if not relevant_tools:
            return "No specific tools needed for this query."

        context = "Relevant tools available:\n"
        for tool_name in relevant_tools:
            if tool_name in self.tool_intents:
                intent = self.tool_intents[tool_name]
                context += f"- {tool_name}: {intent.category} tool\n"

        return context
