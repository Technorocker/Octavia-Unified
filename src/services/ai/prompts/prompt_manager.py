from typing import Dict, Type
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel


from .templates.supervisor import get_supervisor_prompt
from .templates.home_agent import get_home_agent_prompt
from .templates.media_agent import get_media_agent_prompt
from .schemas.supervisor_schema import SupervisorResponse
from .schemas.home_agent_schema import HomeAgentResponse
from .schemas.media_agent_schema import MediaAgentResponse


class PromptManager:
    """Centralized prompt and schema management"""

    def __init__(self):
        self._prompts: Dict[str, ChatPromptTemplate] = {
            "supervisor": get_supervisor_prompt(),
            "home_agent": get_home_agent_prompt(),
            "media_agent": get_media_agent_prompt(),
        }

        self._schemas: Dict[str, Type[BaseModel]] = {
            "supervisor": SupervisorResponse,
            "home_agent": HomeAgentResponse,
            "media_agent": MediaAgentResponse,
        }

    def get_prompt(self, agent_name: str) -> ChatPromptTemplate:
        """Get prompt template for an agent"""
        if agent_name not in self._prompts:
            raise ValueError(f"No prompt found for agent: {agent_name}")
        return self._prompts[agent_name]

    def get_schema(self, agent_name: str) -> Type[BaseModel]:
        """Get response schema for an agent"""
        if agent_name not in self._schemas:
            raise ValueError(f"No schema found for agent: {agent_name}")
        return self._schemas[agent_name]

    def register_agent(
        self, name: str, prompt: ChatPromptTemplate, schema: Type[BaseModel]
    ):
        """Register a new agent with its prompt and schema"""
        self._prompts[name] = prompt
        self._schemas[name] = schema
