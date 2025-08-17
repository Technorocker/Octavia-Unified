"""
Base Agent class for OCTAVIA
Provides foundation for specialized agents that handle complex multi-step workflows
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import time
import logging

from ...tools.base.base_tool import ToolResult


@dataclass
class AgentCapability:
    """Describes what an agent can do"""
    name: str
    description: str
    examples: List[str]
    confidence_keywords: List[str]
    required_config: List[str] = None
    
    def __post_init__(self):
        if self.required_config is None:
            self.required_config = []


class BaseAgent(ABC):
    """
    Base class for OCTAVIA agents
    
    Agents are specialized components that handle complex workflows involving
    multiple tools, services, or multi-step operations. Unlike tools which
    perform single discrete actions, agents orchestrate entire workflows.
    """
    
    def __init__(self, name: str, description: str, version: str = "1.0.0"):
        self.name = name
        self.description = description
        self.version = version
        self.logger = logging.getLogger(f"agent.{name}")
        
        # Performance tracking
        self.execution_count = 0
        self.success_count = 0
        self.total_execution_time = 0.0
        self.last_execution = None
    
    @abstractmethod
    async def can_handle(self, intent: str, context: Dict[str, Any] = None) -> float:
        """
        Determine if this agent can handle the given intent
        
        Args:
            intent: The user's intent/request
            context: Additional context like current room, user preferences, etc.
            
        Returns:
            Confidence score 0.0-1.0 (0.8+ means agent should handle this)
        """
        pass
    
    @abstractmethod
    async def execute_intent(self, intent: str, context: Dict[str, Any] = None) -> ToolResult:
        """
        Execute the given intent using this agent's capabilities
        
        Args:
            intent: The user's intent/request
            context: Additional context
            
        Returns:
            ToolResult with success status, data, and message
        """
        pass
    
    @abstractmethod
    async def health_check(self) -> bool:
        """
        Check if the agent is healthy and can perform operations
        
        Returns:
            True if agent is healthy, False otherwise
        """
        pass
    
    def get_capabilities(self) -> List[AgentCapability]:
        """
        Return list of agent capabilities for discovery and help
        Override in subclasses to provide specific capabilities
        """
        return []
    
    def get_configuration_help(self) -> str:
        """
        Return help text for configuring this agent
        Override in subclasses to provide specific setup instructions
        """
        return f"No configuration help available for {self.name}"
    
    async def _track_execution(self, success: bool, execution_time: float):
        """Track agent execution metrics"""
        self.execution_count += 1
        if success:
            self.success_count += 1
        self.total_execution_time += execution_time
        self.last_execution = time.time()
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get agent performance metrics"""
        success_rate = (self.success_count / max(self.execution_count, 1)) * 100
        avg_execution_time = self.total_execution_time / max(self.execution_count, 1)
        
        return {
            "name": self.name,
            "version": self.version,
            "executions": self.execution_count,
            "success_count": self.success_count,
            "success_rate_percent": round(success_rate, 2),
            "average_execution_time": round(avg_execution_time, 3),
            "total_execution_time": round(self.total_execution_time, 3),
            "last_execution": self.last_execution
        }
    
    def __str__(self):
        return f"Agent({self.name} v{self.version})"
    
    def __repr__(self):
        return f"<{self.__class__.__name__} name={self.name} version={self.version}>"