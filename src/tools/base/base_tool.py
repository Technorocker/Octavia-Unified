# src/tools/base/base_tool.py
from abc import ABC, abstractmethod
from typing import Any, Dict, List
from dataclasses import dataclass
from enum import Enum
import time
import logging


class ToolCategory(Enum):
    INFORMATION = "information"
    HOME_AUTOMATION = "home_automation"
    MEDIA = "media"
    COMMUNICATION = "communication"
    PRODUCTIVITY = "productivity"
    SYSTEM = "system"


class ToolPriority(Enum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


@dataclass
class ToolResult:
    """Standardized tool execution result."""

    success: bool
    data: Any = None
    message: str = ""
    execution_time: float = 0.0
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


@dataclass
class ToolCapability:
    """Defines what a tool can do."""

    name: str
    description: str
    required_params: List[str]
    optional_params: List[str] = None
    examples: List[str] = None

    def __post_init__(self):
        if self.optional_params is None:
            self.optional_params = []
        if self.examples is None:
            self.examples = []


class BaseTool(ABC):
    """Enhanced base class for all OCTAVIA tools."""

    def __init__(
        self,
        name: str,
        description: str,
        category: ToolCategory,
        priority: ToolPriority = ToolPriority.MEDIUM,
    ):
        self.name = name
        self.description = description
        self.category = category
        self.priority = priority
        self.enabled = True
        self.last_used = None
        self.usage_count = 0
        self.error_count = 0
        self.logger = logging.getLogger(f"tools.{self.name}")

    @property
    @abstractmethod
    def capabilities(self) -> List[ToolCapability]:
        """Define what this tool can do."""
        pass

    @abstractmethod
    async def execute(self, capability: str, **kwargs) -> ToolResult:
        """Execute a specific capability of this tool."""
        pass

    async def validate_input(self, capability: str, **kwargs) -> bool:
        """Validate input parameters for a capability."""
        cap = next((c for c in self.capabilities if c.name == capability), None)
        if not cap:
            return False

        # Check required parameters
        for param in cap.required_params:
            if param not in kwargs:
                self.logger.error(f"Missing required parameter: {param}")
                return False

        return True

    async def _track_usage(self, success: bool, execution_time: float):
        """Track tool usage metrics."""
        self.usage_count += 1
        self.last_used = time.time()
        if not success:
            self.error_count += 1

        self.logger.debug(
            f"Tool {self.name} executed in {execution_time:.2f}s, success: {success}"
        )

    def get_health_status(self) -> Dict[str, Any]:
        """Get tool health and performance metrics."""
        error_rate = (
            (self.error_count / self.usage_count) if self.usage_count > 0 else 0
        )
        return {
            "enabled": self.enabled,
            "usage_count": self.usage_count,
            "error_count": self.error_count,
            "error_rate": error_rate,
            "last_used": self.last_used,
            "health": "healthy" if error_rate < 0.1 and self.enabled else "degraded",
        }
