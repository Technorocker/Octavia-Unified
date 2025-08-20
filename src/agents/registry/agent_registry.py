"""
Agent Registry for OCTAVIA
Manages registration, discovery, and routing of specialized agents
"""

import asyncio
import importlib
import os
import pkgutil
from typing import Dict, List, Optional, Tuple, Any
import logging
from pathlib import Path

from ..base.base_agent import BaseAgent
from ...tools.base.base_tool import ToolResult


class AgentRegistry:
    """
    Central registry for OCTAVIA agents
    Handles agent discovery, registration, and intent routing
    """

    def __init__(self):
        self.agents: Dict[str, BaseAgent] = {}
        self.logger = logging.getLogger(__name__)
        self._routing_cache = {}
        self._cache_timeout = 300  # 5 minutes
        self._last_cache_clear = 0

    async def initialize(self):
        """Initialize the agent registry and discover available agents"""
        self.logger.info("Initializing OCTAVIA Agent Registry")

        # Load environment variables FIRST before agent initialization
        from dotenv import load_dotenv

        load_dotenv(override=True)

        # Auto-discover and load agents
        await self._discover_agents()

        # Log registered agents
        if self.agents:
            self.logger.info(
                f"Registered {len(self.agents)} agents: {list(self.agents.keys())}"
            )
        else:
            self.logger.warning(
                "No agents registered - some functionality may be limited"
            )

    async def _discover_agents(self):
        """Auto-discover agents in the implementations directory"""
        implementations_path = Path(__file__).parent.parent / "implementations"

        if not implementations_path.exists():
            self.logger.warning(
                f"Agents implementations directory not found: {implementations_path}"
            )
            return

        # Walk through all Python files in implementations
        for file_path in implementations_path.rglob("*.py"):
            if file_path.name.startswith("__"):
                continue

            try:
                # Convert file path to module path
                relative_path = file_path.relative_to(
                    implementations_path.parent.parent.parent
                )
                module_path = str(relative_path.with_suffix("")).replace(os.sep, ".")

                self.logger.debug(f"Attempting to load agent module: {module_path}")

                # Import the module
                module = importlib.import_module(module_path)

                # Look for create_agent function
                if hasattr(module, "create_agent"):
                    try:
                        agent = await module.create_agent()
                        if agent is None:
                            self.logger.debug(
                                f"Agent from {module_path} not loaded (services unavailable)"
                            )
                        elif isinstance(agent, BaseAgent):
                            await self.register_agent(agent)
                            self.logger.info(f"Auto-loaded agent: {agent.name}")
                        else:
                            self.logger.warning(
                                f"create_agent() in {module_path} did not return BaseAgent instance"
                            )
                    except Exception as e:
                        self.logger.error(
                            f"Failed to create agent from {module_path}: {e}"
                        )

                # Look for direct agent classes that inherit from BaseAgent
                for attr_name in dir(module):
                    attr = getattr(module, attr_name)
                    if (
                        isinstance(attr, type)
                        and issubclass(attr, BaseAgent)
                        and attr != BaseAgent
                        and not attr_name.startswith("_")
                    ):

                        try:
                            agent = attr()
                            await self.register_agent(agent)
                            self.logger.info(f"Auto-loaded agent class: {agent.name}")
                        except Exception as e:
                            self.logger.error(
                                f"Failed to instantiate agent {attr_name}: {e}"
                            )

            except Exception as e:
                self.logger.error(f"Failed to load agent module {file_path}: {e}")

    async def register_agent(self, agent: BaseAgent):
        """Register an agent with the registry"""
        if not isinstance(agent, BaseAgent):
            raise ValueError(f"Agent must inherit from BaseAgent, got {type(agent)}")

        if agent.name in self.agents:
            self.logger.debug(
                f"Agent {agent.name} already registered, skipping duplicate"
            )
            return  # Skip duplicate registration

        # Perform health check
        try:
            is_healthy = await agent.health_check()
            if not is_healthy:
                self.logger.warning(
                    f"Agent {agent.name} failed health check but will still be registered"
                )
        except Exception as e:
            self.logger.error(f"Health check failed for agent {agent.name}: {e}")

        self.agents[agent.name] = agent
        self.logger.debug(f"Registered agent: {agent.name} v{agent.version}")

        # Clear routing cache when new agent is registered
        self._routing_cache.clear()

    async def route_intent(
        self, intent: str, context: Dict[str, Any] = None
    ) -> Optional[ToolResult]:
        """
        Route an intent to the most appropriate agent

        Args:
            intent: User's intent/request
            context: Additional context

        Returns:
            ToolResult from the selected agent, or None if no agent can handle it
        """
        if not self.agents:
            self.logger.warning("No agents registered to handle intent")
            return None

        context = context or {}

        # Check cache first
        cache_key = self._create_cache_key(intent, context)
        if cache_key in self._routing_cache:
            cached_agent, timestamp = self._routing_cache[cache_key]
            if (
                timestamp > self._last_cache_clear
                and (asyncio.get_event_loop().time() - timestamp) < self._cache_timeout
            ):
                agent = self.agents.get(cached_agent)
                if agent:
                    return await agent.execute_intent(intent, context)

        # Find best agent for this intent
        best_agent, confidence = await self._find_best_agent(intent, context)

        if not best_agent:
            self.logger.info(f"No agent can handle intent: {intent}")
            return ToolResult(
                success=False,
                message=f"No agent available to handle: {intent}",
                data={"intent": intent, "available_agents": list(self.agents.keys())},
            )

        if confidence < 0.6:
            self.logger.warning(
                f"Low confidence ({confidence:.2f}) routing intent to {best_agent.name}: {intent}"
            )

        # Cache the routing decision
        self._routing_cache[cache_key] = (
            best_agent.name,
            asyncio.get_event_loop().time(),
        )

        # Execute intent with selected agent
        try:
            result = await best_agent.execute_intent(intent, context)
            await best_agent._track_execution(
                result.success, result.execution_time or 0.0
            )
            return result
        except Exception as e:
            self.logger.error(f"Agent {best_agent.name} failed to execute intent: {e}")
            await best_agent._track_execution(False, 0.0)
            return ToolResult(
                success=False,
                message=f"Agent execution failed: {str(e)}",
                data={"agent": best_agent.name, "intent": intent},
            )

    async def _find_best_agent(
        self, intent: str, context: Dict[str, Any]
    ) -> Tuple[Optional[BaseAgent], float]:
        """Find the best agent to handle an intent"""
        candidates = []

        # Get confidence scores from all agents
        for agent in self.agents.values():
            try:
                confidence = await agent.can_handle(intent, context)
                if confidence > 0:
                    candidates.append((agent, confidence))
            except Exception as e:
                self.logger.error(
                    f"Error checking if agent {agent.name} can handle intent: {e}"
                )

        if not candidates:
            return None, 0.0

        # Sort by confidence (highest first)
        candidates.sort(key=lambda x: x[1], reverse=True)

        # Return best candidate
        best_agent, best_confidence = candidates[0]

        # Log the routing decision
        if len(candidates) > 1:
            runner_up = candidates[1]
            self.logger.debug(
                f"Routing to {best_agent.name} (confidence: {best_confidence:.2f}) over {runner_up[0].name} (confidence: {runner_up[1]:.2f})"
            )
        else:
            self.logger.debug(
                f"Routing to {best_agent.name} (confidence: {best_confidence:.2f})"
            )

        return best_agent, best_confidence

    def _create_cache_key(self, intent: str, context: Dict[str, Any]) -> str:
        """Create a cache key for intent routing"""
        # Simple cache key based on intent and relevant context
        context_key = ""
        if context:
            # Include only stable context items that affect routing
            stable_keys = ["current_room", "user_id", "time_of_day"]
            context_parts = [
                f"{k}:{context.get(k)}" for k in stable_keys if k in context
            ]
            context_key = "|".join(context_parts)

        return f"{intent.lower()[:100]}#{context_key}"

    def get_agent(self, name: str) -> Optional[BaseAgent]:
        """Get a specific agent by name"""
        return self.agents.get(name)

    def list_agents(self) -> List[str]:
        """List all registered agent names"""
        return list(self.agents.keys())

    def get_agent_info(self, name: str) -> Optional[Dict[str, Any]]:
        """Get detailed information about an agent"""
        agent = self.agents.get(name)
        if not agent:
            return None

        return {
            "name": agent.name,
            "description": agent.description,
            "version": agent.version,
            "capabilities": [
                {
                    "name": cap.name,
                    "description": cap.description,
                    "examples": cap.examples,
                }
                for cap in agent.get_capabilities()
            ],
            "metrics": agent.get_metrics(),
            "configuration_help": agent.get_configuration_help(),
        }

    def get_all_agent_info(self) -> Dict[str, Dict[str, Any]]:
        """Get information about all registered agents"""
        return {name: self.get_agent_info(name) for name in self.agents.keys()}

    async def health_check_all(self) -> Dict[str, bool]:
        """Run health checks on all agents"""
        health_status = {}

        for name, agent in self.agents.items():
            try:
                health_status[name] = await agent.health_check()
            except Exception as e:
                self.logger.error(f"Health check failed for agent {name}: {e}")
                health_status[name] = False

        return health_status

    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get aggregated metrics for all agents"""
        total_executions = sum(agent.execution_count for agent in self.agents.values())
        total_successes = sum(agent.success_count for agent in self.agents.values())

        return {
            "total_agents": len(self.agents),
            "total_executions": total_executions,
            "total_successes": total_successes,
            "overall_success_rate": (total_successes / max(total_executions, 1)) * 100,
            "cache_entries": len(self._routing_cache),
            "agents": [agent.get_metrics() for agent in self.agents.values()],
        }

    def clear_cache(self):
        """Clear the routing cache"""
        self._routing_cache.clear()
        self._last_cache_clear = asyncio.get_event_loop().time()
        self.logger.debug("Cleared agent routing cache")


# Global registry instance
agent_registry = AgentRegistry()
