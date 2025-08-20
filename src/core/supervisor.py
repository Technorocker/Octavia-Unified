import asyncio
import time
import traceback
import re
import logging
import operator
import json
import os

# Load environment variables from .env file with proper cache clearing
try:
    from dotenv import load_dotenv

    # Clear problematic cached environment variables
    if "HOME_ASSISTANT_URL" in os.environ and os.environ[
        "HOME_ASSISTANT_URL"
    ].startswith("http://"):
        del os.environ["HOME_ASSISTANT_URL"]
    load_dotenv()
except ImportError:
    pass  # dotenv not available, use system environment variables

from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Callable, Literal, Optional, Sequence, List
from typing_extensions import TypedDict, Annotated
from statistics import mean
from dataclasses import dataclass

from langchain_core.messages import AIMessage, HumanMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from ollama import Client
from langgraph.graph import StateGraph, END

# Import your new prompt management system
from ..services.ai.prompts.prompt_manager import PromptManager

# Import tool integration
from ..agents.registry.agent_registry import agent_registry

# Add the IS_WORK_PC detection logic that was in your original
import platform

# Detect environment (keeping your original logic)
IS_WORK_PC = (
    platform.node().lower() in ["work-laptop", "work-desktop"]
    or os.environ.get("WORK_PC") == "true"
    or "work" in platform.node().lower()
)

logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    """State dictionary for agent workflow containing conversation context."""

    messages: Annotated[Sequence[BaseMessage], operator.add]
    sender: str
    next_action: str
    routing_confidence: float
    processing_time: float
    context: Dict[str, Any]
    user_preferences: Dict[str, Any]
    routing_history: Annotated[List[str], operator.add]
    force_worker: Optional[bool]


@dataclass
class AgentMetadata:
    """Metadata container for agent capabilities and performance."""

    capabilities: Dict[str, float]
    performance_stats: Dict[str, Any]
    load: float


class AgentRegistry:
    """Registry for managing agents and their metadata."""

    metadata: Dict[str, AgentMetadata]

    def __init__(self) -> None:
        """Initialize the registry with empty collections."""
        self.agents: Dict[str, Dict[str, Any]] = {}
        self.metadata: Dict[str, AgentMetadata] = {}
        self.request_count: int = 0
        self.response_times: List[float] = []

    def register_agent(
        self, name: str, agent_func: Callable, metadata: AgentMetadata
    ) -> None:
        """Register a new agent with the registry."""
        if not name or not agent_func or not metadata:
            raise ValueError("Name, agent function and metadata must be provided")

        self.agents[name] = {"function": agent_func, "metadata": metadata}
        self.metadata[name] = metadata
        logger.debug(f"Registered agent: {name}")

    def get_agent(self, name: str) -> Optional[Dict[str, Any]]:
        """Retrieve an agent by name."""
        return self.agents.get(name)

    def get_all_agents(self) -> Dict[str, Dict[str, Any]]:
        """Get all registered agents except the supervisor."""
        return {k: v for k, v in self.agents.items() if k != "supervisor"}

    def update_agent_metadata(self, name: str, field: str, value: Any) -> None:
        """Update a specific metadata field for an agent."""
        if name in self.metadata:
            setattr(self.metadata[name], field, value)
            logger.debug(f"Updated {name} metadata: {field}={value}")

    def remove_agent(self, name: str) -> None:
        """Remove an agent from the registry."""
        if name in self.agents:
            del self.agents[name]
        if name in self.metadata:
            del self.metadata[name]
        logger.debug(f"Removed agent: {name}")

    def record_request(self, processing_time: float) -> None:
        """Record a new request and its processing time."""
        self.request_count += 1
        self.response_times.append(processing_time)
        logger.debug(
            f"Recorded request #{self.request_count}, time: {processing_time:.2f}s"
        )

    def get_agent_stats(self, name: str) -> Optional[Dict[str, Any]]:
        """Get performance statistics for a specific agent."""
        if name not in self.metadata:
            return None

        stats = self.metadata[name].performance_stats
        return {
            "request_count": stats.get("total_requests", 0),
            "average_time": stats.get("average_response_time", 0),
            "current_load": self.metadata[name].load,
        }


class AISupervisor:
    """Main orchestrator class for managing AI agents and routing decisions."""

    VALID_AGENT_TYPES = {"home", "media", "supervisor"}
    _workflow: Any

    def __init__(
        self,
        supervisor_model: str = os.getenv(
            "OCTAVIA_SUPERVISOR_MODEL", "deepseek-coder-v2:16b-lite-instruct-q5_K_M"
        ),
        worker_model: str = "mattw/spicyboros-7b:q3_K_M",
        supervisor_gpu: int = 0,
        worker_gpu: int = 1,
        max_workers: int = 4,
        routing_threshold: float = 0.7,
        timeout_multiplier=1.5,
        MAX_SUPERVISOR_TIME=60.0,
        MIN_WORKER_TIME=5.0,
        TIMEOUT_BUFFER=0.8,
        DEFAULT_TIMEOUT=60.0,
    ) -> None:
        """Initialize the orchestrator with configuration parameters."""
        # 1. Initialize primitive/config values first
        self.supervisor_model = supervisor_model
        self.worker_model = worker_model
        self.supervisor_gpu = supervisor_gpu
        self.worker_gpu = worker_gpu
        self.max_workers = max_workers
        self.routing_threshold = routing_threshold
        self.timeout_multiplier = timeout_multiplier
        self.MAX_SUPERVISOR_TIME = MAX_SUPERVISOR_TIME
        self.MIN_WORKER_TIME = MIN_WORKER_TIME
        self.TIMEOUT_BUFFER = TIMEOUT_BUFFER
        self.DEFAULT_TIMEOUT = DEFAULT_TIMEOUT

        # 2. Initialize thread pool (depends only on max_workers)
        self.thread_pool = ThreadPoolExecutor(max_workers=max_workers)

        # 3. Initialize empty containers and new prompt manager
        self._model_cache: Dict[str, Any] = {}
        # Use the global agent registry from the new system
        self.agent_registry = agent_registry

        # Initialize the prompt management system
        self.prompt_manager = PromptManager()

        # Initialize comprehensive tool system with auto-loading
        from ..tools.registry.tool_registry import SmartToolRegistry
        from ..tools.loaders.auto_loader import ToolAutoLoader

        self.tool_registry = SmartToolRegistry()
        self.tool_auto_loader = ToolAutoLoader(self.tool_registry)

        # Auto-discover and load all tools - initialize empty for now
        self.loaded_tools = {}
        self._tools_initialized = False

        logger.debug("Tool system initialized with auto-loading framework")

        # Initialize fast router for sub-second routing
        from .fast_router import FastRouter

        self.fast_router = FastRouter()
        logger.debug("Fast router initialized for performance optimization")

        # 4. Validate configuration
        self._validate_configuration()

        # 5. Initialize legacy agents and prepare new agent registry
        self._initialize_legacy_agents()
        self._agents_initialized = False  # Flag for lazy initialization

        # 6. Initialize comprehensive model preloader for production
        from ..services.ai.model_preloader import ProductionModelPreloader

        self.model_preloader = ProductionModelPreloader()

        # 7. Preload models (legacy method + new comprehensive preloader)
        self._preload_models()
        self._check_gpu_health()

        # 7. Setup workflow
        self._workflow = self._setup_workflow()

        logger.debug("AIOrchestrator initialized with PromptManager and Tools")

    async def _initialize_tools(self):
        """Initialize the comprehensive tool system with auto-loading"""
        try:
            # Temporary direct loading for debugging
            from ..tools.implementations.information.brave_search import BraveSearchTool

            # from ..tools.implementations.media.plex_media import PlexMediaTool  # Disabled when not home

            # Load Brave Search
            brave_search = BraveSearchTool()
            brave_intents = BraveSearchTool.get_intents()
            for intent in brave_intents:
                await self.tool_registry.register_tool(brave_search, intent)

            # Load Plex Media (commented out for now - enable when home)
            # plex_media = PlexMediaTool()
            # plex_intents = PlexMediaTool.get_intents()
            # for intent in plex_intents:
            #     await self.tool_registry.register_tool(plex_media, intent)

            # Store in loaded_tools
            self.loaded_tools = {
                "brave_search": brave_search,
                # 'plex_media': plex_media  # Disabled when not home
            }

            logger.debug(
                f"Manually loaded {len(self.loaded_tools)} tools: {list(self.loaded_tools.keys())}"
            )

        except Exception as e:
            logger.error(f"Failed to initialize tools: {e}")
            import traceback

            logger.error(traceback.format_exc())
            self.loaded_tools = {}

    def _validate_configuration(self) -> None:
        """Validate initialization parameters."""
        if not self.supervisor_model or not self.worker_model:
            raise ValueError("Both supervisor and worker models must be specified")
        if self.max_workers < 1:
            raise ValueError("Max workers must be at least 1")
        if not 0 <= self.routing_threshold <= 1:
            raise ValueError("Routing threshold must be between 0 and 1")

    def _preload_models(self) -> None:
        """Preload all required models based on environment."""
        start_time = time.time()

        if IS_WORK_PC:
            logger.debug("WORK PC detected: loading shared model on single GPU")
            self._model_cache["shared"] = Client()
            # Test the connection
            try:
                self._model_cache["shared"].list()
                logger.debug(
                    f"  Ollama client connected - using model: {self.worker_model}"
                )
            except Exception as e:
                logger.error(f" Ollama client connection failed: {e}")
                raise
        else:
            logger.debug("HOME PC detected: setting up Ollama clients")

            # First try multi-GPU setup (ports 4000/4001), fall back to single Ollama
            try:
                # Try dual-GPU setup first
                supervisor_client = Client(host="http://localhost:4000")
                supervisor_client.list()  # Test connection

                worker_client = Client(host="http://localhost:4001")
                worker_client.list()  # Test connection

                # If we get here, dual-GPU setup works
                self._model_cache["supervisor"] = supervisor_client
                for agent_type in ["supervisor", "home", "media"]:
                    self._model_cache[f"worker_{agent_type}"] = worker_client

                logger.info(
                    f"Multi-GPU setup: supervisor on port 4000, workers on port 4001"
                )

                # Model preloading now handled by ProductionModelPreloader
                logger.info("Model preloading handled by ProductionModelPreloader")
                try:
                    # Old preloading logic completely disabled - handled by ProductionModelPreloader
                    logger.info("Model preloading complete in 0.0s")  # Placeholder
                except Exception as e:
                    logger.debug(f"Old preloading disabled: {e}")

            except Exception as e:
                logger.debug(
                    f"Multi-GPU setup failed: {e}, falling back to single Ollama"
                )

                # Fall back to single Ollama instance (default port 11434)
                single_client = Client()  # Default to localhost:11434
                try:
                    models = single_client.list()
                    logger.info(
                        f"Single Ollama setup: {len(models.get('models', []))} models available"
                    )

                    # Use single client for everything
                    self._model_cache["supervisor"] = single_client
                    for agent_type in ["supervisor", "home", "media"]:
                        self._model_cache[f"worker_{agent_type}"] = single_client

                    # Model preloading now handled by ProductionModelPreloader - disable legacy preloading
                    logger.info(
                        "Model preloading handled by ProductionModelPreloader (legacy preloading disabled)"
                    )

                except Exception as connection_error:
                    logger.error(f"Failed to connect to Ollama: {connection_error}")
                    raise

        logger.info("Model preloading complete in %.2fs", time.time() - start_time)

    def _check_gpu_health(self):
        """Verify CUDA and GPU are properly configured"""
        try:
            import torch

            if torch.cuda.is_available():
                logger.debug(f"GPU detected: {torch.cuda.get_device_name(0)}")
                logger.debug(
                    f"VRAM: {torch.cuda.mem_get_info()[1]/1e9:.2f}GB available"
                )
                return True
            logger.warning("No CUDA-capable GPU detected")
            return False
        except ImportError:
            logger.error("PyTorch not installed - cannot verify GPU")
            return False
        except Exception as e:
            logger.error(f"GPU check failed: {str(e)}")
            return False

    def _get_model(self, role: str, agent_type: str = "") -> Any:
        """Get the appropriate Ollama client based on role and agent type."""
        if role not in {"supervisor", "worker"}:
            raise ValueError("Role must be either 'supervisor' or 'worker'")

        if IS_WORK_PC:
            return self._model_cache["shared"]
        if role == "supervisor":
            return self._model_cache["supervisor"]
        return self._model_cache[f"worker_{agent_type}"]

    def _initialize_legacy_agents(self) -> None:
        """Initialize and register legacy agents for compatibility."""
        # Create a legacy agent registry for compatibility with existing workflow
        self.legacy_registry = AgentRegistry()

        # Register supervisor
        supervisor_metadata = AgentMetadata(
            capabilities={"routing": 1.0}, performance_stats={}, load=0.0
        )
        self.legacy_registry.register_agent(
            "supervisor",
            self._create_agent(
                role="supervisor",
                agent_type="supervisor",
            ),
            supervisor_metadata,
        )

        # Register worker agents
        agents_to_register = [
            ("home_agent", "home", {"home_automation": 1.0, "iot": 0.9}),
            ("media_agent", "media", {"media_control": 1.0, "entertainment": 0.85}),
        ]

        for name, agent_type, capabilities in agents_to_register:
            metadata = AgentMetadata(
                capabilities=capabilities, performance_stats={}, load=0.0
            )
            self.legacy_registry.register_agent(
                name,
                self._create_agent(
                    role="worker",
                    agent_type=agent_type,
                ),
                metadata,
            )

    async def _initialize_agents(self) -> None:
        """Initialize the new agent registry system."""
        if not self._agents_initialized:
            logger.debug("Setting up agent registry")
            await self.agent_registry.initialize()
            self._agents_initialized = True

    def _setup_workflow(self) -> StateGraph:
        """Simplified workflow that should prevent deadlocks"""
        workflow = StateGraph(AgentState)

        # Add optimized supervisor with fast routing
        workflow.add_node("supervisor", self._fast_supervisor_node)

        # Add LangGraph agents from the new agent registry (always add nodes)
        # Create placeholder nodes that will initialize agents when called
        workflow.add_node(
            "smart_home_langgraph", self._create_lazy_agent_node("smart_home_langgraph")
        )
        workflow.add_node(
            "media_langgraph", self._create_lazy_agent_node("media_langgraph")
        )

        # Start with supervisor only
        workflow.set_entry_point("supervisor")

        # Build routing dictionary based on available nodes
        routing_options = {"supervisor": "supervisor", "END": END}

        # Always add LangGraph agents to routing options (they will be initialized when needed)
        routing_options["smart_home_langgraph"] = "smart_home_langgraph"
        routing_options["media_langgraph"] = "media_langgraph"

        # Add routing logic with dynamic options
        workflow.add_conditional_edges(
            "supervisor",
            self.determine_next_agent,
            routing_options,
        )

        # All existing nodes can end the workflow (get nodes that were actually added)
        added_nodes = list(workflow.nodes.keys())
        for agent in added_nodes:
            workflow.add_edge(agent, END)

        # IMPORTANT: Compile with recursion limit and config
        return workflow.compile(
            checkpointer=None, interrupt_before=[], interrupt_after=[], debug=True
        )

    def determine_next_agent(self, state: AgentState) -> str:
        """The routing function using structured supervisor response"""
        try:
            # Get the last message from supervisor
            last_message = state["messages"][-1]

            # Check for routing patterns in natural language responses
            if hasattr(last_message, "content") and isinstance(
                last_message.content, str
            ):
                content_lower = last_message.content.strip().lower()

                # Check for routing patterns
                if (
                    "routing to smart home" in content_lower
                    or "smart home" in content_lower
                ):
                    logger.info("Detected smart home routing pattern")
                    return "smart_home_langgraph"
                elif "routing to media" in content_lower or "media" in content_lower:
                    logger.info("Detected media routing pattern")
                    return "media_langgraph"
                elif "routing" in content_lower:
                    # Generic routing - default to smart home for light commands
                    user_message = state["messages"][0].content.lower()
                    if any(
                        word in user_message
                        for word in ["light", "lights", "lamp", "switch"]
                    ):
                        logger.info("Detected light command - routing to smart home")
                        return "smart_home_langgraph"
                    else:
                        logger.info("Generic routing - defaulting to smart home")
                        return "smart_home_langgraph"

                # If content looks like natural language response without routing, assume it's direct
                if not last_message.content.strip().startswith("{"):
                    logger.debug("Natural language response detected - routing to END")
                    return "END"

            # Try to parse as structured JSON response (for routing cases)
            try:
                content = last_message.content.strip()

                # Extract JSON from markdown code blocks if present
                if content.startswith("```json") and content.endswith("```"):
                    json_content = content[7:-3].strip()
                elif content.startswith("```") and content.endswith("```"):
                    json_content = content[3:-3].strip()
                else:
                    json_content = content.strip()

                response_data = json.loads(json_content)
                logger.info(f"DEBUG JSON PARSED: {response_data}")

                # If it's a structured supervisor response
                if "type" in response_data and "target_agent" in response_data:
                    response_type = response_data["type"]
                    target_agent = response_data["target_agent"]
                    confidence = response_data.get("confidence", 0.0)

                    logger.info(
                        f"DEBUG ROUTING: type={response_type}, target={target_agent}, confidence={confidence:.2f}"
                    )

                    # Handle direct responses - THIS IS KEY!
                    if response_type == "direct":
                        logger.debug("Direct response - routing to END")
                        return "END"

                    # Handle routing
                    if response_type == "route" and target_agent:
                        # Map target_agent to actual agent names
                        agent_mapping = {
                            "smart_home_langgraph": "smart_home_langgraph",
                            "media_langgraph": "media_langgraph",
                            "supervisor": "supervisor",
                        }

                        mapped_agent = agent_mapping.get(target_agent, "supervisor")

                        if confidence >= self.routing_threshold:
                            # Check if agent exists in either registry
                            agent_exists = (
                                mapped_agent in self.legacy_registry.metadata
                                or (
                                    hasattr(self, "agent_registry")
                                    and self.agent_registry.get_agent(mapped_agent)
                                    is not None
                                )
                            )

                            if agent_exists:
                                logger.info(
                                    f"DEBUG: Successfully routing to {mapped_agent}"
                                )
                                return mapped_agent
                            else:
                                logger.warning(
                                    f"Agent {mapped_agent} not found in any registry, routing to END"
                                )
                                return "END"
                        else:
                            logger.warning(
                                f"Low confidence {confidence}, routing to END"
                            )
                            return "END"

                    # Handle errors
                    if response_type == "error":
                        logger.debug(" Error response - routing to END")
                        return "END"

            except (json.JSONDecodeError, KeyError) as e:
                logger.warning(f"  JSON parsing failed: {e}")
                # Fall back to legacy parsing if JSON parsing fails
                pass

            # Legacy fallback for non-structured responses
            content = last_message.content.strip()
            logger.debug(
                f"  ROUTING DEBUG: Using legacy parsing for: {content[:50]}..."
            )

            # Handle direct responses
            if content.startswith("DIRECT:") or "direct" in content.lower():
                logger.debug("Legacy direct response - routing to END")
                return "END"

            # Handle routing
            route_match = re.search(r"ROUTE_TO:\s*(\w+)", content)
            confidence_match = re.search(r"CONFIDENCE:\s*([\d.]+)", content)

            agent_name = route_match.group(1).lower() if route_match else None
            confidence = float(confidence_match.group(1)) if confidence_match else 0.8

            logger.debug(
                f"  Legacy routing: agent={agent_name}, confidence={confidence}"
            )

            if agent_name and confidence >= self.routing_threshold:
                # Normalize action
                normalized_action = self._normalize_action(agent_name)

                if normalized_action != "supervisor":
                    # Check agent load using legacy registry
                    if normalized_action in self.legacy_registry.metadata:
                        load = self.legacy_registry.metadata[normalized_action].load
                        if load < 0.9:  # Agent not overloaded
                            logger.debug(f"  Legacy routing to {normalized_action}")
                            return normalized_action

            # CRITICAL: If we can't determine routing, END the conversation
            # Don't default back to supervisor to avoid infinite loops
            logger.warning(
                "Could not determine routing - routing to END to prevent loop"
            )
            return "END"

        except Exception as e:
            logger.error(f" Routing error: {e}")
            logger.error(traceback.format_exc())
            # CRITICAL: Don't return supervisor on error - this causes loops!
            return "END"

    def _create_agent(
        self,
        role: Literal["supervisor", "worker"],
        agent_type: str,
    ) -> Callable[[AgentState], Dict[str, Any]]:
        """Factory method to create agent functions using PromptManager."""
        self._validate_agent_creation(role, agent_type)

        def agent_function(state: AgentState) -> Dict[str, Any]:
            """Process messages and return structured responses."""
            start_time = time.time()
            try:
                message = self._get_message_from_state(state, role)

                # Get prompt and schema from PromptManager
                if role == "supervisor":
                    prompt_template = self.prompt_manager.get_prompt("supervisor")
                    response_schema = self.prompt_manager.get_schema("supervisor")
                else:
                    # Map agent types to prompt manager keys
                    agent_key = f"{agent_type}_agent"
                    prompt_template = self.prompt_manager.get_prompt(agent_key)
                    response_schema = self.prompt_manager.get_schema(agent_key)

                # Generate response
                response = self._generate_structured_response(
                    prompt_template, response_schema, role, agent_type, message, state
                )

                return self._process_structured_response(
                    role=role,
                    agent_type=agent_type,
                    response=response,
                    state=state,
                    processing_time=time.time() - start_time,
                )

            except Exception as e:
                logger.error(f"Agent {agent_type} failed: {str(e)}")

                # Return error response in expected format
                return {
                    "messages": [
                        AIMessage(content=f"Error processing request: {str(e)}")
                    ],
                    "sender": (
                        f"{agent_type}_agent" if role == "worker" else "supervisor"
                    ),
                    "processing_time": time.time() - start_time,
                    "next_action": "END",
                    "routing_confidence": 0.0,
                }

        return agent_function

    def _generate_structured_response(
        self,
        prompt_template: ChatPromptTemplate,
        response_schema: type,
        role: str,
        agent_type: str,
        message: str,
        state: AgentState,
    ) -> Any:
        """Generate structured response using Ollama client."""
        try:
            # Prepare prompt variables
            prompt_vars = {"user_message": message}

            if role == "supervisor":
                prompt_vars["available_agents"] = self._get_available_agents()
            elif agent_type == "home":
                prompt_vars.update(
                    {
                        "available_devices": self._get_available_devices(),
                        "device_status": self._get_device_status(),
                    }
                )
            elif agent_type == "media":
                prompt_vars.update(
                    {
                        "available_platforms": self._get_available_platforms(),
                        "current_media": self._get_current_media(),
                    }
                )

            # Format the prompt into messages
            formatted_messages = prompt_template.format_messages(**prompt_vars)

            # Convert LangChain messages to Ollama format
            ollama_messages = []
            for msg in formatted_messages:
                if hasattr(msg, "type"):
                    role_name = "system" if msg.type == "system" else "user"
                else:
                    role_name = "user"
                ollama_messages.append({"role": role_name, "content": msg.content})

            # Get the appropriate client and model name
            client = self._get_model(role, agent_type)
            model_name = (
                self.supervisor_model if role == "supervisor" else self.worker_model
            )

            # Generate response with schema for supervisor
            schema = response_schema if role == "supervisor" else None
            content = self._generate_ollama_response(
                client, model_name, ollama_messages, schema
            )

            # Create mock response object to match existing interface
            class MockResponse:
                def __init__(self, content):
                    self.content = content

            return MockResponse(content)

        except Exception as e:
            logger.error(f"Error generating structured response: {e}")
            raise

    def _fix_supervisor_response_format(
        self, parsed_response: dict, original_message: str
    ) -> dict:
        """Convert various JSON formats to our expected SupervisorResponse format using Pydantic validation."""
        from ..services.ai.prompts.schemas.supervisor_schema import SupervisorResponse

        try:
            # First try to validate the response directly
            try:
                validated = SupervisorResponse(**parsed_response)
                return validated.model_dump()
            except Exception as e:
                logger.debug(f"Initial validation failed, attempting to fix: {e}")

            # If direct validation fails, try to construct a valid response
            response_data = {
                "response": parsed_response.get("response")
                or parsed_response.get("message")
                or "I understand your request. Let me help you with that.",
                "type": parsed_response.get("type", "direct"),
                "target_agent": parsed_response.get("target_agent"),
                "confidence": float(parsed_response.get("confidence", 0.8)),
            }

            # If type is route but no target_agent, try to determine from message
            if response_data["type"] == "route" and not response_data["target_agent"]:
                content = original_message.lower()
                if any(
                    kw in content
                    for kw in [
                        "light",
                        "temperature",
                        "thermostat",
                        "door",
                        "lock",
                        "security",
                        "home",
                    ]
                ):
                    response_data["target_agent"] = "home_agent"
                    response_data["confidence"] = 0.85
                elif any(
                    kw in content
                    for kw in [
                        "music",
                        "play",
                        "song",
                        "video",
                        "media",
                        "spotify",
                        "youtube",
                    ]
                ):
                    response_data["target_agent"] = "media_agent"
                    response_data["confidence"] = 0.85

            # Validate the constructed response
            validated = SupervisorResponse(**response_data)
            return validated.model_dump()

        except Exception as e:
            logger.error(f"Failed to validate supervisor response: {e}")
            # Fallback to a default valid response
            return SupervisorResponse(
                response="I understand your request. Let me help you with that.",
                type="direct",
                target_agent=None,
                confidence=1.0,
            ).model_dump()

    def _process_structured_response(
        self,
        role: str,
        agent_type: str,
        response: Any,
        state: AgentState,
        processing_time: float,
    ) -> Dict[str, Any]:
        """Process and format structured agent response."""
        result = {
            "messages": [AIMessage(content=response.content)],
            "sender": f"{agent_type}_agent" if role == "worker" else "supervisor",
            "processing_time": processing_time,
            "context": state.get("context", {}),
            "user_preferences": state.get("user_preferences", {}),
        }

        if role == "supervisor":
            self._process_structured_supervisor_response(response, result)

        self._update_agent_metrics(agent_type, processing_time)
        return result

    def _process_structured_supervisor_response(
        self, response: Any, result: Dict[str, Any]
    ) -> None:
        """Handle structured supervisor response processing - simplified."""
        content = response.content.strip()
        logger.debug(f"  Processing supervisor response: {content}")

        # Try to parse as JSON first
        try:
            parsed_response = json.loads(content)
            logger.debug(f"  Successfully parsed JSON: {parsed_response}")

            # Extract the user-facing response
            user_message = parsed_response.get(
                "response", "Hello! I'm OCTAVIA, how can I help?"
            )

            # Update the message with clean user response
            result["messages"] = [AIMessage(content=user_message)]

            # Handle routing logic
            response_type = parsed_response.get("type", "direct")
            target_agent = parsed_response.get("target_agent")
            confidence = parsed_response.get("confidence", 0.8)

            logger.debug(
                f"  Routing decision: type={response_type}, target={target_agent}, confidence={confidence}"
            )

            if response_type == "direct":
                result.update(
                    {
                        "next_action": "END",
                        "routing_confidence": 1.0,
                    }
                )
            elif response_type == "route" and target_agent:
                normalized_action = self._normalize_action(target_agent)
                result.update(
                    {
                        "next_action": normalized_action,
                        "routing_confidence": confidence,
                    }
                )
                if normalized_action != "supervisor":
                    self._update_agent_load(normalized_action)
            else:
                # Unknown type or error
                result.update(
                    {
                        "next_action": "END",
                        "routing_confidence": 0.0,
                    }
                )
            return

        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse JSON: {e}")
            logger.warning(f"Raw content: {content}")

            # For non-JSON responses, treat as direct response and use the content as-is
            result.update(
                {
                    "messages": [AIMessage(content=content)],
                    "next_action": "END",
                    "routing_confidence": 1.0,
                }
            )
            return

    # Helper methods for context data
    def _get_available_devices(self) -> str:
        """Get available smart home devices."""
        # TODO: Replace with actual device discovery
        return "lights, thermostat, security_system, door_locks"

    def _get_device_status(self) -> str:
        """Get current device status."""
        # TODO: Replace with actual device status
        return "All devices online and responsive"

    def _get_available_platforms(self) -> str:
        """Get available media platforms."""
        # TODO: Replace with actual platform discovery
        return "spotify, youtube, local_files"

    def _get_current_media(self) -> str:
        """Get currently playing media."""
        # TODO: Replace with actual media status
        return "No media currently playing"

    def _validate_agent_creation(self, role: str, agent_type: str) -> None:
        """Validate agent creation parameters."""
        if role not in {"supervisor", "worker"}:
            raise ValueError("Role must be 'supervisor' or 'worker'")
        if agent_type not in self.VALID_AGENT_TYPES:
            raise ValueError(f"Invalid agent type: {agent_type}")

    def _get_available_agents(self) -> str:
        """Generate formatted string of available agents."""
        available_agents = []

        # Include legacy agents
        if hasattr(self, "legacy_registry") and self.legacy_registry.metadata:
            for name, meta in self.legacy_registry.metadata.items():
                if name != "supervisor":
                    available_agents.append(
                        f"- {name}: {', '.join(meta.capabilities.keys())}"
                    )

        # Include new agents from the agent registry
        if hasattr(self, "_agents_initialized") and self._agents_initialized:
            for agent_name in self.agent_registry.list_agents():
                if agent_name not in ["supervisor"]:  # Avoid duplicates
                    agent_info = self.agent_registry.get_agent_info(agent_name)
                    if agent_info:
                        capabilities = [
                            cap["name"] for cap in agent_info["capabilities"]
                        ]
                        available_agents.append(
                            f"- {agent_name}: {', '.join(capabilities)}"
                        )

        return (
            "\n".join(available_agents)
            if available_agents
            else "No specialized agents available"
        )

    def _get_message_from_state(self, state: AgentState, role: str) -> str:
        """Extract and validate message from state."""
        message_index = -1 if role == "supervisor" else 0
        message = state["messages"][message_index].content

        if not message or not isinstance(message, str):
            raise ValueError("Message must be non-empty string")

        return message

    def _normalize_action(self, action: str) -> str:
        """Normalize action to valid values."""
        if action in {"finish", "end"}:
            return "END"
        if action in {"home_agent", "media_agent"}:
            return action
        return "supervisor"

    def _update_agent_metrics(self, agent_type: str, processing_time: float) -> None:
        """Update performance metrics for agent."""
        if agent_type in self.legacy_registry.metadata:
            stats = self.legacy_registry.metadata[agent_type].performance_stats
            stats["total_requests"] = stats.get("total_requests", 0) + 1
            stats["last_response_time"] = processing_time
            stats["average_response_time"] = (
                stats.get("average_response_time", 0) * (stats["total_requests"] - 1)
                + processing_time
            ) / stats["total_requests"]

    def _update_agent_load(self, agent_name: str) -> None:
        """Update load for specified agent."""
        if agent_name in self.legacy_registry.metadata:
            current_load = self.legacy_registry.metadata[agent_name].load
            self.legacy_registry.update_agent_metadata(
                agent_name, "load", min(1.0, current_load + 0.1)
            )

    def _generate_ollama_response(
        self, client, model_name: str, messages: list, response_schema=None
    ) -> str:
        """Generate response using Ollama client - simplified approach."""
        try:
            # Prepare the request
            request_params = {
                "model": model_name,
                "messages": messages,
                "options": {
                    "temperature": 0.1 if "supervisor" in model_name else 0.2,
                    "num_ctx": 4096,
                    "num_predict": 256,
                    "repeat_penalty": 1.1,
                    "top_k": 40,
                    "top_p": 0.9,
                },
            }

            # Only add format for supervisor with explicit schema
            if response_schema and "supervisor" in model_name:
                try:
                    # Try Pydantic v2 first
                    schema_dict = response_schema.model_json_schema()
                except AttributeError:
                    # Fall back to Pydantic v1
                    schema_dict = response_schema.schema()

                # Add format constraint
                request_params["format"] = schema_dict
                logger.debug(f"  Using JSON format for supervisor")

            logger.debug(f"  Ollama request: model={model_name}")

            # Make the request
            response = client.chat(**request_params)
            content = response["message"]["content"].strip()

            logger.debug(f"  Raw Ollama response: {content}")

            # If we're expecting JSON format, try to extract clean JSON
            if response_schema and "supervisor" in model_name:
                # Try to extract clean JSON from potentially messy response
                clean_json = self._extract_json_from_text(content)
                if clean_json:
                    logger.debug(f"  Extracted clean JSON: {clean_json}")
                    return clean_json
                else:
                    logger.warning(
                        f"  Could not extract valid JSON from response, using fallback"
                    )
                    # Create fallback response
                    return self._create_fallback_json_response(content, response_schema)

            return content

        except Exception as e:
            logger.error(f" Ollama generation failed: {e}")
            raise

    def _extract_json_from_text(self, text: str) -> Optional[str]:
        """Try to extract JSON from text that might have extra content."""
        try:
            # Look for JSON-like patterns
            import re

            # Try to find content between first { and last }
            start_idx = text.find("{")
            if start_idx == -1:
                return None

            # Find the matching closing brace by counting
            brace_count = 0
            end_idx = -1
            for i in range(start_idx, len(text)):
                if text[i] == "{":
                    brace_count += 1
                elif text[i] == "}":
                    brace_count -= 1
                    if brace_count == 0:
                        end_idx = i
                        break

            if end_idx > start_idx:
                potential_json = text[start_idx : end_idx + 1]
                # Validate it's actually JSON
                json.loads(potential_json)
                return potential_json

            # Try to find content between square brackets (for arrays)
            json_match = re.search(r"\[.*\]", text, re.DOTALL)
            if json_match:
                potential_json = json_match.group(0)
                json.loads(potential_json)
                return potential_json

        except (json.JSONDecodeError, AttributeError):
            pass

        return None

    def _create_fallback_json_response(self, content: str, response_schema) -> str:
        """Create a fallback JSON response when parsing fails."""
        try:
            # For supervisor responses, create a direct response
            if (
                hasattr(response_schema, "__name__")
                and "supervisor" in response_schema.__name__.lower()
            ):
                return json.dumps(
                    {
                        "response": (
                            content[:200]
                            if content
                            else "Hello! I'm OCTAVIA, how can I help?"
                        ),
                        "type": "direct",
                        "target_agent": None,
                        "confidence": 1.0,
                    }
                )
            else:
                # For other agents, create a simple response
                return json.dumps(
                    {
                        "response": (
                            content[:200] if content else "I understand your request."
                        ),
                        "action": "complete",
                    }
                )
        except Exception:
            return self._create_emergency_fallback_response(response_schema)

    def _create_emergency_fallback_response(self, response_schema) -> str:
        """Create an emergency fallback response when all else fails."""
        if (
            hasattr(response_schema, "__name__")
            and "supervisor" in response_schema.__name__.lower()
        ):
            return json.dumps(
                {
                    "response": "Hello! I'm OCTAVIA, how can I help?",
                    "type": "direct",
                    "target_agent": None,
                    "confidence": 1.0,
                }
            )
        else:
            return json.dumps({"response": "I'm ready to help!", "action": "complete"})

    async def run(self, input_text: str, timeout: float = 30.0) -> Dict[str, Any]:
        """Simplified run method to prevent deadlocks"""
        if not input_text or not isinstance(input_text, str):
            raise ValueError("Input text must be a non-empty string")

        logger.debug(f"Processing: '{input_text[:50]}...' (timeout: {timeout}s)")
        start_time = time.time()

        try:
            # Set a higher recursion limit if needed
            config = {"recursion_limit": 50}  # Increase from default 25

            result = await asyncio.wait_for(
                self._workflow.ainvoke(
                    {
                        "messages": [HumanMessage(content=input_text)],
                        "context": {},
                        "user_preferences": {},
                        "routing_history": [],
                    },
                    config=config,  # Pass the config here
                ),
                timeout=timeout,
            )

            processing_time = time.time() - start_time
            logger.debug(f"  Completed in {processing_time:.2f}s")

            if not isinstance(result, dict):
                raise ValueError("Workflow result is not a dict")

            result["total_processing_time"] = processing_time
            return result

        except asyncio.TimeoutError:
            processing_time = time.time() - start_time
            logger.error(
                f"  Processing timeout after {processing_time:.2f}s for: '{input_text[:50]}...'"
            )

            return {
                "messages": [
                    HumanMessage(content=input_text),
                    AIMessage(content="Processing timed out. Please try again...."),
                ],
                "sender": "timeout_handler",
                "total_processing_time": processing_time,
                "timeout": True,
            }

        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f" Processing error after {processing_time:.2f}s: {e}")
            logger.error(traceback.format_exc())
            raise

    async def voice_optimized_run(
        self, input_message: str, retries: int = 1, timeout: float = 30.0
    ) -> Dict[str, Any]:
        """Voice-optimized processing with comprehensive tool integration"""
        for attempt in range(retries + 1):
            try:
                # Lazy-load tools on first use
                if not self._tools_initialized:
                    await self._initialize_tools()
                    self._tools_initialized = True

                # Lazy-load agents on first use
                if not self._agents_initialized:
                    await self._initialize_agents()

                # Let supervisor analyze input and decide whether to use agents
                # This is where the supervisor (Mixtral) makes the intelligent routing decision

                # Use smart tool registry to find relevant tools
                if hasattr(self, "tool_registry"):
                    relevant_tools, tool_context = (
                        self.tool_registry.get_relevant_tools_for_query(input_message)
                    )

                    if relevant_tools:
                        # Execute the most relevant tool
                        tool_result = await self._execute_smart_tool(
                            input_message, relevant_tools[0]
                        )
                        if tool_result and tool_result.success:
                            # Tool was successful, format response with tool data
                            enhanced_result = await self._process_with_tool_data(
                                input_message, tool_result
                            )
                            return enhanced_result

                # Fall back to normal AI processing with configurable timeout
                result = await self.run(input_message, timeout=timeout)

                if result.get("timeout"):
                    logger.warning(f"Voice timeout on attempt {attempt + 1}")
                    if attempt < retries:
                        continue

                return result

            except Exception as e:
                if attempt < retries:
                    logger.warning(
                        f"Voice attempt {attempt + 1} failed: {e}, retrying..."
                    )
                    await asyncio.sleep(0.5)
                else:
                    logger.error(
                        f"Voice processing failed after {retries + 1} attempts"
                    )
                    raise

    async def _execute_smart_tool(
        self, input_message: str, tool_name: str
    ) -> Optional[Any]:
        """Execute tool using the comprehensive tool framework"""
        try:
            if not hasattr(self, "loaded_tools") or tool_name not in self.loaded_tools:
                logger.warning(f"Tool not found: {tool_name}")
                return None

            tool = self.loaded_tools[tool_name]
            logger.debug(f"Executing tool: {tool_name}")

            # For Brave Search tool, determine if local or web search
            if tool_name == "brave_search":
                # Check for local search indicators
                local_indicators = [
                    "near me",
                    "nearby",
                    "close to",
                    "around here",
                    "local",
                    "in my area",
                ]
                query_lower = input_message.lower()

                if any(indicator in query_lower for indicator in local_indicators):
                    result = await tool.execute("search_local", query=input_message)
                else:
                    result = await tool.execute("search_web", query=input_message)
                return result

            # For Plex Media tool, determine appropriate capability
            if tool_name == "plex_media":
                query_lower = input_message.lower()

                # Control keywords for playback control
                control_keywords = [
                    "pause",
                    "resume",
                    "stop",
                    "skip",
                    "volume",
                    "next",
                    "previous",
                ]
                if any(keyword in query_lower for keyword in control_keywords):
                    result = await tool.execute(
                        "control_playback", action=input_message
                    )
                    return result

                # Play keywords for direct playback
                play_keywords = ["play", "watch", "put on", "start"]
                if any(keyword in query_lower for keyword in play_keywords):
                    # Extract content from query (remove play/watch commands)
                    content_query = input_message
                    for keyword in play_keywords:
                        content_query = (
                            content_query.lower().replace(keyword, "").strip()
                        )
                    result = await tool.execute("search_media", query=content_query)
                    return result

                # Library info keywords
                info_keywords = ["what", "show", "list", "library", "have"]
                if any(keyword in query_lower for keyword in info_keywords):
                    result = await tool.execute("get_library_info")
                    return result

                # Default to search
                result = await tool.execute("search_media", query=input_message)
                return result

            # For other tools, determine the appropriate capability
            capabilities = tool.capabilities
            if capabilities:
                # Use the first available capability
                result = await tool.execute(capabilities[0].name, query=input_message)
                return result

        except Exception as e:
            logger.error(f"Tool execution failed: {e}")
            return None

        return None

    async def _process_with_tool_data(
        self, original_query: str, tool_result: Any
    ) -> Dict[str, Any]:
        """Process AI response enhanced with tool data"""
        try:
            if not tool_result or not tool_result.success:
                logger.warning(
                    "Tool result was not successful, falling back to normal processing"
                )
                return await self.run(original_query, timeout=30.0)

            # Create search summary for the AI
            if hasattr(tool_result, "data") and tool_result.data:
                search_summary = self._create_search_summary(tool_result.data)

                # Enhanced prompt with search context
                enhanced_prompt = f"""User Query: {original_query}

Web Search Results:
{search_summary}

Please provide a comprehensive response using the search results above. Focus on being accurate and helpful while incorporating the most relevant information from the search results."""

                # Process with enhanced context
                result = await self.run(enhanced_prompt, timeout=30.0)

                # Add metadata about tool usage
                result["tool_used"] = "brave_search"
                result["search_successful"] = True

                return result
            else:
                logger.warning("Tool result had no data")
                return await self.run(original_query, timeout=30.0)

        except Exception as e:
            logger.error(f"Error processing with tool data: {e}")
            return await self.run(original_query, timeout=30.0)

    def _create_search_summary(self, search_data: Dict) -> str:
        """Create concise summary of search results for AI context"""
        try:
            if not search_data or not search_data.get("results"):
                return "No search results available."

            results = search_data.get("results", [])[:3]  # Top 3 results
            query = search_data.get("query", "search query")

            summary_lines = [f"Search results for '{query}':"]

            for i, result in enumerate(results, 1):
                title = result.get("title", "Untitled")
                description = result.get("description", "No description")
                url = result.get("url", "")

                # Truncate description for conciseness
                if len(description) > 150:
                    description = description[:147] + "..."

                summary_lines.append(f"{i}. {title}")
                summary_lines.append(f"   {description}")
                if url:
                    summary_lines.append(f"   Source: {url}")
                summary_lines.append("")  # Empty line for spacing

            return "\n".join(summary_lines)

        except Exception as e:
            logger.error(f"Error creating search summary: {e}")
            return "Error processing search results."

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get comprehensive performance statistics."""
        stats = {
            "system": {
                "models_cached": list(self._model_cache.keys()),
                "thread_pool_active": (
                    len(self.thread_pool._threads)
                    if hasattr(self.thread_pool, "_threads")
                    else 0
                ),
                "prompt_manager": {
                    "available_prompts": list(self.prompt_manager._prompts.keys()),
                    "available_schemas": list(self.prompt_manager._schemas.keys()),
                },
            },
            "legacy_agents": {},
            "new_agents": {},
        }

        # Legacy registry stats
        if hasattr(self, "legacy_registry"):
            stats["system"][
                "legacy_total_requests"
            ] = self.legacy_registry.request_count
            stats["system"]["legacy_average_response_time"] = (
                mean(self.legacy_registry.response_times)
                if self.legacy_registry.response_times
                else 0
            )
            stats["system"]["legacy_active_agents"] = len(self.legacy_registry.agents)

            for name, metadata in self.legacy_registry.metadata.items():
                agent_stats = self.legacy_registry.get_agent_stats(name)
                if agent_stats:
                    stats["legacy_agents"][name] = {
                        **agent_stats,
                        "capabilities": metadata.capabilities,
                        "performance": {
                            "last_response_time": metadata.performance_stats.get(
                                "last_response_time", 0
                            ),
                            "total_requests": metadata.performance_stats.get(
                                "total_requests", 0
                            ),
                            "average_response_time": metadata.performance_stats.get(
                                "average_response_time", 0
                            ),
                        },
                    }

        # New agent registry stats
        if hasattr(self, "_agents_initialized") and self._agents_initialized:
            stats["system"][
                "new_agents_metrics"
            ] = self.agent_registry.get_metrics_summary()
            stats["new_agents"] = self.agent_registry.get_all_agent_info()

        return stats

    def check_health(self) -> bool:
        """Check if orchestrator is healthy."""
        try:
            # Test thread pool
            future = self.thread_pool.submit(lambda: 1)
            thread_pool_ok = future.result(timeout=1) == 1

            # Test model connectivity
            test_client = self._get_model("supervisor", "supervisor")
            models = test_client.list()
            model_ok = len(models.get("models", [])) > 0

            return thread_pool_ok and model_ok
        except Exception:
            return False

    def _create_lazy_agent_node(self, agent_name: str):
        """Create a lazy-loading node that initializes the agent when called"""

        def lazy_agent_node(state: AgentState) -> Dict[str, Any]:
            start_time = time.time()

            try:
                # Initialize agents if not already done
                if not self._agents_initialized:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    try:
                        loop.run_until_complete(self._initialize_agents())
                    finally:
                        loop.close()

                # Get the initialized agent
                agent = self.agent_registry.get_agent(agent_name)
                if not agent:
                    raise ValueError(
                        f"Agent {agent_name} not found after initialization"
                    )

                # Extract user message
                message = self._get_message_from_state(state, "worker")

                # Run the agent synchronously
                import threading

                result_container = {}
                exception_container = {}

                def run_agent():
                    try:
                        new_loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(new_loop)
                        result = new_loop.run_until_complete(agent.run(message))
                        result_container["result"] = str(result)  # Ensure string result
                        new_loop.close()
                    except Exception as e:
                        exception_container["error"] = e

                thread = threading.Thread(target=run_agent)
                thread.start()
                thread.join(timeout=30.0)

                if "error" in exception_container:
                    raise exception_container["error"]
                elif "result" not in result_container:
                    raise TimeoutError(f"Agent {agent_name} execution timed out")

                response_content = result_container["result"]
                processing_time = time.time() - start_time

                return {
                    "messages": state["messages"]
                    + [AIMessage(content=response_content)],
                    "sender": agent_name,
                    "processing_time": processing_time,
                    "context": state.get("context", {}),
                    "user_preferences": state.get("user_preferences", {}),
                    "routing_history": state.get("routing_history", []) + [agent_name],
                }

            except Exception as e:
                processing_time = time.time() - start_time
                error_msg = f"Agent {agent_name} error: {str(e)}"

                return {
                    "messages": state["messages"] + [AIMessage(content=error_msg)],
                    "sender": agent_name,
                    "processing_time": processing_time,
                    "context": state.get("context", {}),
                    "user_preferences": state.get("user_preferences", {}),
                    "routing_history": state.get("routing_history", []) + [agent_name],
                }

        return lazy_agent_node

    def _create_langgraph_node_function(
        self, langgraph_agent
    ) -> Callable[[AgentState], Dict[str, Any]]:
        """Create a wrapper function to integrate LangGraph agents with supervisor workflow."""

        def langgraph_node(state: AgentState) -> Dict[str, Any]:
            """Process state through LangGraph agent and return supervisor-compatible response."""
            start_time = time.time()

            try:
                # Extract the user message from state
                message = self._get_message_from_state(state, "worker")

                # Run the LangGraph agent asynchronously
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # If we're already in an async context, create a new thread
                    import threading

                    result_container = {}
                    exception_container = {}

                    def run_in_thread():
                        try:
                            new_loop = asyncio.new_event_loop()
                            asyncio.set_event_loop(new_loop)
                            result_container["result"] = new_loop.run_until_complete(
                                langgraph_agent.run(message)
                            )
                            new_loop.close()
                        except Exception as e:
                            exception_container["error"] = e

                    thread = threading.Thread(target=run_in_thread)
                    thread.start()
                    thread.join(timeout=30.0)  # 30 second timeout

                    if "error" in exception_container:
                        raise exception_container["error"]
                    elif "result" not in result_container:
                        raise TimeoutError("LangGraph agent execution timed out")

                    response_content = result_container["result"]
                else:
                    # We can run directly
                    response_content = loop.run_until_complete(
                        langgraph_agent.run(message)
                    )

                processing_time = time.time() - start_time

                # Return supervisor-compatible response
                return {
                    "messages": [AIMessage(content=response_content)],
                    "sender": "smart_home_langgraph",
                    "processing_time": processing_time,
                    "next_action": "END",
                    "routing_confidence": 1.0,
                }

            except Exception as e:
                logger.error(f"LangGraph agent failed: {e}")
                processing_time = time.time() - start_time

                return {
                    "messages": [
                        AIMessage(
                            content=f"I encountered an error processing your smart home request: {str(e)}"
                        )
                    ],
                    "sender": "smart_home_langgraph",
                    "processing_time": processing_time,
                    "next_action": "END",
                    "routing_confidence": 0.0,
                }

        return langgraph_node

    def _create_fallback_json_response(self, content: str, response_schema) -> str:
        """Create a fallback JSON response when parsing fails."""
        try:
            # Create a simple fallback response
            fallback = {
                "response": content[:200] + "..." if len(content) > 200 else content,
                "type": "direct",
                "target_agent": None,
                "confidence": 0.5,
            }
            return json.dumps(fallback)
        except Exception:
            # Ultimate fallback
            return '{"response": "Processing error", "type": "direct", "target_agent": null, "confidence": 0.0}'

    def _fast_supervisor_node(self, state: AgentState) -> AgentState:
        """
        Optimized supervisor node with fast routing
        Routes 80% of requests in <50ms without LLM calls
        """
        start_time = time.time()

        # Extract the user's message
        messages = state.get("messages", [])
        if not messages:
            return self._create_error_state(state, "No messages to process", start_time)

        # Get the latest human message
        human_message = None
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                human_message = message.content
                break

        if not human_message:
            return self._create_error_state(state, "No human message found", start_time)

        try:
            # Step 1: Try fast routing first
            fast_result = self.fast_router.route_fast(human_message)

            logger.info(
                f"Fast routing: {fast_result.route_type.value} (confidence: {fast_result.confidence:.2f}, time: {fast_result.processing_time*1000:.1f}ms)"
            )

            # Step 2: If fast routing is confident, use it directly
            if fast_result.bypass_llm and fast_result.confidence > 0.8:
                processing_time = time.time() - start_time

                # Route directly to the appropriate agent
                target_agent = self._map_route_to_agent(fast_result.route_type)

                # Update state with fast routing decision
                state.update(
                    {
                        "messages": state["messages"] + [AIMessage(content="Routing")],
                        "sender": "supervisor",
                        "next_action": target_agent,
                        "routing_confidence": fast_result.confidence,
                        "processing_time": processing_time,
                        "context": {
                            **state.get("context", {}),
                            **(fast_result.extracted_context or {}),
                        },
                    }
                )

                logger.info(
                    f"Fast path routing completed in {processing_time*1000:.1f}ms -> {target_agent}"
                )
                return state

            # Step 3: Fall back to LLM routing for complex/ambiguous requests
            logger.info(
                f"Fast routing insufficient (confidence: {fast_result.confidence:.2f}), falling back to LLM"
            )
            return self._llm_supervisor_fallback(state, start_time)

        except Exception as e:
            logger.error(f"Fast supervisor error: {e}")
            return self._llm_supervisor_fallback(state, start_time)

    def _map_route_to_agent(self, route_type) -> str:
        """Map fast route types to agent names"""
        from .fast_router import RouteType

        mapping = {
            RouteType.SMART_HOME: "smart_home_langgraph",
            RouteType.MEDIA: "media_langgraph",
            RouteType.INFORMATION: "supervisor",  # Handle info requests with supervisor
            RouteType.GENERAL: "supervisor",
            RouteType.UNKNOWN: "supervisor",
        }

        return mapping.get(route_type, "supervisor")

    def _llm_supervisor_fallback(
        self, state: AgentState, start_time: float
    ) -> AgentState:
        """Fallback to original LLM-based supervisor routing"""
        try:
            # Get the original supervisor function from legacy registry
            supervisor_data = self.legacy_registry.get_agent("supervisor")
            if supervisor_data and "function" in supervisor_data:
                # Call the original supervisor function
                result_state = supervisor_data["function"](state)

                # Update timing
                processing_time = time.time() - start_time
                result_state["processing_time"] = processing_time

                logger.info(
                    f"LLM fallback routing completed in {processing_time*1000:.1f}ms"
                )
                return result_state
            else:
                return self._create_error_state(
                    state, "Supervisor function not found", start_time
                )

        except Exception as e:
            logger.error(f"LLM supervisor fallback error: {e}")
            return self._create_error_state(
                state, f"Routing failed: {str(e)}", start_time
            )

    def _create_error_state(
        self, state: AgentState, error_message: str, start_time: float
    ) -> AgentState:
        """Create an error state for routing failures"""
        processing_time = time.time() - start_time

        state.update(
            {
                "messages": state.get("messages", [])
                + [AIMessage(content=f"Error: {error_message}")],
                "sender": "supervisor",
                "next_action": "END",
                "routing_confidence": 0.0,
                "processing_time": processing_time,
            }
        )

        return state
