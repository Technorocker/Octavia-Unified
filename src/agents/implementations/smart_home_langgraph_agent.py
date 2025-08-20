"""
LangGraph-based Smart Home Entertainment Agent for OCTAVIA
Enhanced architecture with workflow nodes for intelligent smart home coordination
Uses existing MongoDB + Qdrant infrastructure for memory and context
"""

import asyncio
import logging
import os
import re
import time
import traceback
from datetime import datetime
from dataclasses import dataclass
from typing import Dict, List, Any, Optional, TypedDict, Annotated

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass  # dotenv not available, use system environment variables

# LangGraph imports
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage

# Import existing components
from .smart_home_entertainment_agent import SmartHomeEntertainmentAgent
from ..base.base_agent import BaseAgent
from ...tools.base.base_tool import ToolResult
from ...tools.registry.tool_registry import ToolRegistry
from ...tools.implementations.home_automation.hass_integration import HomeAssistantTool


class SmartHomeState(TypedDict):
    """State object for LangGraph workflow"""

    messages: Annotated[List[BaseMessage], add_messages]
    intent: str
    intent_type: str
    confidence: float
    room: Optional[str]
    context: Dict[str, Any]
    tools_to_use: List[str]
    tool_results: List[ToolResult]
    response: str
    execution_time: float


@dataclass
class NodeResult:
    """Result from a LangGraph node execution"""

    success: bool
    data: Any = None
    next_node: Optional[str] = None
    message: str = ""


class SmartHomeLangGraphAgent(BaseAgent):
    """
    LangGraph-powered Smart Home Agent
    Uses workflow nodes for intelligent coordination and decision-making
    """

    def __init__(self):
        super().__init__(
            name="smart_home_langgraph",
            description="LangGraph-powered smart home coordination with memory and workflow intelligence",
            version="2.0.0",
        )

        # Initialize legacy agent for configuration and tools
        self.legacy_agent = SmartHomeEntertainmentAgent()

        # Configuration (inherited from legacy agent)
        self.ha_url = self.legacy_agent.ha_url
        self.ha_token = self.legacy_agent.ha_token
        self.plex_url = self.legacy_agent.plex_url
        self.plex_token = self.legacy_agent.plex_token
        self.config = self.legacy_agent.config
        self.rooms = self.legacy_agent.rooms

        # Tools
        self.ha_tool = None
        self.plex_tool = None

        # LangGraph workflow
        self.workflow = None
        self.compiled_graph = None

        # Memory and context (prepare for MongoDB/Qdrant integration)
        self.conversation_memory = []
        self.context_cache = {}

        self.logger = logging.getLogger(__name__)

        # Home Assistant tool will load its own configuration from environment

        # Build the workflow
        self._build_workflow()

    def _build_workflow(self):
        """Build the LangGraph workflow with 5 nodes"""

        # Create the workflow graph
        workflow = StateGraph(SmartHomeState)

        # Add nodes
        workflow.add_node("intent_classification", self._intent_node)
        workflow.add_node("context_retrieval", self._context_node)
        workflow.add_node("planning", self._planning_node)
        workflow.add_node("execution", self._execution_node)
        workflow.add_node("response_generation", self._response_node)

        # Define the flow
        workflow.add_edge(START, "intent_classification")
        workflow.add_edge("intent_classification", "context_retrieval")
        workflow.add_edge("context_retrieval", "planning")
        workflow.add_edge("planning", "execution")
        workflow.add_edge("execution", "response_generation")
        workflow.add_edge("response_generation", END)

        # Compile the workflow
        self.workflow = workflow
        self.compiled_graph = workflow.compile()

        self.logger.info("LangGraph workflow compiled successfully")

    async def initialize(self):
        """Initialize agent and get required tools"""
        # Initialize legacy agent first
        success = await self.legacy_agent.initialize()
        if not success:
            return False

        # Get tools from registry
        self.ha_tool = await ToolRegistry.get_tool("home_assistant")
        self.plex_tool = await ToolRegistry.get_tool("plex_media")

        if not self.ha_tool:
            self.logger.warning("Home Assistant tool not available")

        self.logger.info("LangGraph Smart Home Agent initialized successfully")
        return True

    async def can_handle(self, intent: str, context: Dict[str, Any] = None) -> float:
        """Use intent classification node to determine handling confidence"""
        try:
            # Create initial state
            initial_state = SmartHomeState(
                messages=[HumanMessage(content=intent)],
                intent=intent,
                intent_type="",
                confidence=0.0,
                room=None,
                context=context or {},
                tools_to_use=[],
                tool_results=[],
                response="",
                execution_time=0.0,
            )

            # Run only the intent classification node
            result = await self._intent_node(initial_state)
            return result["confidence"]

        except Exception as e:
            self.logger.error(f"Error in can_handle: {e}")
            return 0.0

    async def execute_intent(
        self, intent: str, context: Dict[str, Any] = None
    ) -> ToolResult:
        """Execute intent through LangGraph workflow"""
        start_time = time.time()
        self.logger.info(f"Starting LangGraph workflow execution for: {intent}")

        try:
            # Fast path for simple lighting commands - skip LangGraph workflow overhead
            if "light" in intent.lower() and (
                "on" in intent.lower()
                or "off" in intent.lower()
                or "toggle" in intent.lower()
            ):
                self.logger.info("Using fast path for lighting command")
                result = await self._execute_lighting_command(
                    intent, self._extract_room_from_intent(intent)
                )
                return result

            # Create initial state
            initial_state = SmartHomeState(
                messages=[HumanMessage(content=intent)],
                intent=intent,
                intent_type="",
                confidence=0.0,
                room=None,
                context=context or {},
                tools_to_use=[],
                tool_results=[],
                response="",
                execution_time=0.0,
            )

            # Execute the workflow
            self.logger.info("Executing LangGraph workflow")
            final_state = await self.compiled_graph.ainvoke(initial_state)

            execution_time = time.time() - start_time

            # Extract results
            success = len(final_state["tool_results"]) > 0 and any(
                result.success for result in final_state["tool_results"]
            )

            return ToolResult(
                success=success,
                message=final_state["response"],
                data={
                    "intent_type": final_state["intent_type"],
                    "room": final_state["room"],
                    "tools_used": final_state["tools_to_use"],
                    "workflow_results": [
                        {
                            "success": result.success,
                            "message": result.message,
                            "data": result.data,
                        }
                        for result in final_state["tool_results"]
                    ],
                },
                execution_time=execution_time,
            )

        except Exception as e:
            execution_time = time.time() - start_time
            self.logger.error(f"Workflow execution failed: {e}")

            return ToolResult(
                success=False,
                message=f"Smart home operation failed: {str(e)}",
                execution_time=execution_time,
            )

    # ================================
    # LANGGRAPH WORKFLOW NODES
    # ================================

    async def _intent_node(self, state: SmartHomeState) -> SmartHomeState:
        """Node 1: Classify the intent and determine confidence"""
        intent = state["intent"]
        intent_lower = intent.lower()

        # Use the legacy agent's classification logic
        confidence = await self.legacy_agent.can_handle(intent, state["context"])

        # Determine intent type
        intent_type = "unknown"
        if any(
            word in intent_lower
            for word in ["play", "watch", "pause", "stop", "resume", "volume", "mute"]
        ):
            intent_type = "entertainment"
        elif any(word in intent_lower for word in ["light", "lights", "dim", "bright"]):
            intent_type = "lighting"
        elif any(
            word in intent_lower
            for word in ["temperature", "thermostat", "ac", "heat", "climate"]
        ):
            intent_type = "climate"
        elif any(
            word in intent_lower for word in ["turn on", "turn off", "switch", "fan"]
        ):
            intent_type = "device_control"
        elif any(word in intent_lower for word in ["movie mode", "bedtime", "scene"]):
            intent_type = "scene"
        elif any(
            word in intent_lower for word in ["status", "what's", "show me", "list"]
        ):
            intent_type = "information"

        # Extract room from intent
        room = self._extract_room_from_intent(intent)

        # Update state
        state["confidence"] = confidence
        state["intent_type"] = intent_type
        state["room"] = room

        self.logger.debug(
            f"Intent classified: {intent_type} (confidence: {confidence:.2f}, room: {room})"
        )

        return state

    async def _context_node(self, state: SmartHomeState) -> SmartHomeState:
        """Node 2: Retrieve relevant context and memory"""
        # TODO: Integrate with Qdrant for semantic search
        # For now, use basic context from current state

        context = state["context"].copy()

        # Add room context if identified
        if state["room"]:
            room_config = self.rooms.get(state["room"])
            if room_config:
                context["room_config"] = {
                    "name": room_config.name,
                    "devices": {
                        "lights": room_config.lights,
                        "switches": room_config.switches,
                        "tv": room_config.tv_entity,
                        "plex_client": room_config.plex_client,
                    },
                }

        # Add recent conversation context
        if len(self.conversation_memory) > 0:
            context["recent_interactions"] = self.conversation_memory[
                -3:
            ]  # Last 3 interactions

        state["context"] = context

        self.logger.debug(f"Context retrieved for intent type: {state['intent_type']}")

        return state

    async def _planning_node(self, state: SmartHomeState) -> SmartHomeState:
        """Node 3: Plan which tools to use and in what order"""
        tools_to_use = []
        intent_type = state["intent_type"]

        # Determine tools based on intent type
        if intent_type == "entertainment":
            if self.plex_tool:
                tools_to_use.append("plex_media")
            if self.ha_tool:  # May need to control TV/sound
                tools_to_use.append("home_assistant")

        elif intent_type in ["lighting", "climate", "device_control"]:
            if self.ha_tool:
                tools_to_use.append("home_assistant")

        elif intent_type == "scene":
            # Scenes typically need both tools
            if self.ha_tool:
                tools_to_use.append("home_assistant")
            if self.plex_tool:
                tools_to_use.append("plex_media")

        elif intent_type == "information":
            # Information requests can use both
            if self.ha_tool:
                tools_to_use.append("home_assistant")
            if self.plex_tool:
                tools_to_use.append("plex_media")

        state["tools_to_use"] = tools_to_use

        self.logger.debug(f"Planned tools for {intent_type}: {tools_to_use}")

        return state

    async def _execution_node(self, state: SmartHomeState) -> SmartHomeState:
        """Node 4: Execute the planned tools"""
        tool_results = []

        try:
            intent_type = state["intent_type"]
            tools_to_use = state["tools_to_use"]
            intent = state["intent"]
            room = state["room"]

            # Execute based on intent type and planned tools
            if intent_type == "lighting" and "home_assistant" in tools_to_use:
                result = await self._execute_lighting_command(intent, room)
                tool_results.append(result)

            elif intent_type == "entertainment" and "plex_media" in tools_to_use:
                result = await self._execute_media_command(intent, room)
                tool_results.append(result)

            elif intent_type == "climate" and "home_assistant" in tools_to_use:
                result = await self._execute_climate_command(intent, room)
                tool_results.append(result)

            elif intent_type == "information":
                result = await self._execute_information_command(intent, room)
                tool_results.append(result)

            else:
                # Fallback to legacy agent if no specific implementation
                legacy_result = await self.legacy_agent.execute_intent(
                    intent, state["context"]
                )
                tool_results.append(legacy_result)

        except Exception as e:
            self.logger.error(f"Tool execution failed: {e}")
            tool_results.append(
                ToolResult(success=False, message=f"Execution failed: {str(e)}")
            )

        state["tool_results"] = tool_results
        return state

    async def _response_node(self, state: SmartHomeState) -> SmartHomeState:
        """Node 5: Generate natural language response"""
        tool_results = state["tool_results"]

        if not tool_results:
            response = "I couldn't process that request."
        elif len(tool_results) == 1:
            response = tool_results[0].message
        else:
            # Multiple tool results - combine them intelligently
            successful_results = [r for r in tool_results if r.success]
            if successful_results:
                response = "; ".join([r.message for r in successful_results])
            else:
                response = "I encountered some issues with that request."

        state["response"] = response

        # Store in conversation memory for future context
        self.conversation_memory.append(
            {
                "timestamp": datetime.now(),
                "intent": state["intent"],
                "intent_type": state["intent_type"],
                "room": state["room"],
                "response": response,
                "success": any(r.success for r in tool_results),
            }
        )

        # Keep memory manageable
        if len(self.conversation_memory) > 50:
            self.conversation_memory = self.conversation_memory[-30:]

        self.logger.debug(f"Generated response for {state['intent_type']}: {response}")

        return state

    # ================================
    # TOOL EXECUTION METHODS
    # ================================

    async def _execute_lighting_command(self, intent: str, room: str) -> ToolResult:
        """Execute lighting commands using dynamic Home Assistant discovery"""
        try:
            # Create HA tool (loads configuration from environment automatically)
            try:
                ha_tool = HomeAssistantTool()
            except ValueError as e:
                return ToolResult(
                    success=False, message=f"Home Assistant not configured: {e}"
                )

            # Step 1: Dynamic light discovery based on room
            target_lights = []
            discovery_method = "unknown"
            
            self.logger.info(
                f"Dynamic light discovery for command: '{intent}' in room: '{room}'"
            )

            # Strategy 1: If room is specified, use area-based discovery
            if room:
                self.logger.info(f"Attempting area-based discovery for room: '{room}'")
                area_result = await ha_tool.execute("get_entities_by_area", area_name=room, domain="light")
                
                if area_result.success:
                    target_lights = area_result.data.get("entities", [])
                    discovery_method = f"area_based_for_{room}"
                    self.logger.info(f"Area-based discovery found {len(target_lights)} lights in '{room}'")
                else:
                    self.logger.warning(f"Area-based discovery failed for '{room}': {area_result.message}")
                    
            # Strategy 2: If area-based failed or no room specified, use semantic search
            if not target_lights:
                search_query = room if room else "light"
                # If we have specific room mentions in intent, use those
                if "living" in intent.lower():
                    search_query = "living"
                elif "kitchen" in intent.lower():
                    search_query = "kitchen"
                elif "bedroom" in intent.lower():
                    search_query = "bedroom"
                elif "stairs" in intent.lower():
                    search_query = "stairs"
                
                self.logger.info(f"Attempting semantic search with query: '{search_query}'")
                search_result = await ha_tool.execute("search_entities", query=search_query, domain="light", fuzzy_match=True)
                
                if search_result.success:
                    all_matches = search_result.data.get("entities", [])
                    # Filter to only include lights that are available and controllable
                    target_lights = [
                        light for light in all_matches 
                        if (light.get("state", "").lower() != "unavailable" and 
                            self._is_light_controllable(light))
                    ]
                    discovery_method = f"semantic_search_{search_query}"
                    self.logger.info(f"Semantic search found {len(target_lights)} controllable lights")
                else:
                    self.logger.warning(f"Semantic search failed: {search_result.message}")

            # Strategy 3: If still no lights and this was a general "all lights" request
            if not target_lights and any(word in intent.lower() for word in ["all", "everything", "lights"]):
                self.logger.info("Attempting to find all available lights for 'all lights' command")
                lights_result = await ha_tool.execute("get_states", domain="light")
                if lights_result.success:
                    all_lights = lights_result.data.get("entities", [])
                    target_lights = [
                        light for light in all_lights 
                        if (light.get("state", "").lower() != "unavailable" and 
                            self._is_light_controllable(light))
                    ]
                    discovery_method = "all_lights_request"
                    self.logger.info(f"All lights discovery found {len(target_lights)} controllable lights")

            # Check if we found any lights
            if not target_lights:
                error_msg = f"No lights found using dynamic discovery"
                if room:
                    error_msg += f" for room '{room}'"
                error_msg += f". Command: '{intent}'"
                
                self.logger.error(error_msg)
                return ToolResult(
                    success=False,
                    message=error_msg,
                    data={
                        "attempted_room": room,
                        "discovery_method": discovery_method,
                        "intent": intent
                    }
                )

            # Step 3: Parse the lighting command to determine action
            intent_lower = intent.lower()
            service_data = {}

            self.logger.debug(f"Parsing lighting command: '{intent_lower}'")

            if "on" in intent_lower or "turn on" in intent_lower:
                service = "turn_on"
                self.logger.debug("Detected turn_on command")
            elif "off" in intent_lower or "turn off" in intent_lower:
                service = "turn_off"
                self.logger.debug("Detected turn_off command")
            elif "toggle" in intent_lower:
                service = "toggle"
                self.logger.debug("Detected toggle command")
            elif "dim" in intent_lower or "brightness" in intent_lower:
                service = "turn_on"
                # Extract brightness if specified
                brightness_match = re.search(r"(\d+)%?", intent_lower)
                if brightness_match:
                    brightness_percent = int(brightness_match.group(1))
                    # Convert percentage to 0-255 range
                    service_data["brightness"] = min(
                        255, max(0, int(brightness_percent * 2.55))
                    )
                    self.logger.debug(
                        f"Detected dim command with {brightness_percent}% brightness (HA value: {service_data['brightness']})"
                    )
                else:
                    service_data["brightness"] = 128  # Default dim level
                    self.logger.debug(
                        f"Detected dim command with default 50% brightness (HA value: {service_data['brightness']})"
                    )
            else:
                service = "toggle"  # Default action
                self.logger.debug("No specific action detected, defaulting to toggle")

            # Step 4: Execute service calls on discovered lights using enhanced /api/services endpoint
            entity_ids = [light["entity_id"] for light in target_lights]

            self.logger.info(
                f"Executing {service} on {len(entity_ids)} lights: {entity_ids}"
            )

            # Call service for all target lights at once with state verification
            result = await ha_tool.execute(
                "call_service",
                domain="light",
                service=service,
                entity_id=entity_ids,  # Can pass list of entity IDs
                service_data=service_data if service_data else None,
                verify_state_change=True,  # Enable state verification
            )

            # Step 5: Process enhanced results with detailed feedback
            if result.success:
                # Enhanced result provides detailed success/failure info
                data = result.data or {}
                successful_changes = data.get("successful_changes", [])
                failed_changes = data.get("failed_changes", [])
                verification_summary = data.get("verification_summary", {})

                self.logger.info(
                    f"Device control completed: {verification_summary.get('successful', 0)}/{verification_summary.get('total_entities', 0)} devices responded"
                )

                return ToolResult(
                    success=len(successful_changes) > 0,
                    message=result.message,  # Use the enhanced message from HA tool
                    data={
                        "action": service,
                        "room": room,
                        "service_data": service_data,
                        "discovery_method": discovery_method,
                        "total_lights_found": len(target_lights),
                        "successful_devices": [
                            {
                                "entity_id": change["entity_id"],
                                "friendly_name": change["friendly_name"],
                                "state_change": f"{change['old_state']} → {change['new_state']}",
                            }
                            for change in successful_changes
                        ],
                        "failed_devices": [
                            {
                                "entity_id": change["entity_id"],
                                "friendly_name": change["friendly_name"],
                                "error": change.get(
                                    "error", "No state change detected"
                                ),
                            }
                            for change in failed_changes
                        ],
                        "summary": verification_summary,
                    },
                )
            else:
                # Service call itself failed
                self.logger.error(f"HA service call failed: {result.message}")
                return ToolResult(
                    success=False,
                    message=f"Failed to communicate with Home Assistant: {result.message}",
                    data={
                        "action": service,
                        "attempted_entities": entity_ids,
                        "error": result.message,
                        "room": room,
                    },
                )

        except Exception as e:
            self.logger.error(f"Lighting command execution failed: {e}")
            return ToolResult(
                success=False,
                message=f"Lighting control error: {str(e)}",
                data={"error": str(e), "intent": intent, "room": room},
            )

    async def _execute_climate_command(self, intent: str, room: str) -> ToolResult:
        """Execute climate commands using Home Assistant tool"""
        try:
            try:
                ha_tool = HomeAssistantTool()
            except ValueError as e:
                return ToolResult(
                    success=False, message=f"Home Assistant not configured: {e}"
                )

            # Determine target thermostat
            if room == "living_room" or "living room" in intent.lower():
                entity_id = "climate.heater_living_room_thermostat"
            elif "kitchen" in intent.lower():
                entity_id = "climate.heater_kitchen_thermostat"
            else:
                entity_id = "climate.heater_living_room_thermostat"  # Default

            # Get current state
            result = await ha_tool.execute("get_states", entity_id=entity_id)
            if result.success:
                state_data = result.data
                current_temp = state_data.get("attributes", {}).get(
                    "current_temperature", "Unknown"
                )
                target_temp = state_data.get("attributes", {}).get(
                    "temperature", "Unknown"
                )

                return ToolResult(
                    success=True,
                    message=f"Living room temperature: {current_temp}°C (target: {target_temp}°C)",
                    data=state_data,
                )
            else:
                return ToolResult(
                    success=False, message="Failed to get thermostat status"
                )

        except Exception as e:
            return ToolResult(success=False, message=f"Climate control error: {str(e)}")

    async def _execute_media_command(self, intent: str, room: str) -> ToolResult:
        """Execute media commands using Plex tool"""
        # For now, return a placeholder - Plex integration can be enhanced later
        return ToolResult(
            success=False,
            message="Media control via Plex not yet implemented in LangGraph workflow",
        )

    async def _execute_information_command(self, intent: str, room: str) -> ToolResult:
        """Execute information queries"""
        try:
            try:
                ha_tool = HomeAssistantTool()
            except ValueError as e:
                return ToolResult(
                    success=False, message=f"Home Assistant not configured: {e}"
                )

            # Get states based on query type
            if "light" in intent.lower():
                result = await ha_tool.execute("get_states", domain="light")
                if result.success:
                    lights = result.data
                    on_lights = [l for l in lights if l.get("state") == "on"]
                    return ToolResult(
                        success=True,
                        message=f"Found {len(on_lights)} lights on out of {len(lights)} total lights",
                    )

            elif "temperature" in intent.lower():
                result = await ha_tool.execute(
                    "get_states", entity_id="climate.heater_living_room_thermostat"
                )
                if result.success:
                    attrs = result.data.get("attributes", {})
                    temp = attrs.get("current_temperature", "Unknown")
                    return ToolResult(
                        success=True, message=f"Living room temperature is {temp}°C"
                    )

            return ToolResult(
                success=False, message="Could not understand information request"
            )

        except Exception as e:
            return ToolResult(
                success=False, message=f"Information query error: {str(e)}"
            )

    # ================================
    # UTILITY METHODS
    # ================================

    def _extract_room_from_intent(self, intent: str) -> Optional[str]:
        """Extract room name from intent (reuse legacy logic)"""
        return self.legacy_agent._extract_room_from_intent(intent)

# Removed _filter_lights_by_context method - replaced with dynamic discovery

    def _is_light_controllable(self, light: Dict) -> bool:
        """Check if a light entity is controllable (not just available)"""
        state = light.get("state", "").lower()
        attributes = light.get("attributes", {})

        # Must have a valid state (on/off)
        if state not in ["on", "off"]:
            return False

        # Check for common light attributes that indicate controllability
        # Most lights have at least supported_features or brightness
        has_features = "supported_features" in attributes
        has_brightness = "brightness" in attributes
        has_color = any(
            attr in attributes for attr in ["rgb_color", "hs_color", "color_temp"]
        )

        # If it has any standard light features, it's controllable
        if has_features or has_brightness or has_color:
            return True

        # If it's a simple on/off light with no special attributes, still controllable
        # Check entity_id starts with "light." to be sure it's actually a light entity
        entity_id = light.get("entity_id", "")
        if entity_id.startswith("light.") and state in ["on", "off"]:
            return True

        return False

# Removed _get_fallback_lights method - replaced with dynamic discovery

    async def run(self, query: str, context: Optional[Dict[str, Any]] = None) -> str:
        """
        Main entry point for smart home agent - compatible with media agent interface

        Args:
            query: User's smart home request
            context: Optional context information

        Returns:
            str: Response to the user's request
        """
        try:
            # Use the execute_intent method which returns ToolResult
            result = await self.execute_intent(query, context)
            return result.message if result else "I couldn't process that request."
        except Exception as e:
            self.logger.error(f"Smart home agent run failed: {e}")
            return (
                f"I encountered an error processing your smart home request: {str(e)}"
            )

    async def health_check(self) -> bool:
        """Check if agent is healthy"""
        return await self.legacy_agent.health_check()

    @classmethod
    async def should_load(cls) -> bool:
        """Check if this agent should be loaded"""
        return await SmartHomeEntertainmentAgent.should_load()

    def get_configuration_help(self) -> str:
        """Return configuration help text"""
        return self.legacy_agent.get_configuration_help()


# Factory function for auto-loading
async def create_agent():
    """Create LangGraph SmartHome agent if services are available"""
    if await SmartHomeLangGraphAgent.should_load():
        return SmartHomeLangGraphAgent()
    else:
        return None
