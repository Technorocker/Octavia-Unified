"""
Media LangGraph Agent for OCTAVIA
Handles all media-related requests through Plex integration with LangGraph workflow
"""

import asyncio
import logging
import time
from typing import Dict, Any, List, Optional
from datetime import datetime

from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage

from ..base.base_agent import BaseAgent, AgentCapability
from ...tools.implementations.media.plex_media import PlexMediaTool
from ...tools.base.base_tool import ToolResult


logger = logging.getLogger(__name__)


class MediaState(Dict[str, Any]):
    """State structure for Media LangGraph workflow"""
    pass


class MediaLangGraphAgent(BaseAgent):
    """
    LangGraph-based media agent for comprehensive media control
    Integrates with Plex server for content discovery and playback
    """
    
    def __init__(self):
        super().__init__(
            name="media_langgraph",
            description="Advanced media control using LangGraph workflow with Plex integration",
        )
        
        # Initialize the Plex tool
        self.plex_tool = PlexMediaTool()
        
        # Build the LangGraph workflow
        self.workflow = self._build_workflow()
        self.app = self.workflow.compile()
        
        self.logger = logging.getLogger(__name__)
        
        # Performance tracking
        self.request_count = 0
        self.total_processing_time = 0.0
    
    @property
    def capabilities(self) -> List[AgentCapability]:
        """Return media agent capabilities"""
        return [
            AgentCapability(
                name="media_search",
                description="Search for movies, shows, music in Plex library",
                examples=[
                    "Find movie called 330",
                    "Search for Breaking Bad episodes",
                    "What music do I have by The Beatles",
                ]
            ),
            AgentCapability(
                name="media_playback",
                description="Control media playback on Plex clients",
                examples=[
                    "Play The Matrix on living room TV",
                    "Pause current movie",
                    "Continue watching The Office",
                ]
            ),
            AgentCapability(
                name="library_browsing",
                description="Browse and explore media libraries",
                examples=[
                    "What movies do I have from 2023",
                    "Show recently added content",
                    "List unwatched episodes",
                ]
            ),
            AgentCapability(
                name="media_information",
                description="Get detailed information about media content",
                examples=[
                    "Tell me about the movie Inception",
                    "What episodes are in season 1 of Breaking Bad",
                    "Show me details about The Beatles albums",
                ]
            )
        ]
    
    def _build_workflow(self) -> StateGraph:
        """Build the LangGraph workflow for media processing"""
        workflow = StateGraph(MediaState)
        
        # Add workflow nodes
        workflow.add_node("classify_intent", self._classify_media_intent)
        workflow.add_node("search_content", self._search_media_content)
        workflow.add_node("control_playback", self._control_media_playback)  
        workflow.add_node("browse_library", self._browse_media_library)
        workflow.add_node("get_info", self._get_media_info)
        workflow.add_node("generate_response", self._generate_media_response)
        
        # Define workflow edges
        workflow.set_entry_point("classify_intent")
        
        # Intent-based routing
        def route_intent(state: MediaState) -> str:
            intent = state.get("intent", "unknown")
            self.logger.debug(f"Routing media intent: {intent}")
            
            if intent == "search":
                return "search_content"
            elif intent == "playback":
                return "control_playback" 
            elif intent == "browse":
                return "browse_library"
            elif intent == "info":
                return "get_info"
            else:
                # Default to search for ambiguous requests
                return "search_content"
        
        workflow.add_conditional_edges("classify_intent", route_intent)
        
        # All execution nodes lead to response generation
        for node in ["search_content", "control_playback", "browse_library", "get_info"]:
            workflow.add_edge(node, "generate_response")
        
        workflow.add_edge("generate_response", END)
        
        return workflow
    
    async def _classify_media_intent(self, state: MediaState) -> MediaState:
        """Classify the media intent from user query"""
        query = state.get("query", "").lower()
        
        # Playback control keywords
        playback_keywords = ["play", "pause", "stop", "resume", "skip", "rewind", "next", "previous", "volume"]
        if any(keyword in query for keyword in playback_keywords):
            state["intent"] = "playback"
            return state
        
        # Library browsing keywords  
        browse_keywords = ["browse", "list", "show me", "what do i have", "recently added", "new"]
        if any(keyword in query for keyword in browse_keywords):
            state["intent"] = "browse"
            return state
        
        # Information request keywords
        info_keywords = ["about", "tell me", "details", "information", "episodes", "seasons", "cast"]
        if any(keyword in query for keyword in info_keywords):
            state["intent"] = "info"
            return state
        
        # Default to search for most media requests
        state["intent"] = "search"
        return state
    
    async def _search_media_content(self, state: MediaState) -> MediaState:
        """Search for media content using Plex tool"""
        query = state.get("query", "")
        
        try:
            # Extract media type from query if specified
            media_type = ""
            if any(word in query.lower() for word in ["movie", "film"]):
                media_type = "movie"
            elif any(word in query.lower() for word in ["show", "series", "episode"]):
                media_type = "show"  
            elif any(word in query.lower() for word in ["music", "song", "album"]):
                media_type = "music"
            
            # Execute search
            result = await self.plex_tool.execute(
                "search_media",
                query=query,
                media_type=media_type,
                limit=5
            )
            
            state["tool_result"] = result
            state["action_taken"] = "searched_media"
            
        except Exception as e:
            self.logger.error(f"Media search failed: {e}")
            state["error"] = str(e)
            state["action_taken"] = "search_failed"
        
        return state
    
    async def _control_media_playback(self, state: MediaState) -> MediaState:
        """Control media playback"""
        query = state.get("query", "")
        
        try:
            # Extract playback action
            action = ""
            if "play" in query.lower():
                action = "play"
            elif "pause" in query.lower():
                action = "pause"
            elif "stop" in query.lower():
                action = "stop"
            elif "resume" in query.lower():
                action = "resume"
            
            # Execute playback control
            result = await self.plex_tool.execute(
                "control_playback",
                action=action,
                query=query
            )
            
            state["tool_result"] = result
            state["action_taken"] = "controlled_playback"
            
        except Exception as e:
            self.logger.error(f"Playback control failed: {e}")
            state["error"] = str(e)
            state["action_taken"] = "playback_failed"
        
        return state
    
    async def _browse_media_library(self, state: MediaState) -> MediaState:
        """Browse media library for content discovery"""
        try:
            result = await self.plex_tool.execute("get_library_info")
            
            state["tool_result"] = result
            state["action_taken"] = "browsed_library"
            
        except Exception as e:
            self.logger.error(f"Library browsing failed: {e}")
            state["error"] = str(e)
            state["action_taken"] = "browse_failed"
        
        return state
    
    async def _get_media_info(self, state: MediaState) -> MediaState:
        """Get detailed information about specific media content"""
        query = state.get("query", "")
        
        try:
            # First search for the content, then provide detailed info
            result = await self.plex_tool.execute(
                "search_media",
                query=query,
                limit=1
            )
            
            state["tool_result"] = result
            state["action_taken"] = "retrieved_info"
            
        except Exception as e:
            self.logger.error(f"Media info retrieval failed: {e}")
            state["error"] = str(e)
            state["action_taken"] = "info_failed"
        
        return state
    
    async def _generate_media_response(self, state: MediaState) -> MediaState:
        """Generate human-friendly response based on workflow results"""
        action_taken = state.get("action_taken", "unknown")
        tool_result = state.get("tool_result")
        error = state.get("error")
        query = state.get("query", "")
        
        if error:
            state["response"] = f"I encountered an issue with your media request: {error}"
            return state
        
        if not tool_result or not tool_result.success:
            error_msg = tool_result.message if tool_result else "Unknown error"
            state["response"] = f"I couldn't process your media request: {error_msg}"
            return state
        
        # Generate response based on action taken
        if action_taken == "searched_media":
            data = tool_result.data
            if not data or data.get("total_results", 0) == 0:
                state["response"] = f"I couldn't find any media matching '{query}' in your Plex library."
            else:
                results = data.get("results", [])
                if len(results) == 1:
                    item = results[0]
                    response = f"I found '{item['title']}'"
                    if item.get("year"):
                        response += f" ({item['year']})"
                    response += f" - a {item['type']}"
                    if item.get("summary"):
                        response += f". {item['summary'][:100]}..."
                    state["response"] = response
                else:
                    response = f"I found {len(results)} items matching '{query}':\n"
                    for i, item in enumerate(results[:3]):  # Show top 3
                        response += f"{i+1}. {item['title']}"
                        if item.get("year"):
                            response += f" ({item['year']})"
                        response += f" - {item['type']}\n"
                    if len(results) > 3:
                        response += f"...and {len(results) - 3} more results"
                    state["response"] = response
                    
        elif action_taken == "browsed_library":
            data = tool_result.data
            if data and data.get("libraries"):
                response = f"Your Plex server '{data['server_name']}' has:\n"
                for lib in data["libraries"]:
                    response += f"• {lib['name']}: {lib['content_count']} {lib['type']}s\n"
                    if lib.get("recently_added"):
                        response += f"  Recently added: {lib['recently_added'][0]['title']}\n"
                state["response"] = response
            else:
                state["response"] = "I couldn't retrieve your library information."
                
        elif action_taken == "controlled_playback":
            if tool_result.success:
                state["response"] = "Playback control executed successfully."
            else:
                state["response"] = f"Playback control failed: {tool_result.message}"
                
        elif action_taken == "retrieved_info":
            data = tool_result.data
            if data and data.get("results"):
                item = data["results"][0]
                response = f"Here's information about '{item['title']}':\n"
                if item.get("year"):
                    response += f"Year: {item['year']}\n"
                if item.get("rating"):
                    response += f"Rating: {item['rating']}/10\n"
                if item.get("duration"):
                    duration_min = item["duration"] // (1000 * 60)  # Convert from ms
                    response += f"Duration: {duration_min} minutes\n"
                if item.get("summary"):
                    response += f"Summary: {item['summary'][:200]}..."
                state["response"] = response
            else:
                state["response"] = f"I couldn't find detailed information about '{query}'"
                
        else:
            state["response"] = f"I processed your media request but encountered an unexpected result."
        
        return state
    
    async def run(self, query: str, context: Optional[Dict[str, Any]] = None) -> str:
        """
        Main entry point for media agent
        
        Args:
            query: User's media request
            context: Optional context information
            
        Returns:
            str: Response to the user's media request
        """
        start_time = time.time()
        self.request_count += 1
        
        try:
            # Initialize state
            initial_state = {
                "query": query,
                "timestamp": datetime.now().isoformat(),
                "context": context or {}
            }
            
            self.logger.info(f"Processing media request: {query}")
            
            # Run the workflow
            result = await self.app.ainvoke(initial_state)
            
            # Extract response with better error handling
            if result is None:
                response = "Media workflow returned no result."
            elif isinstance(result, dict):
                response = result.get("response", "I couldn't process your media request.")
            else:
                response = str(result)
            
            # Update performance metrics
            processing_time = time.time() - start_time
            self.total_processing_time += processing_time
            
            self.logger.info(f"Media request completed in {processing_time:.2f}s")
            return response
            
        except Exception as e:
            self.logger.error(f"Media agent failed: {e}")
            return f"I encountered an error processing your media request: {str(e)}"
    
    async def can_handle(self, intent: str, context: Dict[str, Any] = None) -> float:
        """
        Determine if this agent can handle the given intent
        
        Args:
            intent: The user's intent/request
            context: Additional context
            
        Returns:
            Confidence score 0.0-1.0
        """
        return self.plex_tool.can_handle(intent, context or {})
    
    async def execute_intent(self, intent: str, context: Dict[str, Any] = None) -> ToolResult:
        """
        Execute the given intent using media capabilities
        
        Args:
            intent: The user's intent/request
            context: Additional context
            
        Returns:
            ToolResult with success status, data, and message
        """
        try:
            # Use the run method to execute the intent
            response = await self.run(intent, context)
            
            # Convert string response to ToolResult
            return ToolResult(
                success=True,
                message=response,
                data={"agent": self.name, "intent": intent, "response": response},
                execution_time=0.0  # Time tracking handled in run()
            )
            
        except Exception as e:
            return ToolResult(
                success=False,
                message=f"Media agent execution failed: {str(e)}",
                data={"error": str(e), "agent": self.name, "intent": intent},
                execution_time=0.0
            )
    
    async def health_check(self) -> bool:
        """Check if the agent and its tools are healthy"""
        try:
            return await self.plex_tool.health_check()
        except Exception as e:
            self.logger.error(f"Media agent health check failed: {e}")
            return False
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get agent performance metrics"""
        avg_time = (
            self.total_processing_time / self.request_count
            if self.request_count > 0 
            else 0.0
        )
        
        return {
            "agent_name": self.name,
            "total_requests": self.request_count,
            "total_processing_time": self.total_processing_time,
            "average_processing_time": avg_time,
            "plex_tool_available": self.plex_tool is not None,
        }


# Factory function for agent registry auto-loading  
async def create_agent():
    """Create and return media agent instance for auto-loading"""
    try:
        agent = MediaLangGraphAgent()
        return agent
    except Exception as e:
        logger.error(f"Failed to create media agent: {e}")
        return None