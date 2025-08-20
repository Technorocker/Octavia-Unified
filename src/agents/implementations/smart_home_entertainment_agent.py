"""
Smart Home Entertainment Agent for OCTAVIA
Comprehensive house coordinator handling all Home Assistant and Plex functionality
Designed to be the central brain for smart home automation and entertainment
"""

import asyncio
import time
import json
import os
import logging
from typing import Dict, List, Any, Optional, Union
from datetime import datetime, timedelta
from dataclasses import dataclass
import aiohttp
from difflib import SequenceMatcher

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv not available, use system environment variables

try:
    from plexapi.server import PlexServer
    from plexapi.exceptions import PlexApiException

    PLEXAPI_AVAILABLE = True
except ImportError:
    PLEXAPI_AVAILABLE = False

from ..base.base_agent import BaseAgent
from ...tools.base.base_tool import ToolResult
from ...tools.registry.tool_registry import ToolRegistry


@dataclass
class RoomConfig:
    """Configuration for a smart home room"""

    name: str
    aliases: List[str]
    plex_client: Optional[str] = None
    tv_entity: Optional[str] = None
    hdmi_input: Optional[str] = None
    lights: List[str] = None
    switches: List[str] = None
    sensors: List[str] = None
    presence_sensor: Optional[str] = None
    climate_entity: Optional[str] = None
    volume_entity: Optional[str] = None

    def __post_init__(self):
        if self.lights is None:
            self.lights = []
        if self.switches is None:
            self.switches = []
        if self.sensors is None:
            self.sensors = []


@dataclass
class MediaSession:
    """Track active media sessions across rooms"""

    room: str
    content_title: str
    content_type: str
    plex_id: str
    client_name: str
    state: str  # playing, paused, stopped
    position: int = 0
    duration: int = 0
    started_at: datetime = None

    def __post_init__(self):
        if self.started_at is None:
            self.started_at = datetime.now()


class SmartHomeEntertainmentAgent(BaseAgent):
    """
    Comprehensive smart home and entertainment coordinator
    Handles all Home Assistant entities and Plex media management
    Designed to be the central brain for house automation
    """

    def __init__(self):
        super().__init__(
            name="smart_home_entertainment",
            description="Central coordinator for smart home automation and entertainment systems",
            version="1.0.0",
        )

        # Configuration
        self.ha_url = os.environ.get("HOME_ASSISTANT_URL", "").rstrip("/")
        self.ha_token = os.environ.get("HOME_ASSISTANT_TOKEN", "")
        self.plex_url = os.environ.get("PLEX_SERVER_URL", "")
        self.plex_token = os.environ.get("PLEX_TOKEN", "")

        # Configuration file
        self.config_file = os.path.join(
            os.path.dirname(__file__), "smart_home_config.json"
        )
        self.config = self._load_configuration()

        # Room configurations

        self.rooms: Dict[str, RoomConfig] = self._parse_room_configs()

        # Active sessions tracking
        self.active_sessions: Dict[str, MediaSession] = {}

        # HA and Plex connections
        self.ha_tool = None
        self.ha_headers = (
            {
                "Authorization": f"Bearer {self.ha_token}",
                "Content-Type": "application/json",
            }
            if self.ha_token
            else {}
        )

        self.plex_server: Optional[PlexServer] = None
        self._initialize_plex()

        # State caching
        self._entity_cache = {}
        self._cache_timeout = 30  # seconds
        self._last_cache_update = 0

        self.logger = logging.getLogger(__name__)

        # Warn about missing configuration
        self._validate_configuration()

    async def initialize(self):
        """Initialize agent and get required tools"""
        self.ha_tool = await ToolRegistry.get_tool("home_assistant")
        if not self.ha_tool:
            self.logger.error("Home Assistant tool not available!")
            return False

        # Test connection
        test_result = await self.ha_tool.execute("get_states", entity_id="sun.sun")
        if not test_result.success:
            self.logger.error("Home Assistant connection test failed")
            return False

        return True

    def _load_configuration(self) -> Dict[str, Any]:
        """Load smart home configuration"""
        default_config = {
            "rooms": {
                "living_room": {
                    "name": "Living Room",
                    "aliases": [
                        "living room",
                        "main room",
                        "downstairs",
                        "family room",
                    ],
                    "plex_client": "Living Room Shield",
                    "tv_entity": "media_player.living_room_tv",
                    "hdmi_input": "HDMI 1",
                    "lights": ["light.living_room_main", "light.living_room_accent"],
                    "switches": ["switch.living_room_fan"],
                    "volume_entity": "media_player.living_room_soundbar",
                },
                "bedroom": {
                    "name": "Bedroom",
                    "aliases": ["bedroom", "master bedroom", "upstairs"],
                    "plex_client": "Bedroom Roku",
                    "tv_entity": "media_player.bedroom_tv",
                    "hdmi_input": "HDMI 2",
                    "lights": ["light.bedroom_main", "light.bedroom_bedside"],
                    "climate_entity": "climate.bedroom_ac",
                },
                "office": {
                    "name": "Office",
                    "aliases": ["office", "study", "work room", "computer room"],
                    "plex_client": "Office PC",
                    "tv_entity": "media_player.office_monitor",
                    "lights": ["light.office_desk", "light.office_overhead"],
                },
                "kitchen": {
                    "name": "Kitchen",
                    "aliases": ["kitchen", "cooking area"],
                    "lights": ["light.kitchen_main", "light.kitchen_under_cabinet"],
                    "switches": ["switch.kitchen_fan", "switch.coffee_maker"],
                },
            },
            "global_settings": {
                "default_room": "living_room",
                "auto_tv_control": True,
                "presence_detection": True,
                "power_monitoring": True,
                "security_integration": True,
                "frigate_enabled": False,  # For future camera integration
            },
            "entertainment": {
                "auto_pause_on_room_switch": True,
                "resume_threshold_minutes": 5,
                "default_volume": 50,
                "night_mode_volume": 30,
                "max_concurrent_streams": 3,
            },
            "automation": {
                "movie_mode": {
                    "dim_lights": True,
                    "dim_level": 20,
                    "turn_off_other_tvs": True,
                },
                "bedtime_routine": {
                    "pause_all_media": True,
                    "turn_off_lights": ["living_room", "kitchen"],
                    "set_bedroom_temp": 68,
                },
            },
        }

        try:
            if os.path.exists(self.config_file):
                with open(self.config_file, "r") as f:
                    loaded_config = json.load(f)
                # Merge with defaults to ensure all keys exist
                self._deep_merge(default_config, loaded_config)
                return default_config
            else:
                # Create default config file
                with open(self.config_file, "w") as f:
                    json.dump(default_config, f, indent=2)
                self.logger.info(
                    f"Created default smart home config: {self.config_file}"
                )
                return default_config
        except Exception as e:
            self.logger.warning(f"Could not load smart home config: {e}")
            return default_config

    def _deep_merge(self, base_dict: Dict, update_dict: Dict) -> None:
        """Deep merge update_dict into base_dict"""
        for key, value in update_dict.items():
            if (
                key in base_dict
                and isinstance(base_dict[key], dict)
                and isinstance(value, dict)
            ):
                self._deep_merge(base_dict[key], value)
            else:
                base_dict[key] = value

    def _parse_room_configs(self) -> Dict[str, RoomConfig]:
        """Parse room configurations into RoomConfig objects"""
        rooms = {}
        for room_id, room_data in self.config.get("rooms", {}).items():
            rooms[room_id] = RoomConfig(
                name=room_data.get("name", room_id.title()),
                aliases=room_data.get("aliases", [room_id]),
                plex_client=room_data.get("plex_client"),
                tv_entity=room_data.get("tv_entity"),
                hdmi_input=room_data.get("hdmi_input"),
                lights=room_data.get("lights", []),
                switches=room_data.get("switches", []),
                sensors=room_data.get("sensors", []),
                presence_sensor=room_data.get("presence_sensor"),
                climate_entity=room_data.get("climate_entity"),
                volume_entity=room_data.get("volume_entity"),
            )
        return rooms

    def _validate_configuration(self):
        """Validate configuration and warn about missing components"""
        if not self.ha_url or not self.ha_token:
            self.logger.warning(
                "Home Assistant not configured - HA features will be disabled"
            )

        if not PLEXAPI_AVAILABLE:
            self.logger.warning(
                "PlexAPI not available - install with: pip install plexapi"
            )

        if not self.plex_url or not self.plex_token:
            self.logger.warning(
                "Plex server not configured - media features will be disabled"
            )

    def _initialize_plex(self):
        """Initialize Plex server connection with quick timeout for remote work"""
        if not PLEXAPI_AVAILABLE or not self.plex_url or not self.plex_token:
            return

        # Quick connection test with very short timeout for remote work scenarios
        try:
            self.plex_server = PlexServer(self.plex_url, self.plex_token, timeout=3)
            self.logger.info(
                f"Connected to Plex server: {self.plex_server.friendlyName}"
            )
        except Exception as e:
            # Don't log as warning if it's expected (like when working remotely)
            if "10.10.10" in self.plex_url or "192.168." in self.plex_url:
                self.logger.debug(
                    f"Plex server not accessible (expected when remote): {e}"
                )
            else:
                self.logger.warning(f"Could not connect to Plex server: {e}")
            self.plex_server = None

    # ================================
    # CORE AGENT METHODS
    # ================================

    async def can_handle(self, intent: str, context: Dict[str, Any] = None) -> float:
        """Determine if this agent can handle the given intent"""
        intent_lower = intent.lower()

        # CRITICAL: Reject general information/location questions immediately
        general_info_patterns = [
            r"where is \w+",
            r"what is \w+",
            r"who is \w+",
            r"when is \w+",
            r"how to \w+",
            r"define \w+",
            r"explain \w+",
            r"tell me about \w+",
        ]

        import re

        for pattern in general_info_patterns:
            if re.search(pattern, intent_lower):
                self.logger.debug(f"Rejecting general info query: {intent}")
                return 0.0  # Absolutely cannot handle general information

        # Entertainment keywords (highest priority)
        entertainment_keywords = [
            "play",
            "watch",
            "pause",
            "stop",
            "resume",
            "movie",
            "show",
            "music",
            "plex",
            "tv",
            "television",
            "volume",
            "mute",
            "next",
            "previous",
        ]

        # Smart home keywords (high priority)
        smart_home_keywords = [
            "light",
            "lights",
            "turn on",
            "turn off",
            "dim",
            "bright",
            "switch",
            "temperature",
            "thermostat",
            "ac",
            "heat",
            "fan",
            "climate",
        ]

        # Room keywords (medium priority boost)
        room_keywords = []
        for room_config in self.rooms.values():
            room_keywords.extend([alias.lower() for alias in room_config.aliases])

        # House coordination keywords (high priority)
        coordination_keywords = [
            "house",
            "home",
            "all lights",
            "everything",
            "bedtime",
            "movie mode",
            "security",
            "cameras",
            "power",
            "energy",
        ]

        # Calculate confidence
        confidence = 0.0

        # Check for entertainment keywords
        for keyword in entertainment_keywords:
            if keyword in intent_lower:
                confidence = max(confidence, 0.95)
                break

        # Check for smart home keywords
        for keyword in smart_home_keywords:
            if keyword in intent_lower:
                confidence = max(confidence, 0.90)
                break

        # Check for coordination keywords
        for keyword in coordination_keywords:
            if keyword in intent_lower:
                confidence = max(confidence, 0.85)
                break

        # Boost confidence if room mentioned AND we already have some base confidence
        if confidence > 0:
            for keyword in room_keywords:
                if keyword in intent_lower:
                    confidence = min(1.0, confidence + 0.1)
                    break

        # Pattern matching for complex intents (only if no base confidence yet)
        if confidence == 0:
            patterns = [
                r"(play|watch|put on).*(in|on).*(room|tv)",
                r"turn (on|off).*(light|switch)",
                r"set.*temperature.*to",
                r"dim.*light",
                r"pause.*everywhere",
                r"movie mode",
                r"bedtime",
            ]

            for pattern in patterns:
                if re.search(pattern, intent_lower):
                    confidence = max(confidence, 0.85)
                    break

        self.logger.debug(f"Smart home agent confidence for '{intent}': {confidence}")
        return confidence

    async def execute_intent(
        self, intent: str, context: Dict[str, Any] = None
    ) -> ToolResult:
        """Execute the given intent"""
        start_time = time.time()
        context = context or {}

        try:
            # Parse intent and determine action
            action_result = await self._parse_and_route_intent(intent, context)

            execution_time = time.time() - start_time
            action_result.execution_time = execution_time

            # Log the action
            if action_result.success:
                self.logger.info(f"Successfully executed: {intent}")
            else:
                self.logger.warning(
                    f"Failed to execute: {intent} - {action_result.message}"
                )

            return action_result

        except Exception as e:
            execution_time = time.time() - start_time
            self.logger.error(f"Intent execution failed: {e}")

            return ToolResult(
                success=False,
                message=f"Smart home operation failed: {str(e)}",
                execution_time=execution_time,
            )

    async def _parse_and_route_intent(
        self, intent: str, context: Dict[str, Any]
    ) -> ToolResult:
        """Parse intent and route to appropriate handler"""
        intent_lower = intent.lower()

        # Entertainment intents
        if any(
            word in intent_lower
            for word in ["play", "watch", "pause", "stop", "resume", "volume", "mute"]
        ):
            return await self._handle_entertainment_intent(intent, context)

        # Lighting intents
        elif any(word in intent_lower for word in ["light", "lights", "dim", "bright"]):
            return await self._handle_lighting_intent(intent, context)

        # Climate intents
        elif any(
            word in intent_lower
            for word in ["temperature", "thermostat", "ac", "heat", "climate"]
        ):
            return await self._handle_climate_intent(intent, context)

        # Switch/device intents
        elif any(
            word in intent_lower for word in ["turn on", "turn off", "switch", "fan"]
        ):
            return await self._handle_device_intent(intent, context)

        # Scene/automation intents
        elif any(word in intent_lower for word in ["movie mode", "bedtime", "scene"]):
            return await self._handle_scene_intent(intent, context)

        # Information intents
        elif any(
            word in intent_lower for word in ["status", "what's", "show me", "list"]
        ):
            return await self._handle_info_intent(intent, context)

        # Fallback to general handling
        else:
            return await self._handle_general_intent(intent, context)

    # ================================
    # ENTERTAINMENT METHODS
    # ================================

    async def _handle_entertainment_intent(
        self, intent: str, context: Dict[str, Any]
    ) -> ToolResult:
        """Handle entertainment-related intents"""
        intent_lower = intent.lower()

        # Determine room
        room = self._extract_room_from_intent(intent) or context.get(
            "current_room", "living_room"
        )

        try:
            # Play media
            if any(word in intent_lower for word in ["play", "watch", "put on"]):
                return await self._play_media(intent, room, context)

            # Pause media
            elif "pause" in intent_lower:
                return await self._pause_media(room, intent_lower)

            # Resume media
            elif "resume" in intent_lower or "continue" in intent_lower:
                return await self._resume_media(room)

            # Stop media
            elif "stop" in intent_lower:
                return await self._stop_media(room)

            # Volume control
            elif any(
                word in intent_lower for word in ["volume", "louder", "quieter", "mute"]
            ):
                return await self._control_volume(intent, room)

            # Skip/seek controls
            elif any(
                word in intent_lower
                for word in ["skip", "next", "previous", "rewind", "fast forward"]
            ):
                return await self._control_playback(intent, room)

            else:
                return ToolResult(
                    success=False,
                    message=f"Could not understand entertainment command: {intent}",
                )

        except Exception as e:
            return ToolResult(
                success=False, message=f"Entertainment operation failed: {str(e)}"
            )

    async def _play_media(
        self, intent: str, room: str, context: Dict[str, Any]
    ) -> ToolResult:
        """Play media content"""
        if not self.plex_server:
            return ToolResult(success=False, message="Plex server not available")

        # Extract what to play from intent
        media_query = self._extract_media_query(intent)
        if not media_query:
            return ToolResult(
                success=False, message="Could not determine what media to play"
            )

        # Search for media
        search_results = await self._search_plex_media(media_query)
        if not search_results:
            return ToolResult(
                success=False, message=f"Could not find media matching: {media_query}"
            )

        # Get best match
        best_match = search_results[0]

        # Prepare room for playback
        room_ready = await self._prepare_room_for_playback(room)
        if not room_ready.success:
            self.logger.warning(
                f"Could not fully prepare room {room}: {room_ready.message}"
            )

        # Start playback on Plex client
        playback_result = await self._start_plex_playback(best_match, room)

        if playback_result.success:
            # Track active session
            session = MediaSession(
                room=room,
                content_title=best_match.get("title", "Unknown"),
                content_type=best_match.get("type", "unknown"),
                plex_id=str(best_match.get("plex_id", "")),
                client_name=self.rooms[room].plex_client or "",
                state="playing",
            )
            self.active_sessions[room] = session

        return playback_result

    async def _search_plex_media(self, query: str) -> List[Dict[str, Any]]:
        """Search Plex for media content"""
        if not self.plex_server:
            return []

        try:
            results = []

            # Search movies
            try:
                movies = self.plex_server.library.section("Movies").search(query)[:5]
                for movie in movies:
                    results.append(
                        {
                            "type": "movie",
                            "title": movie.title,
                            "year": getattr(movie, "year", None),
                            "plex_id": movie.ratingKey,
                            "duration": getattr(movie, "duration", None),
                            "summary": getattr(movie, "summary", "")[:200],
                            "relevance": self._calculate_relevance(query, movie.title),
                        }
                    )
            except:
                pass

            # Search TV shows
            try:
                shows = self.plex_server.library.section("TV Shows").search(query)[:3]
                for show in shows:
                    results.append(
                        {
                            "type": "show",
                            "title": show.title,
                            "year": getattr(show, "year", None),
                            "plex_id": show.ratingKey,
                            "episode_count": (
                                len(show.episodes()) if hasattr(show, "episodes") else 0
                            ),
                            "summary": getattr(show, "summary", "")[:200],
                            "relevance": self._calculate_relevance(query, show.title),
                        }
                    )
            except:
                pass

            # Search music
            try:
                music = self.plex_server.library.section("Music").search(query)[:3]
                for item in music:
                    results.append(
                        {
                            "type": "music",
                            "title": item.title,
                            "artist": getattr(item, "grandparentTitle", ""),
                            "plex_id": item.ratingKey,
                            "duration": getattr(item, "duration", None),
                            "relevance": self._calculate_relevance(query, item.title),
                        }
                    )
            except:
                pass

            # Sort by relevance
            results.sort(key=lambda x: x.get("relevance", 0), reverse=True)
            return results

        except Exception as e:
            self.logger.error(f"Plex search failed: {e}")
            return []

    def _calculate_relevance(self, query: str, title: str) -> float:
        """Calculate relevance score between query and title"""
        query_lower = query.lower()
        title_lower = title.lower()

        # Exact match
        if query_lower == title_lower:
            return 1.0

        # Query contains title or title contains query
        if query_lower in title_lower or title_lower in query_lower:
            return 0.9

        # Use sequence matcher for similarity
        return SequenceMatcher(None, query_lower, title_lower).ratio()

    async def _prepare_room_for_playback(self, room: str) -> ToolResult:
        """Prepare room for media playback (turn on TV, switch input, etc.)"""
        room_config = self.rooms.get(room)
        if not room_config:
            return ToolResult(success=False, message=f"Unknown room: {room}")

        tasks = []

        # Turn on TV if configured
        if room_config.tv_entity and self.config["global_settings"]["auto_tv_control"]:
            tasks.append(
                self._ha_call_service("media_player", "turn_on", room_config.tv_entity)
            )

        # Switch HDMI input if configured
        if room_config.tv_entity and room_config.hdmi_input:
            await asyncio.sleep(2)  # Wait for TV to turn on
            tasks.append(
                self._ha_call_service(
                    "media_player",
                    "select_source",
                    room_config.tv_entity,
                    {"source": room_config.hdmi_input},
                )
            )

        # Apply movie mode lighting if configured
        if self.config["automation"]["movie_mode"]["dim_lights"]:
            dim_level = self.config["automation"]["movie_mode"]["dim_level"]
            for light in room_config.lights:
                tasks.append(
                    self._ha_call_service(
                        "light", "turn_on", light, {"brightness_pct": dim_level}
                    )
                )

        # Execute all preparation tasks
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            failed_tasks = [
                r
                for r in results
                if isinstance(r, Exception) or (hasattr(r, "success") and not r.success)
            ]

            if failed_tasks:
                return ToolResult(
                    success=False,
                    message=f"Some room preparation tasks failed: {len(failed_tasks)}/{len(tasks)}",
                )

        return ToolResult(success=True, message=f"Room {room} prepared for playback")

    async def _start_plex_playback(
        self, media_item: Dict[str, Any], room: str
    ) -> ToolResult:
        """Start playback on Plex client"""
        room_config = self.rooms.get(room)
        if not room_config or not room_config.plex_client:
            return ToolResult(
                success=False, message=f"No Plex client configured for room: {room}"
            )

        try:
            # Get Plex client
            client = None
            for c in self.plex_server.clients():
                if c.title == room_config.plex_client:
                    client = c
                    break

            if not client:
                return ToolResult(
                    success=False,
                    message=f"Plex client '{room_config.plex_client}' not found or not active",
                )

            # Get media object
            media_obj = self.plex_server.fetchItem(int(media_item["plex_id"]))

            # Start playback
            client.playMedia(media_obj)

            return ToolResult(
                success=True,
                message=f"Started playing '{media_item['title']}' in {room}",
                data={
                    "media_title": media_item["title"],
                    "media_type": media_item["type"],
                    "room": room,
                    "client": room_config.plex_client,
                },
            )

        except Exception as e:
            return ToolResult(
                success=False, message=f"Failed to start playback: {str(e)}"
            )

    # ================================
    # HOME ASSISTANT METHODS
    # ================================

    async def _handle_lighting_intent(
        self, intent: str, context: Dict[str, Any]
    ) -> ToolResult:
        """Handle lighting control intents"""
        intent_lower = intent.lower()
        room = self._extract_room_from_intent(intent) or context.get("current_room")

        try:
            # Turn on lights
            if "turn on" in intent_lower or "lights on" in intent_lower:
                return await self._control_lights(room, "turn_on")

            # Turn off lights
            elif "turn off" in intent_lower or "lights off" in intent_lower:
                return await self._control_lights(room, "turn_off")

            # Dim lights
            elif "dim" in intent_lower:
                brightness = self._extract_brightness_from_intent(intent) or 30
                return await self._control_lights(
                    room, "turn_on", {"brightness_pct": brightness}
                )

            # Brighten lights
            elif any(word in intent_lower for word in ["bright", "brighten", "full"]):
                return await self._control_lights(
                    room, "turn_on", {"brightness_pct": 100}
                )

            else:
                return ToolResult(
                    success=False,
                    message=f"Could not understand lighting command: {intent}",
                )

        except Exception as e:
            return ToolResult(
                success=False, message=f"Lighting operation failed: {str(e)}"
            )

    async def _control_lights(
        self, room: str, action: str, data: Dict[str, Any] = None
    ) -> ToolResult:
        """Control lights in specified room or all rooms"""
        if room == "all" or not room:
            # Control all lights
            tasks = []
            for room_id, room_config in self.rooms.items():
                for light in room_config.lights:
                    tasks.append(self._ha_call_service("light", action, light, data))

            if tasks:
                results = await asyncio.gather(*tasks, return_exceptions=True)
                successful = sum(
                    1 for r in results if hasattr(r, "success") and r.success
                )
                return ToolResult(
                    success=successful > 0,
                    message=f"Controlled {successful}/{len(tasks)} lights",
                )
            else:
                return ToolResult(success=False, message="No lights configured")

        else:
            # Control lights in specific room
            room_config = self.rooms.get(room)
            if not room_config:
                return ToolResult(success=False, message=f"Unknown room: {room}")

            if not room_config.lights:
                return ToolResult(
                    success=False, message=f"No lights configured for {room}"
                )

            tasks = []
            for light in room_config.lights:
                tasks.append(self._ha_call_service("light", action, light, data))

            results = await asyncio.gather(*tasks, return_exceptions=True)
            successful = sum(1 for r in results if hasattr(r, "success") and r.success)

            return ToolResult(
                success=successful > 0,
                message=f"Controlled {successful}/{len(room_config.lights)} lights in {room}",
                data={"room": room, "action": action, "affected_lights": successful},
            )

    async def _handle_climate_intent(
        self, intent: str, context: Dict[str, Any]
    ) -> ToolResult:
        """Handle climate control intents"""
        intent_lower = intent.lower()
        room = self._extract_room_from_intent(intent) or context.get("current_room")

        # Extract temperature if specified
        temperature = self._extract_temperature_from_intent(intent)

        try:
            if "temperature" in intent_lower or "thermostat" in intent_lower:
                if temperature:
                    return await self._set_temperature(room, temperature)
                else:
                    return await self._get_temperature(room)

            elif "ac" in intent_lower or "air conditioning" in intent_lower:
                if "turn on" in intent_lower:
                    return await self._control_climate(room, "cool")
                elif "turn off" in intent_lower:
                    return await self._control_climate(room, "off")

            elif "heat" in intent_lower:
                if "turn on" in intent_lower:
                    return await self._control_climate(room, "heat")
                elif "turn off" in intent_lower:
                    return await self._control_climate(room, "off")

            else:
                return ToolResult(
                    success=False,
                    message=f"Could not understand climate command: {intent}",
                )

        except Exception as e:
            return ToolResult(
                success=False, message=f"Climate operation failed: {str(e)}"
            )

    # ================================
    # UTILITY METHODS
    # ================================

    def _extract_room_from_intent(self, intent: str) -> Optional[str]:
        """Extract room name from intent"""
        intent_lower = intent.lower()

        for room_id, room_config in self.rooms.items():
            for alias in room_config.aliases:
                if alias.lower() in intent_lower:
                    return room_id

        return None

    def _extract_media_query(self, intent: str) -> Optional[str]:
        """Extract media search query from play intent"""
        intent_lower = intent.lower()

        # Remove action words
        for word in ["play", "watch", "put on", "start", "begin"]:
            intent_lower = intent_lower.replace(word, "").strip()

        # Remove room references
        for room_config in self.rooms.values():
            for alias in room_config.aliases:
                intent_lower = intent_lower.replace(alias.lower(), "").strip()

        # Remove location words
        for word in ["in", "on", "the", "tv", "television"]:
            intent_lower = intent_lower.replace(word, "").strip()

        return intent_lower.strip() if intent_lower else None

    def _extract_brightness_from_intent(self, intent: str) -> Optional[int]:
        """Extract brightness percentage from intent"""
        import re

        # Look for percentage
        percent_match = re.search(r"(\d+)\s*%", intent)
        if percent_match:
            return int(percent_match.group(1))

        # Look for brightness keywords
        if "dim" in intent.lower():
            return 30
        elif any(word in intent.lower() for word in ["bright", "full"]):
            return 100

        return None

    def _extract_temperature_from_intent(self, intent: str) -> Optional[int]:
        """Extract temperature from intent"""
        import re

        # Look for temperature numbers
        temp_match = re.search(r"(\d+)\s*(?:degrees?|°)", intent)
        if temp_match:
            return int(temp_match.group(1))

        # Look for "to X" pattern
        to_match = re.search(r"to\s+(\d+)", intent)
        if to_match:
            return int(to_match.group(1))

        return None

    async def _ha_call_service(
        self,
        domain: str,
        service: str,
        entity_id: str = None,
        service_data: Dict[str, Any] = None,
    ) -> ToolResult:
        """Call Home Assistant service"""
        if not self.ha_url or not self.ha_token:
            return ToolResult(success=False, message="Home Assistant not configured")

        url = f"{self.ha_url}/api/services/{domain}/{service}"
        payload = {}

        if entity_id:
            payload["entity_id"] = entity_id
        if service_data:
            payload.update(service_data)

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    url, headers=self.ha_headers, json=payload
                ) as response:
                    if response.status == 200:
                        return ToolResult(
                            success=True,
                            message=f"Successfully called {domain}.{service}",
                            data=await response.json(),
                        )
                    else:
                        return ToolResult(
                            success=False,
                            message=f"HA service call failed: {response.status}",
                        )
        except Exception as e:
            return ToolResult(success=False, message=f"HA service call error: {str(e)}")

    async def _ha_get_states(self, entity_id: str = None) -> ToolResult:
        """Get entity states from Home Assistant"""
        if not self.ha_url or not self.ha_token:
            return ToolResult(success=False, message="Home Assistant not configured")

        url = f"{self.ha_url}/api/states"
        if entity_id:
            url += f"/{entity_id}"

        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=self.ha_headers) as response:
                    if response.status == 200:
                        data = await response.json()
                        return ToolResult(
                            success=True,
                            data=data,
                            message=f"Retrieved states for {entity_id or 'all entities'}",
                        )
                    else:
                        return ToolResult(
                            success=False,
                            message=f"HA state request failed: {response.status}",
                        )
        except Exception as e:
            return ToolResult(
                success=False, message=f"HA state request error: {str(e)}"
            )

    # Placeholder implementations for remaining handlers
    async def _handle_device_intent(
        self, intent: str, context: Dict[str, Any]
    ) -> ToolResult:
        """Handle device control intents"""
        # TODO: Implement switch/device control
        return ToolResult(success=False, message="Device control not yet implemented")

    async def _handle_scene_intent(
        self, intent: str, context: Dict[str, Any]
    ) -> ToolResult:
        """Handle scene/automation intents"""
        # TODO: Implement scenes like movie mode, bedtime routine
        return ToolResult(success=False, message="Scene control not yet implemented")

    async def _handle_info_intent(
        self, intent: str, context: Dict[str, Any]
    ) -> ToolResult:
        """Handle information request intents"""
        # TODO: Implement status queries, what's playing, etc.
        return ToolResult(
            success=False, message="Information requests not yet implemented"
        )

    async def _handle_general_intent(
        self, intent: str, context: Dict[str, Any]
    ) -> ToolResult:
        """Handle general/fallback intents"""
        return ToolResult(
            success=False, message=f"Could not understand command: {intent}"
        )

    # Placeholder media control methods
    async def _pause_media(self, room: str, intent: str) -> ToolResult:
        return ToolResult(success=False, message="Pause media not yet implemented")

    async def _resume_media(self, room: str) -> ToolResult:
        return ToolResult(success=False, message="Resume media not yet implemented")

    async def _stop_media(self, room: str) -> ToolResult:
        return ToolResult(success=False, message="Stop media not yet implemented")

    async def _control_volume(self, intent: str, room: str) -> ToolResult:
        return ToolResult(success=False, message="Volume control not yet implemented")

    async def _control_playback(self, intent: str, room: str) -> ToolResult:
        return ToolResult(success=False, message="Playback control not yet implemented")

    async def _set_temperature(self, room: str, temperature: int) -> ToolResult:
        return ToolResult(
            success=False, message="Temperature control not yet implemented"
        )

    async def _get_temperature(self, room: str) -> ToolResult:
        return ToolResult(
            success=False, message="Temperature query not yet implemented"
        )

    async def _control_climate(self, room: str, mode: str) -> ToolResult:
        return ToolResult(success=False, message="Climate control not yet implemented")

    # ================================
    # HEALTH CHECK
    # ================================

    @classmethod
    async def should_load(cls) -> bool:
        """
        Check if this agent should be loaded based on available services
        Returns False if no required services are accessible (prevents loading when remote)
        """
        import logging

        logger = logging.getLogger(__name__)

        # Check for work environment first
        is_work = os.environ.get("WORK_PC", "").lower() in ("true", "1", "yes")
        if is_work:
            logger.debug(
                "Work environment detected - skipping SmartHomeEntertainmentAgent"
            )
            return False

        # Check environment variables first
        ha_url = os.environ.get("HOME_ASSISTANT_URL", "").rstrip("/")
        ha_token = os.environ.get("HOME_ASSISTANT_TOKEN", "")
        plex_url = os.environ.get("PLEX_SERVER_URL", "")
        plex_token = os.environ.get("PLEX_TOKEN", "")

        logger.debug(
            f"Agent loading check - HA: {bool(ha_url)}, Plex: {bool(plex_url)}"
        )

        # If no configuration at all, don't load
        if not ha_url and not plex_url:
            logger.debug("No HA or Plex configuration found")
            return False

        # Quick connectivity test for HA
        ha_available = False
        if ha_url and ha_token:
            try:
                headers = {
                    "Authorization": f"Bearer {ha_token}",
                    "Content-Type": "application/json",
                }
                async with aiohttp.ClientSession() as session:
                    async with session.get(
                        f"{ha_url}/api/", headers=headers, timeout=3
                    ) as response:
                        ha_available = response.status == 200
            except:
                pass

        # Quick connectivity test for Plex with asyncio timeout
        plex_available = False
        if PLEXAPI_AVAILABLE and plex_url and plex_token:
            try:
                # Use asyncio timeout to enforce hard limit
                def test_plex():
                    test_server = PlexServer(plex_url, plex_token, timeout=2)
                    _ = test_server.library.sections()
                    return True

                plex_available = await asyncio.wait_for(
                    asyncio.to_thread(test_plex), timeout=3.0
                )
            except:
                pass

        # Load agent if at least one service is available
        return ha_available or plex_available

    async def health_check(self) -> bool:
        """Check if agent is healthy"""
        try:
            # Check HA connection
            ha_healthy = False
            if self.ha_url and self.ha_token:
                ha_result = await self._ha_get_states("sun.sun")  # Standard entity
                ha_healthy = ha_result.success

            # Check Plex connection
            plex_healthy = False
            if self.plex_server:
                try:
                    _ = self.plex_server.library.sections()
                    plex_healthy = True
                except:
                    pass

            # Agent is healthy if at least one system is working
            return ha_healthy or plex_healthy

        except Exception as e:
            self.logger.error(f"Health check failed: {e}")
            return False

    def get_configuration_help(self) -> str:
        """Return configuration help text"""
        return """
    SMART HOME ENTERTAINMENT AGENT CONFIGURATION

    1. Home Assistant Setup:
    HOME_ASSISTANT_URL=https://your-ha-server:8123
    HOME_ASSISTANT_TOKEN=your_long_lived_access_token

    2. Plex Setup:
    pip install plexapi
    PLEX_SERVER_URL=http://your-plex-server:32400
    PLEX_TOKEN=your_plex_token

    3. Configuration File:
    Edit smart_home_config.json to define:
    - Rooms and their devices
    - Plex clients for each room
    - Automation preferences
    - Scene configurations

    4. Capabilities:
    - Entertainment: Play/pause/stop media, volume control
    - Lighting: Turn on/off/dim lights by room or globally
    - Climate: Control temperature, AC, heating
    - Scenes: Movie mode, bedtime routine, etc.
    - Information: Status queries, what's playing

    Example Commands:
    - "Play Guardians of the Galaxy in living room"
    - "Turn on bedroom lights"
    - "Set temperature to 72 degrees"
    - "Pause everything"
    - "Dim living room lights to 30%"
    - "Movie mode"
    """


# Factory function for auto-loading
async def create_agent():
    """Create SmartHomeEntertainmentAgent instance if services are available"""
    if await SmartHomeEntertainmentAgent.should_load():
        return SmartHomeEntertainmentAgent()
    else:
        # Return None to indicate agent should not be loaded
        return None
