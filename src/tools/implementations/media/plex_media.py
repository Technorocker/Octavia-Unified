"""
Plex Media Tool for OCTAVIA
Comprehensive media control using PlexAPI with Home Assistant integration
Supports voice commands like "play movie 330", "pause", "what movies do I have"
"""

import os
import time
from typing import Dict, List, Any
from datetime import datetime
import logging
import json
import re
from difflib import SequenceMatcher

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv not available, use system environment variables

try:
    from plexapi.server import PlexServer

    PLEXAPI_AVAILABLE = True
except ImportError:
    PLEXAPI_AVAILABLE = False

from ...base.base_tool import (
    BaseTool,
    ToolResult,
    ToolCategory,
    ToolPriority,
    ToolCapability,
)
from ...registry.intent_manager import ToolIntent


class PlexMediaTool(BaseTool):
    """
    Comprehensive Plex media control tool with Home Assistant integration
    Handles media search, playback control, library management, and room-aware playback
    """

    def __init__(self):
        super().__init__(
            name="plex_media",
            description="Complete Plex media server control with smart room detection and Home Assistant integration",
            category=ToolCategory.MEDIA,
            priority=ToolPriority.HIGH,
        )

        # Plex configuration
        self.plex_url = os.environ.get("PLEX_SERVER_URL", "")
        self.plex_token = os.environ.get("PLEX_TOKEN", "")

        # Home Assistant configuration
        self.ha_url = os.environ.get("HOME_ASSISTANT_URL", "")
        self.ha_token = os.environ.get("HOME_ASSISTANT_TOKEN", "")

        # Configuration
        self.config_file = os.path.join(os.path.dirname(__file__), "plex_config.json")
        self.device_mapping = self._load_device_mapping()

        # Plex server connection
        self.plex = None
        self._initialize_plex()

        self.logger = logging.getLogger(__name__)

        # Warn about missing configuration
        if not PLEXAPI_AVAILABLE:
            self.logger.warning(
                "PlexAPI not available - install with: pip install plexapi"
            )
        if not self.plex_url or not self.plex_token:
            self.logger.warning(
                "PLEX_SERVER_URL and PLEX_TOKEN not set - media control will be disabled"
            )
        if not self.ha_url or not self.ha_token:
            self.logger.warning(
                "Home Assistant integration not configured - using basic playback only"
            )

    @property
    def capabilities(self) -> List[ToolCapability]:
        """Return comprehensive media control capabilities"""
        return [
            ToolCapability(
                name="search_media",
                description="Search Plex library for movies, shows, music, or other content",
                required_params=["query"],
                optional_params=["media_type", "year", "actor", "genre", "limit"],
                examples=[
                    "Search for movie 330",
                    "Find movies with Tom Hanks",
                    "What movies do I have from 2023",
                    "Search for Breaking Bad episodes",
                ],
            ),
            ToolCapability(
                name="play_media",
                description="Play specific media content on designated device/room",
                required_params=["content_id"],
                optional_params=["room", "device", "resume", "shuffle"],
                examples=[
                    "Play The Matrix on living room TV",
                    "Continue watching Breaking Bad",
                    "Play jazz playlist in bedroom",
                    "Shuffle my rock music collection",
                ],
            ),
            ToolCapability(
                name="control_playback",
                description="Control current media playback (pause, resume, stop, seek)",
                required_params=["action"],
                optional_params=["room", "position", "volume"],
                examples=[
                    "Pause current movie",
                    "Resume playback",
                    "Skip forward 30 seconds",
                    "Set volume to 50%",
                ],
            ),
            ToolCapability(
                name="get_library_info",
                description="Browse and get information about Plex library content",
                required_params=[],
                optional_params=["library_type", "recent", "unwatched", "filter"],
                examples=[
                    "What movies do I have",
                    "Show recently added content",
                    "List unwatched episodes",
                    "Browse music library",
                ],
            ),
            ToolCapability(
                name="manage_watchlist",
                description="Manage Plex watchlist and continue watching",
                required_params=["action"],
                optional_params=["content_id", "list_name"],
                examples=[
                    "Add movie to watchlist",
                    "Show continue watching",
                    "Remove from watchlist",
                    "What's on my watchlist",
                ],
            ),
        ]

    def can_handle(self, intent: str, entities: Dict[str, Any]) -> float:
        """
        Determine if this tool can handle the given intent
        Returns confidence score 0.0-1.0
        """
        query_lower = intent.lower()

        # High confidence media control keywords
        media_control_keywords = [
            "play",
            "pause",
            "stop",
            "resume",
            "skip",
            "rewind",
            "next",
            "previous",
            "shuffle",
            "repeat",
            "volume",
        ]

        # Media content keywords
        media_content_keywords = [
            "movie",
            "film",
            "show",
            "series",
            "episode",
            "season",
            "music",
            "song",
            "album",
            "artist",
            "playlist",
            "video",
            "documentary",
            "anime",
        ]

        # Plex-specific keywords
        plex_keywords = [
            "plex",
            "media server",
            "library",
            "watchlist",
            "continue watching",
            "recently added",
            "unwatched",
        ]

        # Room/device keywords
        room_keywords = [
            "living room",
            "bedroom",
            "kitchen",
            "office",
            "tv",
            "television",
            "chromecast",
            "roku",
            "shield",
        ]

        # Very high confidence for direct media control
        for keyword in media_control_keywords:
            if keyword in query_lower:
                return 0.95

        # High confidence for media content requests
        for keyword in media_content_keywords:
            if keyword in query_lower:
                return 0.9

        # High confidence for Plex-specific terms
        for keyword in plex_keywords:
            if keyword in query_lower:
                return 0.85

        # Medium confidence for room-based requests
        for keyword in room_keywords:
            if keyword in query_lower:
                return 0.7

        # Patterns that suggest media requests
        media_patterns = [
            r"watch.*",
            r"put on.*",
            r"turn on.*",
            r"find.*movie",
            r"search.*for",
            r"what.*have.*",
            r"continue.*",
        ]

        for pattern in media_patterns:
            if re.search(pattern, query_lower):
                return 0.8

        return 0.2

    async def execute(self, capability: str, **kwargs) -> ToolResult:
        """Execute Plex media operations"""
        start_time = time.time()

        if not PLEXAPI_AVAILABLE:
            return ToolResult(
                success=False,
                message="PlexAPI library not available. Install with: pip install plexapi",
                execution_time=time.time() - start_time,
            )

        if not self.plex_url or not self.plex_token:
            return ToolResult(
                success=False,
                message="Plex server configuration missing (PLEX_SERVER_URL, PLEX_TOKEN)",
                execution_time=time.time() - start_time,
            )

        if capability not in [cap.name for cap in self.capabilities]:
            return ToolResult(
                success=False,
                message=f"Unknown capability: {capability}",
                execution_time=time.time() - start_time,
            )

        try:
            if capability == "search_media":
                return await self._search_media(kwargs, start_time)
            elif capability == "play_media":
                return await self._play_media(kwargs, start_time)
            elif capability == "control_playback":
                return await self._control_playback(kwargs, start_time)
            elif capability == "get_library_info":
                return await self._get_library_info(kwargs, start_time)
            elif capability == "manage_watchlist":
                return await self._manage_watchlist(kwargs, start_time)

        except Exception as e:
            self.logger.error(f"Plex operation failed: {e}")
            return ToolResult(
                success=False,
                message=f"Media operation failed: {str(e)}",
                execution_time=time.time() - start_time,
            )

    def _initialize_plex(self):
        """Initialize Plex server connection with quick failure for remote usage"""
        if not PLEXAPI_AVAILABLE or not self.plex_url or not self.plex_token:
            return

        # For home network, attempt connection
        if self.plex_url and "10.10.10.10" in self.plex_url:
            self.logger.info(
                "Plex server detected on home network - attempting connection"
            )

        try:
            self.plex = PlexServer(
                self.plex_url, self.plex_token, timeout=5
            )  # Quick timeout
            self.logger.info(f"Connected to Plex server: {self.plex.friendlyName}")
        except Exception as e:
            self.logger.warning(
                f"Plex server not available (expected when not home): {e}"
            )
            self.plex = None

    def _load_device_mapping(self) -> Dict[str, Any]:
        """Load device and room mapping configuration"""
        default_config = {
            "room_devices": {
                "living_room": {
                    "plex_client": "Living Room",
                    "tv_entity": "media_player.living_room_tv",
                    "hdmi_input": "HDMI 1",
                },
                "bedroom": {
                    "plex_client": "Bedroom",
                    "tv_entity": "media_player.bedroom_tv",
                    "hdmi_input": "HDMI 2",
                },
            },
            "default_room": "living_room",
            "media_types": {
                "movie": ["movie"],
                "show": ["show", "series", "tv"],
                "music": ["artist", "album", "track"],
            },
        }

        try:
            if os.path.exists(self.config_file):
                with open(self.config_file, "r") as f:
                    return json.load(f)
            else:
                # Create default config file
                with open(self.config_file, "w") as f:
                    json.dump(default_config, f, indent=2)
                self.logger.info(f"Created default Plex config: {self.config_file}")
        except Exception as e:
            self.logger.warning(f"Could not load Plex config: {e}")

        return default_config

    async def _search_media(
        self, kwargs: Dict[str, Any], start_time: float
    ) -> ToolResult:
        """Search Plex library for media content"""
        if not self.plex:
            return ToolResult(
                success=False,
                message="Plex server not connected",
                execution_time=time.time() - start_time,
            )

        query = kwargs.get("query", "").strip()
        media_type = kwargs.get("media_type", "").lower()
        limit = kwargs.get("limit", 10)

        if not query:
            return ToolResult(
                success=False,
                message="Search query is required",
                execution_time=time.time() - start_time,
            )

        self.logger.info(f"Searching Plex for: {query}")

        try:
            # Search across all libraries
            results = []

            # Search movies
            if not media_type or media_type in ["movie", "film"]:
                try:
                    movies = self.plex.library.section("Movies").search(query)
                    for movie in movies[:limit]:
                        results.append(
                            {
                                "type": "movie",
                                "title": movie.title,
                                "year": getattr(movie, "year", None),
                                "rating": getattr(movie, "rating", None),
                                "duration": getattr(movie, "duration", None),
                                "summary": getattr(movie, "summary", "")[:200],
                                "plex_id": movie.ratingKey,
                                "guid": getattr(movie, "guid", ""),
                                "watched": (
                                    movie.isWatched
                                    if hasattr(movie, "isWatched")
                                    else False
                                ),
                            }
                        )
                except:
                    pass  # Movies section might not exist

            # Search TV shows
            if not media_type or media_type in ["show", "series", "tv"]:
                try:
                    shows = self.plex.library.section("TV Shows").search(query)
                    for show in shows[:limit]:
                        results.append(
                            {
                                "type": "show",
                                "title": show.title,
                                "year": getattr(show, "year", None),
                                "rating": getattr(show, "rating", None),
                                "episode_count": (
                                    len(show.episodes())
                                    if hasattr(show, "episodes")
                                    else 0
                                ),
                                "summary": getattr(show, "summary", "")[:200],
                                "plex_id": show.ratingKey,
                                "guid": getattr(show, "guid", ""),
                                "seasons": (
                                    len(show.seasons())
                                    if hasattr(show, "seasons")
                                    else 0
                                ),
                            }
                        )
                except:
                    pass  # TV Shows section might not exist

            # Search music
            if not media_type or media_type in ["music", "song", "album"]:
                try:
                    music = self.plex.library.section("Music").search(query)
                    for item in music[:limit]:
                        results.append(
                            {
                                "type": "music",
                                "title": item.title,
                                "artist": (
                                    getattr(item, "artist", "")
                                    if hasattr(item, "artist")
                                    else getattr(item, "grandparentTitle", "")
                                ),
                                "album": (
                                    getattr(item, "album", "")
                                    if hasattr(item, "album")
                                    else getattr(item, "parentTitle", "")
                                ),
                                "year": getattr(item, "year", None),
                                "duration": getattr(item, "duration", None),
                                "plex_id": item.ratingKey,
                                "track_number": getattr(item, "index", None),
                            }
                        )
                except:
                    pass  # Music section might not exist

            # Process and rank results
            processed_results = self._process_search_results(results, query)

            return ToolResult(
                success=True,
                data=processed_results,
                message=f"Found {len(results)} media items matching '{query}'",
                execution_time=time.time() - start_time,
                metadata={
                    "query": query,
                    "media_type": media_type,
                    "source": "plex_search",
                    "timestamp": datetime.now().isoformat(),
                },
            )

        except Exception as e:
            self.logger.error(f"Plex search failed: {e}")
            return ToolResult(
                success=False,
                message=f"Media search failed: {str(e)}",
                execution_time=time.time() - start_time,
            )

    async def _play_media(
        self, kwargs: Dict[str, Any], start_time: float
    ) -> ToolResult:
        """Play media content on specified device/room"""
        # Placeholder for full implementation
        content_id = kwargs.get("content_id", "")
        room = kwargs.get(
            "room", self.device_mapping.get("default_room", "living_room")
        )

        return ToolResult(
            success=False,
            message="Play media functionality not yet implemented - requires Plex client integration",
            execution_time=time.time() - start_time,
        )

    async def _control_playback(
        self, kwargs: Dict[str, Any], start_time: float
    ) -> ToolResult:
        """Control current playback on Plex clients"""
        # Placeholder for full implementation
        action = kwargs.get("action", "").lower()

        return ToolResult(
            success=False,
            message="Playback control functionality not yet implemented - requires active client detection",
            execution_time=time.time() - start_time,
        )

    async def _get_library_info(
        self, kwargs: Dict[str, Any], start_time: float
    ) -> ToolResult:
        """Get Plex library information and statistics"""
        if not self.plex:
            return ToolResult(
                success=False,
                message="Plex server not connected",
                execution_time=time.time() - start_time,
            )

        try:
            library_info = {
                "server_name": self.plex.friendlyName,
                "server_version": self.plex.version,
                "libraries": [],
            }

            for section in self.plex.library.sections():
                section_info = {
                    "name": section.title,
                    "type": section.type,
                    "content_count": len(section.all()),
                    "recently_added": [],
                }

                # Get recently added items (last 5)
                try:
                    recent_items = section.recentlyAdded(maxresults=5)
                    for item in recent_items:
                        section_info["recently_added"].append(
                            {
                                "title": item.title,
                                "type": section.type,
                                "added_at": (
                                    getattr(item, "addedAt", "").strftime("%Y-%m-%d")
                                    if hasattr(item, "addedAt")
                                    else ""
                                ),
                                "plex_id": item.ratingKey,
                            }
                        )
                except:
                    pass

                library_info["libraries"].append(section_info)

            return ToolResult(
                success=True,
                data=library_info,
                message=f"Retrieved library info for {len(library_info['libraries'])} sections",
                execution_time=time.time() - start_time,
                metadata={
                    "source": "plex_library",
                    "timestamp": datetime.now().isoformat(),
                },
            )

        except Exception as e:
            return ToolResult(
                success=False,
                message=f"Failed to get library info: {str(e)}",
                execution_time=time.time() - start_time,
            )

    async def _manage_watchlist(
        self, kwargs: Dict[str, Any], start_time: float
    ) -> ToolResult:
        """Manage watchlist and continue watching functionality"""
        # Placeholder for watchlist management
        action = kwargs.get("action", "").lower()

        return ToolResult(
            success=False,
            message="Watchlist management not yet implemented - requires Plex Pass features",
            execution_time=time.time() - start_time,
        )

    def _process_search_results(
        self, results: List[Dict], query: str
    ) -> Dict[str, Any]:
        """Process and rank search results by relevance"""
        processed_results = {
            "query": query,
            "results": [],
            "total_results": len(results),
            "summary": "",
        }

        if not results:
            return processed_results

        # Sort by relevance (title similarity to query)
        def calculate_relevance(item):
            title = item.get("title", "").lower()
            query_lower = query.lower()

            # Exact match gets highest score
            if query_lower == title:
                return 1.0

            # Use sequence matcher for similarity
            return SequenceMatcher(None, query_lower, title).ratio()

        # Sort and add relevance scores
        sorted_results = sorted(results, key=calculate_relevance, reverse=True)

        for i, result in enumerate(sorted_results):
            result["rank"] = i + 1
            result["relevance_score"] = calculate_relevance(result)
            processed_results["results"].append(result)

        # Generate summary
        if processed_results["results"]:
            top_result = processed_results["results"][0]
            media_type = top_result.get("type", "media")
            title = top_result.get("title", "Unknown")
            year = top_result.get("year", "")
            year_str = f" ({year})" if year else ""

            processed_results["summary"] = (
                f"Best match: {title}{year_str} ({media_type})"
            )

        return processed_results

    async def health_check(self) -> bool:
        """Check if Plex server is accessible"""
        if not PLEXAPI_AVAILABLE or not self.plex_url or not self.plex_token:
            return False

        try:
            if not self.plex:
                self._initialize_plex()

            if self.plex:
                # Simple ping to check connectivity
                _ = self.plex.library.sections()
                return True
        except:
            pass

        return False

    def get_configuration_help(self) -> str:
        """Return help text for configuring this tool"""
        return """
PLEX MEDIA TOOL CONFIGURATION

1. Install PlexAPI:
   pip install plexapi

2. Get Plex Server Token:
   - Go to Plex Web App → Settings → Account → Privacy
   - Show Advanced, copy your Plex Token
   - OR visit: https://support.plex.tv/articles/204059436-finding-an-authentication-token-x-plex-token/

3. Set Environment Variables:
   PLEX_SERVER_URL=http://your-plex-server:32400
   PLEX_TOKEN=your_plex_token_here
   
4. Optional - Home Assistant Integration:
   HOME_ASSISTANT_URL=https://10.10.30.10:8123
   HOME_ASSISTANT_TOKEN=your_ha_long_lived_token

5. Device Configuration:
   - Edit plex_config.json in this directory
   - Map rooms to Plex clients and TV entities

Features:
- Search movies, shows, music across all libraries
- Smart content matching and ranking
- Room-aware playback (when fully configured)
- Library browsing and statistics
- Continue watching and watchlist management

Example queries:
- "Search for movie 330"
- "Play The Matrix in living room"
- "What movies do I have from 2023"
- "Show my music library"
- "Continue watching Breaking Bad"
"""

    @classmethod
    async def create_instance(cls):
        """Create instance for auto-loader"""
        return cls()

    @classmethod
    def get_intents(cls):
        """Get tool intents for semantic matching"""
        return [
            ToolIntent(
                tool_name="plex_media",
                capability="search_media",
                keywords=[
                    "play",
                    "watch",
                    "movie",
                    "film",
                    "show",
                    "series",
                    "episode",
                    "music",
                    "song",
                    "album",
                    "artist",
                    "search",
                    "find",
                    "plex",
                    "media",
                    "library",
                    "video",
                    "tv",
                ],
                intent_patterns=[
                    r"(play|watch|put on).*",
                    r"search.*for.*",
                    r"find.*movie",
                    r"what.*(movies|shows|music).*have",
                    r"(continue|resume).*watching",
                    r"play.*music",
                    r"put on.*show",
                ],
                examples=[
                    "Play the movie 330",
                    "Search for Breaking Bad episodes",
                    "What movies do I have with Tom Hanks",
                    "Put on some jazz music",
                    "Continue watching The Office",
                    "Find movies from 2023",
                ],
                category="media",
                priority=3,
            )
        ]


# Export the tool for auto-loading (legacy support)
def create_tool():
    """Factory function to create the tool instance"""
    return PlexMediaTool()
