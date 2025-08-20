"""
Brave Search Tool for OCTAVIA
Provides web search capabilities using Brave Search API for privacy-focused searching
"""

import os
import time
import aiohttp
import asyncio
from typing import Dict, List, Any
from datetime import datetime
import logging

from ...base.base_tool import (
    BaseTool,
    ToolResult,
    ToolCategory,
    ToolPriority,
    ToolCapability,
)
from ...registry.intent_manager import ToolIntent


class BraveSearchTool(BaseTool):
    """
    Web search tool using Brave Search API
    Privacy-focused alternative to Google/Bing
    """

    def __init__(self):
        super().__init__(
            name="brave_search",
            description="Search the web using Brave Search API for current information",
            category=ToolCategory.INFORMATION,
            priority=ToolPriority.HIGH,
        )

        # Brave Search API configuration
        self.api_key = os.environ.get("BRAVE_SEARCH_API_KEY", "")
        self.web_search_url = "https://api.search.brave.com/res/v1/web/search"
        self.local_pois_url = "https://api.search.brave.com/res/v1/local/pois"
        self.local_descriptions_url = (
            "https://api.search.brave.com/res/v1/local/descriptions"
        )
        self.timeout = 10.0

        self.logger = logging.getLogger(__name__)

        if not self.api_key:
            self.logger.warning(
                "BRAVE_SEARCH_API_KEY not set - web search will be disabled"
            )

    @property
    def capabilities(self) -> List[ToolCapability]:
        """Return tool capabilities"""
        return [
            ToolCapability(
                name="search_web",
                description="Search the web for current information on any topic",
                required_params=["query"],
                optional_params=["count", "country", "search_lang", "ui_lang"],
                examples=[
                    "What's the current weather in New York?",
                    "Latest news about AI developments",
                    "How to fix a leaky faucet",
                    "Best restaurants in Seattle 2024",
                ],
            ),
            ToolCapability(
                name="search_local",
                description="Search for local businesses and places of interest",
                required_params=["query"],
                optional_params=["lat", "lon", "radius", "count"],
                examples=[
                    "Coffee shops near me",
                    "Best pizza places in downtown Seattle",
                    "Gas stations within 5 miles",
                    "Hospitals in New York City",
                ],
            ),
            ToolCapability(
                name="get_local_descriptions",
                description="Get AI-generated descriptions for local places",
                required_params=["location_ids"],
                optional_params=[],
                examples=[
                    "Get description for restaurant location",
                    "Describe this local business",
                ],
            ),
        ]

    def can_handle(self, intent: str, entities: Dict[str, Any]) -> float:
        """
        Determine if this tool can handle the given intent
        Returns confidence score 0.0-1.0
        """
        # Keywords that indicate web search is needed
        web_keywords = [
            "search",
            "find",
            "look up",
            "google",
            "web",
            "internet",
            "current",
            "latest",
            "recent",
            "news",
            "today",
            "weather",
            "price",
            "cost",
            "where to buy",
            "how to",
            "tutorial",
            "guide",
            "instructions",
            "what is",
            "who is",
            "when did",
            "where is",
        ]

        # Local search keywords (indicate local business/POI search)
        local_keywords = [
            "near me",
            "nearby",
            "close to",
            "around here",
            "restaurant",
            "coffee",
            "gas station",
            "hospital",
            "store",
            "shop",
            "business",
            "location",
            "address",
            "directions to",
            "where can I",
            "local",
            "in my area",
        ]

        # Time-sensitive keywords (require current data)
        time_keywords = [
            "today",
            "now",
            "current",
            "latest",
            "recent",
            "this week",
            "this month",
            "2024",
            "2025",
            "stock price",
            "exchange rate",
            "weather",
            "news",
            "events",
            "schedule",
        ]

        query_lower = intent.lower()

        # Very high confidence for local search requests
        for keyword in local_keywords:
            if keyword in query_lower:
                return 0.95

        # High confidence for explicit search requests
        for keyword in web_keywords:
            if keyword in query_lower:
                return 0.9

        # High confidence for time-sensitive queries
        for keyword in time_keywords:
            if keyword in query_lower:
                return 0.8

        # Medium confidence for question patterns
        question_patterns = ["what", "who", "when", "where", "why", "how"]
        if any(pattern in query_lower for pattern in question_patterns):
            return 0.6

        # Low confidence for general queries
        return 0.3

    async def execute(self, capability: str, **kwargs) -> ToolResult:
        """Execute web search using Brave Search API"""
        start_time = time.time()

        if not self.api_key:
            return ToolResult(
                success=False,
                message="Brave Search API key not configured",
                execution_time=time.time() - start_time,
            )

        if capability not in ["search_web", "search_local", "get_local_descriptions"]:
            return ToolResult(
                success=False,
                message=f"Unknown capability: {capability}",
                execution_time=time.time() - start_time,
            )

        try:
            if capability == "search_web":
                return await self._search_web(kwargs, start_time)
            elif capability == "search_local":
                return await self._search_local(kwargs, start_time)
            elif capability == "get_local_descriptions":
                return await self._get_local_descriptions(kwargs, start_time)

        except asyncio.TimeoutError:
            self.logger.error(f"Search timeout")
            return ToolResult(
                success=False,
                message="Search request timed out",
                execution_time=time.time() - start_time,
            )
        except Exception as e:
            self.logger.error(f"Search error: {e}")
            return ToolResult(
                success=False,
                message=f"Search failed: {str(e)}",
                execution_time=time.time() - start_time,
            )

    async def _search_web(
        self, kwargs: Dict[str, Any], start_time: float
    ) -> ToolResult:
        """Execute web search using Brave Search API"""
        query = kwargs.get("query", "").strip()
        if not query:
            return ToolResult(
                success=False,
                message="Search query is required",
                execution_time=time.time() - start_time,
            )

        # Prepare search parameters
        search_params = {
            "q": query,
            "count": kwargs.get("count", 10),
            "country": kwargs.get("country", "US"),
            "search_lang": kwargs.get("search_lang", "en"),
            "ui_lang": kwargs.get("ui_lang", "en-US"),
            "spellcheck": 1,
            "result_filter": "web",
        }

        # Make API request
        headers = {
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "X-Subscription-Token": self.api_key,
        }

        self.logger.info(f"Web searching Brave for: {query}")

        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.timeout)
        ) as session:
            async with session.get(
                self.web_search_url, params=search_params, headers=headers
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    self.logger.error(
                        f"Brave API error {response.status}: {error_text}"
                    )
                    return ToolResult(
                        success=False,
                        message=f"Web search API error: {response.status}",
                        execution_time=time.time() - start_time,
                    )

                search_data = await response.json()

        # Process search results
        results = self._process_search_results(search_data, query)

        return ToolResult(
            success=True,
            data=results,
            message=f"Found {len(results.get('results', []))} web search results",
            execution_time=time.time() - start_time,
            metadata={
                "query": query,
                "source": "brave_web_search",
                "timestamp": datetime.now().isoformat(),
            },
        )

    async def _search_local(
        self, kwargs: Dict[str, Any], start_time: float
    ) -> ToolResult:
        """Execute local search using Brave Local Search API"""
        query = kwargs.get("query", "").strip()
        if not query:
            return ToolResult(
                success=False,
                message="Search query is required for local search",
                execution_time=time.time() - start_time,
            )

        # First, do a web search to get local results
        search_params = {
            "q": query,
            "count": kwargs.get("count", 20),
            "country": kwargs.get("country", "US"),
            "search_lang": kwargs.get("search_lang", "en"),
            "ui_lang": kwargs.get("ui_lang", "en-US"),
            "spellcheck": 1,
            "result_filter": "web",
        }

        # Add location parameters if provided
        if "lat" in kwargs and "lon" in kwargs:
            search_params["lat"] = kwargs["lat"]
            search_params["lon"] = kwargs["lon"]
        if "radius" in kwargs:
            search_params["radius"] = kwargs["radius"]

        headers = {
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "X-Subscription-Token": self.api_key,
        }

        self.logger.info(f"Local searching Brave for: {query}")

        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.timeout)
        ) as session:
            # Get web search results first
            async with session.get(
                self.web_search_url, params=search_params, headers=headers
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    self.logger.error(
                        f"Brave API error {response.status}: {error_text}"
                    )
                    return ToolResult(
                        success=False,
                        message=f"Local search API error: {response.status}",
                        execution_time=time.time() - start_time,
                    )

                search_data = await response.json()

            # Extract location IDs from web search results for POI details
            location_ids = []
            if "locations" in search_data:
                locations = search_data.get("locations", {}).get("results", [])
                location_ids = [
                    loc.get("id") for loc in locations[:20] if loc.get("id")
                ]

            # Get additional POI details if location IDs found
            poi_data = {}
            if location_ids:
                poi_params = {"ids": ",".join(location_ids)}
                try:
                    async with session.get(
                        self.local_pois_url, params=poi_params, headers=headers
                    ) as poi_response:
                        if poi_response.status == 200:
                            poi_data = await poi_response.json()
                except Exception as e:
                    self.logger.warning(f"Failed to get POI details: {e}")

        # Process local search results
        results = self._process_local_results(search_data, poi_data, query)

        return ToolResult(
            success=True,
            data=results,
            message=f"Found {len(results.get('results', []))} local search results",
            execution_time=time.time() - start_time,
            metadata={
                "query": query,
                "source": "brave_local_search",
                "timestamp": datetime.now().isoformat(),
            },
        )

    async def _get_local_descriptions(
        self, kwargs: Dict[str, Any], start_time: float
    ) -> ToolResult:
        """Get AI-generated descriptions for local places"""
        location_ids = kwargs.get("location_ids", [])
        if not location_ids:
            return ToolResult(
                success=False,
                message="Location IDs are required",
                execution_time=time.time() - start_time,
            )

        # Ensure we don't exceed the 20 location limit
        if len(location_ids) > 20:
            location_ids = location_ids[:20]

        params = {"ids": ",".join(location_ids)}
        headers = {
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "X-Subscription-Token": self.api_key,
        }

        self.logger.info(f"Getting descriptions for {len(location_ids)} locations")

        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.timeout)
        ) as session:
            async with session.get(
                self.local_descriptions_url, params=params, headers=headers
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    self.logger.error(
                        f"Brave Descriptions API error {response.status}: {error_text}"
                    )
                    return ToolResult(
                        success=False,
                        message=f"Descriptions API error: {response.status}",
                        execution_time=time.time() - start_time,
                    )

                descriptions_data = await response.json()

        # Process descriptions
        results = self._process_descriptions(descriptions_data, location_ids)

        return ToolResult(
            success=True,
            data=results,
            message=f"Retrieved descriptions for {len(results.get('descriptions', []))} locations",
            execution_time=time.time() - start_time,
            metadata={
                "location_ids": location_ids,
                "source": "brave_local_descriptions",
                "timestamp": datetime.now().isoformat(),
            },
        )

    def _process_search_results(self, search_data: Dict, query: str) -> Dict[str, Any]:
        """Process and format search results"""
        processed_results = {
            "query": query,
            "results": [],
            "summary": "",
            "total_results": 0,
        }

        if not search_data or "web" not in search_data:
            return processed_results

        web_results = search_data.get("web", {})
        results = web_results.get("results", [])

        processed_results["total_results"] = len(results)

        # Process individual results
        for i, result in enumerate(results[:10]):  # Limit to top 10
            processed_result = {
                "rank": i + 1,
                "title": result.get("title", "").strip(),
                "url": result.get("url", ""),
                "description": result.get("description", "").strip(),
                "published": result.get("age", ""),
                "relevance_score": 1.0 - (i * 0.1),  # Simple relevance scoring
            }

            # Clean up description
            description = processed_result["description"]
            if len(description) > 300:
                description = description[:297] + "..."
                processed_result["description"] = description

            processed_results["results"].append(processed_result)

        # Generate summary of top results
        if results:
            top_results = processed_results["results"][:3]
            summary_parts = []

            for result in top_results:
                if result["title"] and result["description"]:
                    summary_parts.append(
                        f"{result['title']}: {result['description'][:150]}..."
                    )

            if summary_parts:
                processed_results["summary"] = " | ".join(summary_parts)

        return processed_results

    def _process_local_results(
        self, search_data: Dict, poi_data: Dict, query: str
    ) -> Dict[str, Any]:
        """Process and format local search results with POI data"""
        processed_results = {
            "query": query,
            "results": [],
            "locations": [],
            "summary": "",
            "total_results": 0,
        }

        if not search_data:
            return processed_results

        # Process web results (may contain local businesses)
        if "web" in search_data:
            web_results = search_data.get("web", {}).get("results", [])
            for i, result in enumerate(web_results[:10]):
                processed_result = {
                    "rank": i + 1,
                    "title": result.get("title", "").strip(),
                    "url": result.get("url", ""),
                    "description": result.get("description", "").strip(),
                    "type": "web_result",
                }
                processed_results["results"].append(processed_result)

        # Process location results if available
        if "locations" in search_data:
            locations = search_data.get("locations", {}).get("results", [])
            for i, location in enumerate(locations):
                location_result = {
                    "id": location.get("id"),
                    "name": location.get("name", "").strip(),
                    "address": location.get("address", "").strip(),
                    "phone": location.get("phone", ""),
                    "website": location.get("website", ""),
                    "rating": location.get("rating"),
                    "review_count": location.get("review_count"),
                    "category": location.get("category", ""),
                    "latitude": location.get("coordinates", {}).get("lat"),
                    "longitude": location.get("coordinates", {}).get("lon"),
                    "type": "local_business",
                }

                # Add POI details if available
                location_id = location.get("id")
                if location_id and poi_data and "results" in poi_data:
                    poi_details = next(
                        (
                            poi
                            for poi in poi_data["results"]
                            if poi.get("id") == location_id
                        ),
                        None,
                    )
                    if poi_details:
                        location_result.update(
                            {
                                "hours": poi_details.get("hours", {}),
                                "photos": poi_details.get("photos", []),
                                "reviews": poi_details.get("reviews", []),
                                "amenities": poi_details.get("amenities", []),
                            }
                        )

                processed_results["locations"].append(location_result)

        processed_results["total_results"] = len(processed_results["results"]) + len(
            processed_results["locations"]
        )

        # Generate summary
        if processed_results["locations"]:
            top_locations = processed_results["locations"][:3]
            summary_parts = []
            for loc in top_locations:
                name = loc.get("name", "Business")
                address = loc.get("address", "No address")
                rating = loc.get("rating", "No rating")
                summary_parts.append(f"{name} at {address} (Rating: {rating})")
            processed_results["summary"] = " | ".join(summary_parts)

        return processed_results

    def _process_descriptions(
        self, descriptions_data: Dict, location_ids: List[str]
    ) -> Dict[str, Any]:
        """Process AI-generated location descriptions"""
        processed_results = {
            "location_ids": location_ids,
            "descriptions": [],
            "total_descriptions": 0,
        }

        if not descriptions_data or "results" not in descriptions_data:
            return processed_results

        descriptions = descriptions_data.get("results", [])
        for desc in descriptions:
            description_result = {
                "location_id": desc.get("id"),
                "description": desc.get("description", "").strip(),
                "generated_at": desc.get("generated_at"),
                "confidence": desc.get("confidence", 0.0),
            }
            processed_results["descriptions"].append(description_result)

        processed_results["total_descriptions"] = len(processed_results["descriptions"])
        return processed_results

    def get_search_summary(self, results: Dict[str, Any]) -> str:
        """Generate a concise summary for the AI to use"""
        if not results or not results.get("results"):
            return "No search results found."

        query = results.get("query", "")
        top_results = results.get("results", [])[:3]  # Top 3 results

        summary_lines = [f"Web search results for '{query}':"]

        for i, result in enumerate(top_results, 1):
            title = result.get("title", "Untitled")
            description = result.get("description", "No description")

            # Truncate for conciseness
            if len(description) > 200:
                description = description[:197] + "..."

            summary_lines.append(f"{i}. {title} - {description}")

        return "\n".join(summary_lines)

    async def health_check(self) -> bool:
        """Check if Brave Search API is accessible"""
        if not self.api_key:
            return False

        try:
            # Simple test search
            result = await self.execute("search_web", {"query": "test"})
            return result.success
        except:
            return False

    def get_configuration_help(self) -> str:
        """Return help text for configuring this tool"""
        return """
BRAVE SEARCH TOOL CONFIGURATION

1. Get Brave Search API Key:
   - Go to https://api.search.brave.com/
   - Sign up for a free account (1000 searches/month)
   - Generate your API key

2. Set Environment Variable:
   Windows: set BRAVE_SEARCH_API_KEY=your_api_key_here
   Linux/Mac: export BRAVE_SEARCH_API_KEY=your_api_key_here

3. Restart OCTAVIA to load the configuration

Features:
- Privacy-focused web search
- Real-time information lookup  
- Current events and news
- Weather, prices, and facts
- How-to guides and tutorials

Example queries:
- "What's the current weather in New York?"
- "Latest news about AI"
- "How to fix a leaky faucet"
- "Best restaurants in Seattle 2024"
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
                tool_name="brave_search",
                capability="search_web",
                keywords=[
                    "search",
                    "find",
                    "look up",
                    "google",
                    "web",
                    "internet",
                    "current",
                    "latest",
                    "recent",
                    "news",
                    "today",
                    "now",
                    "weather",
                    "price",
                    "cost",
                    "where to buy",
                    "how to",
                    "tutorial",
                    "guide",
                    "instructions",
                    "what is",
                    "who is",
                    "when did",
                    "where is",
                    "near me",
                    "nearby",
                    "close to",
                    "around here",
                    "local",
                    "restaurant",
                    "coffee",
                    "gas station",
                    "hospital",
                    "store",
                ],
                intent_patterns=[
                    r"what.*(today|now|current|latest)",
                    r"(search|find|look up)",
                    r"(don't know|not sure|tell me about)",
                    r"(weather|temperature|forecast)",
                    r"(price|cost|buy)",
                    r"(news|events|happening)",
                    r"(near me|nearby|close to|around here)",
                    r"(restaurant|coffee|gas station|hospital|store).*near",
                ],
                examples=[
                    "What's the weather today?",
                    "Search for recent AI news",
                    "I don't know about that topic",
                    "How to fix a leaky faucet",
                    "Current price of Bitcoin",
                    "Latest news about Tesla",
                    "Coffee shops near me",
                    "Best pizza places nearby",
                    "Gas stations close to my location",
                ],
                category="information",
                priority=2,
            )
        ]


# Export the tool for auto-loading (legacy support)
def create_tool():
    """Factory function to create the tool instance"""
    return BraveSearchTool()
