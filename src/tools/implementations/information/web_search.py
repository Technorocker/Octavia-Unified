# src/tools/implementations/information/web_search.py
import aiohttp  # For async HTTP requests
import time  # Add missing import
from typing import List, Optional
from ...base.base_tool import (
    BaseTool,
    ToolResult,
    ToolCapability,
    ToolCategory,
    ToolPriority,
)


class BraveWebSearchTool(BaseTool):
    """Web search using Brave Search API with .env configuration."""

    def __init__(self, api_key: str = None):
        super().__init__(
            name="brave_web_search",
            description="Search the web for current information using Brave Search API",
            category=ToolCategory.INFORMATION,
            priority=ToolPriority.HIGH,
        )
        # Use provided key or get from environment
        self.api_key = api_key or os.getenv("BRAVE_API_KEY")
        if not self.api_key:
            raise ValueError("Brave API key not found in environment variables")

        self.base_url = "https://api.search.brave.com/res/v1/web/search"

    @classmethod
    async def create_instance(cls):
        """Factory method to create instance with environment config."""
        if not ToolConfig.is_tool_enabled("brave_web_search"):
            return None

        api_key = ToolConfig.get_api_key("brave")
        if not api_key:
            print("Warning: Brave API key not found, skipping tool")
            return None

        return cls(api_key=api_key)

    @property
    def capabilities(self) -> List[ToolCapability]:
        return [
            ToolCapability(
                name="search",
                description="Search the web for information",
                required_params=["query"],
                optional_params=["count", "freshness", "country"],
                examples=[
                    "Search for 'latest AI developments'",
                    "Search for 'weather in New York' with freshness=pd (past day)",
                ],
            ),
            ToolCapability(
                name="news_search",
                description="Search specifically for news articles",
                required_params=["query"],
                optional_params=["count", "freshness"],
                examples=["Search news for 'Tesla stock price'"],
            ),
        ]

    async def execute(self, capability: str, **kwargs) -> ToolResult:
        """Execute web search capability."""
        start_time = time.time()

        try:
            if not await self.validate_input(capability, **kwargs):
                return ToolResult(
                    success=False,
                    message="Invalid input parameters",
                    execution_time=time.time() - start_time,
                )

            if capability == "search":
                result = await self._web_search(**kwargs)
            elif capability == "news_search":
                result = await self._news_search(**kwargs)
            else:
                return ToolResult(
                    success=False,
                    message=f"Unknown capability: {capability}",
                    execution_time=time.time() - start_time,
                )

            execution_time = time.time() - start_time
            await self._track_usage(result.success, execution_time)
            result.execution_time = execution_time

            return result

        except Exception as e:
            execution_time = time.time() - start_time
            await self._track_usage(False, execution_time)

            return ToolResult(
                success=False,
                message=f"Search failed: {str(e)}",
                execution_time=execution_time,
            )

    async def _web_search(self, query: str, count: int = 5, **kwargs) -> ToolResult:
        """Perform web search."""
        headers = {
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "X-Subscription-Token": self.api_key,
        }

        params = {
            "q": query,
            "count": min(count, 20),  # Brave API limit
            "search_lang": "en",
            "country": kwargs.get("country", "US"),
            "safesearch": "moderate",
        }

        if "freshness" in kwargs:
            params["freshness"] = kwargs["freshness"]

        async with aiohttp.ClientSession() as session:
            async with session.get(
                self.base_url, headers=headers, params=params
            ) as response:
                if response.status == 200:
                    data = await response.json()

                    results = []
                    for result in data.get("web", {}).get("results", []):
                        results.append(
                            {
                                "title": result.get("title"),
                                "url": result.get("url"),
                                "description": result.get("description"),
                                "published": result.get("age"),
                            }
                        )

                    return ToolResult(
                        success=True,
                        data={
                            "query": query,
                            "results": results,
                            "total_results": len(results),
                        },
                        message=f"Found {len(results)} results for '{query}'",
                    )
                else:
                    return ToolResult(
                        success=False,
                        message=f"Search API returned status {response.status}",
                    )

    async def _news_search(self, query: str, count: int = 5, **kwargs) -> ToolResult:
        """Search specifically for news articles."""
        # Similar implementation but using news endpoint or filtering
        # This is a simplified version - you'd implement the actual news search
        return await self._web_search(f"{query} site:news", count=count, **kwargs)
