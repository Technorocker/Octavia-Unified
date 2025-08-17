# src/tools/implementations/home_automation/hass_integration.py
import aiohttp
import time
from typing import List, Dict, Any
from ...base.base_tool import (
    BaseTool,
    ToolResult,
    ToolCapability,
    ToolCategory,
    ToolPriority,
)


class HomeAssistantTool(BaseTool):
    """Integration with Home Assistant for smart home control."""

    def __init__(self, hass_url: str, access_token: str):
        super().__init__(
            name="home_assistant",
            description="Control smart home devices through Home Assistant",
            category=ToolCategory.HOME_AUTOMATION,
            priority=ToolPriority.CRITICAL,
        )
        self.hass_url = hass_url.rstrip("/")
        self.access_token = access_token
        self.headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
        }

    @property
    def capabilities(self) -> List[ToolCapability]:
        return [
            ToolCapability(
                name="get_states",
                description="Get current state of all entities or specific entity",
                required_params=[],
                optional_params=["entity_id", "domain"],
                examples=["Get all light states", "Get thermostat temperature"],
            ),
            ToolCapability(
                name="call_service",
                description="Call a Home Assistant service",
                required_params=["domain", "service"],
                optional_params=["entity_id", "service_data"],
                examples=["Turn on living room lights", "Set thermostat to 72 degrees"],
            ),
            ToolCapability(
                name="toggle_entity",
                description="Toggle an entity on/off",
                required_params=["entity_id"],
                examples=["Toggle living room lights"],
            ),
        ]

    async def execute(self, capability: str, **kwargs) -> ToolResult:
        """Execute Home Assistant capability."""
        start_time = time.time()

        try:
            if not await self.validate_input(capability, **kwargs):
                return ToolResult(
                    success=False,
                    message="Invalid input parameters",
                    execution_time=time.time() - start_time,
                )

            if capability == "get_states":
                result = await self._get_states(**kwargs)
            elif capability == "call_service":
                result = await self._call_service(**kwargs)
            elif capability == "toggle_entity":
                result = await self._toggle_entity(**kwargs)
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
                message=f"Home Assistant operation failed: {str(e)}",
                execution_time=execution_time,
            )

    async def _get_states(
        self, entity_id: str = None, domain: str = None
    ) -> ToolResult:
        """Get entity states."""
        url = f"{self.hass_url}/api/states"
        if entity_id:
            url += f"/{entity_id}"

        async with aiohttp.ClientSession() as session:
            async with session.get(url, headers=self.headers) as response:
                if response.status == 200:
                    data = await response.json()

                    # Filter by domain if specified
                    if domain and not entity_id:
                        if isinstance(data, list):
                            data = [
                                entity
                                for entity in data
                                if entity.get("entity_id", "").startswith(f"{domain}.")
                            ]

                    return ToolResult(
                        success=True,
                        data=data,
                        message=f"Retrieved states for {entity_id or domain or 'all entities'}",
                    )
                else:
                    return ToolResult(
                        success=False,
                        message=f"Failed to get states: {response.status}",
                    )

    async def _call_service(
        self,
        domain: str,
        service: str,
        entity_id: str = None,
        service_data: Dict[str, Any] = None,
    ) -> ToolResult:
        """Call a Home Assistant service."""
        url = f"{self.hass_url}/api/services/{domain}/{service}"

        payload = {}
        if entity_id:
            payload["entity_id"] = entity_id
        if service_data:
            payload.update(service_data)

        async with aiohttp.ClientSession() as session:
            async with session.post(
                url, headers=self.headers, json=payload
            ) as response:
                if response.status == 200:
                    return ToolResult(
                        success=True,
                        data=await response.json(),
                        message=f"Successfully called {domain}.{service}",
                    )
                else:
                    return ToolResult(
                        success=False, message=f"Service call failed: {response.status}"
                    )

    async def _toggle_entity(self, entity_id: str) -> ToolResult:
        """Toggle an entity."""
        domain = entity_id.split(".")[0]
        return await self._call_service(domain, "toggle", entity_id=entity_id)
