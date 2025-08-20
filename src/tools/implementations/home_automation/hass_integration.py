# src/tools/implementations/home_automation/hass_integration.py
import aiohttp
import asyncio
import logging
import ssl
import time
import os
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

    def __init__(self):
        super().__init__(
            name="home_assistant",
            description="Control smart home devices through Home Assistant",
            category=ToolCategory.HOME_AUTOMATION,
            priority=ToolPriority.CRITICAL,
        )

        # Initialize logger first
        self.logger = logging.getLogger(__name__)

        # Load Home Assistant configuration from environment
        self.hass_url = os.environ.get("HOME_ASSISTANT_URL", "").rstrip("/")
        self.access_token = os.environ.get("HOME_ASSISTANT_TOKEN", "")

        if not self.hass_url or not self.access_token:
            self.logger.error(
                "Home Assistant configuration missing - check HOME_ASSISTANT_URL and HOME_ASSISTANT_TOKEN environment variables"
            )
            raise ValueError(
                "Home Assistant not configured - missing URL or token in environment variables"
            )

        self.headers = {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json",
        }

        # Log connection configuration for debugging
        self.logger.info(f"HomeAssistant Tool initialized:")
        self.logger.info(f"  URL: {self.hass_url}")
        self.logger.info(
            f"  Token: {'*' * (len(self.access_token) - 4) + self.access_token[-4:] if len(self.access_token) > 4 else '****'}"
        )
        self.logger.info(f"  Using HTTPS: {self.hass_url.startswith('https://')}")

        # SSL context for local HTTPS connections
        self.ssl_context = None
        if self.hass_url.startswith("https://"):
            self.ssl_context = ssl.create_default_context()
            self.ssl_context.check_hostname = False
            self.ssl_context.verify_mode = ssl.CERT_NONE

        # Connection configuration for reliability
        self.connector = None
        self.timeout = aiohttp.ClientTimeout(total=30, connect=10)

    def _get_connector(self):
        """Get or create HTTP connector with proper configuration"""
        if self.connector is None or self.connector.closed:
            self.connector = aiohttp.TCPConnector(
                ssl=self.ssl_context,
                limit=10,  # Total connection pool limit
                limit_per_host=5,  # Connections per host
                ttl_dns_cache=300,  # DNS cache TTL
                use_dns_cache=True,
                keepalive_timeout=30,  # Keep connections alive
                enable_cleanup_closed=True,
            )
        return self.connector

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
            ToolCapability(
                name="get_areas",
                description="Get all areas/rooms defined in Home Assistant",
                required_params=[],
                optional_params=[],
                examples=["Get all rooms", "List available areas"],
            ),
            ToolCapability(
                name="get_entities_by_area",
                description="Get entities in a specific area/room",
                required_params=["area_name"],
                optional_params=["domain"],
                examples=["Get lights in living room", "Get all devices in kitchen"],
            ),
            ToolCapability(
                name="search_entities",
                description="Search entities by friendly name or entity ID pattern",
                required_params=["query"],
                optional_params=["domain", "fuzzy_match"],
                examples=["Find lights with 'living' in name", "Search for all sensors"],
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
            elif capability == "get_areas":
                result = await self._get_areas(**kwargs)
            elif capability == "get_entities_by_area":
                result = await self._get_entities_by_area(**kwargs)
            elif capability == "search_entities":
                result = await self._search_entities(**kwargs)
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
        """Get entity states with comprehensive information and retry logic."""
        url = f"{self.hass_url}/api/states"

        # Only append specific entity_id if it's a complete entity ID (contains a dot)
        if entity_id and "." in entity_id:
            url += f"/{entity_id}"
            specific_entity = True
        else:
            specific_entity = False

        # Retry logic for connection issues
        max_retries = 3
        self.logger.debug(f"Starting GET request to: {url}")
        self.logger.debug(f"Headers: {dict(self.headers)}")

        for attempt in range(max_retries):
            try:
                self.logger.debug(
                    f"Attempt {attempt + 1}/{max_retries}: Creating session..."
                )
                async with aiohttp.ClientSession(
                    connector=self._get_connector(), timeout=self.timeout
                ) as session:
                    self.logger.debug(f"Session created, making GET request to {url}")
                    async with session.get(url, headers=self.headers) as response:
                        self.logger.debug(f"Received response: {response.status}")
                        if response.status == 200:
                            data = await response.json()

                            # Filter by domain if specified (or if entity_id is just a domain)
                            filter_domain = domain or (
                                entity_id
                                if entity_id and "." not in entity_id
                                else None
                            )

                            if filter_domain and not specific_entity:
                                if isinstance(data, list):
                                    # Filter entity data (skip enhancement for performance)
                                    filtered_entities = []
                                    for entity in data:
                                        if entity.get("entity_id", "").startswith(
                                            f"{filter_domain}."
                                        ):
                                            filtered_entities.append(entity)
                                    data = filtered_entities

                            # Format response for consistency
                            if specific_entity:
                                entities = (
                                    [data] if not isinstance(data, list) else data
                                )
                            else:
                                entities = data if isinstance(data, list) else [data]

                            # Simple summary for performance
                            summary = {
                                "total_entities": len(entities),
                                "domain_filter": filter_domain,
                            }

                            return ToolResult(
                                success=True,
                                data={"entities": entities, "summary": summary},
                                message=f"Retrieved {len(entities)} entities for {entity_id or domain or 'all entities'}",
                            )
                        else:
                            if attempt == max_retries - 1:  # Last attempt
                                return ToolResult(
                                    success=False,
                                    message=f"Failed to get states: {response.status}",
                                    data={"status_code": response.status, "url": url},
                                )
                            else:
                                self.logger.warning(
                                    f"HTTP {response.status} on attempt {attempt + 1}, retrying..."
                                )
                                await asyncio.sleep(1)  # Brief delay before retry
                                continue

            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                self.logger.error(
                    f"HTTP connection error (attempt {attempt + 1}): {type(e).__name__}: {e}"
                )
                self.logger.error(f"URL: {url}")
                self.logger.error(f"Headers: {dict(self.headers)}")
                if attempt == max_retries - 1:  # Last attempt
                    self.logger.error(
                        f"Connection failed after {max_retries} attempts: {e}"
                    )
                    return ToolResult(
                        success=False,
                        message=f"Connection to Home Assistant failed: {str(e)}",
                        data={
                            "error": str(e),
                            "url": url,
                            "error_type": type(e).__name__,
                        },
                    )
                else:
                    self.logger.warning(
                        f"Connection error on attempt {attempt + 1}: {e}, retrying..."
                    )
                    await asyncio.sleep(1 * (attempt + 1))  # Exponential backoff
            except Exception as e:
                self.logger.error(
                    f"Unexpected error (attempt {attempt + 1}): {type(e).__name__}: {e}"
                )
                if attempt == max_retries - 1:
                    return ToolResult(
                        success=False,
                        message=f"Unexpected error communicating with Home Assistant: {str(e)}",
                        data={
                            "error": str(e),
                            "url": url,
                            "error_type": type(e).__name__,
                        },
                    )
                else:
                    await asyncio.sleep(1 * (attempt + 1))

    async def _call_service(
        self,
        domain: str,
        service: str,
        entity_id: str = None,
        service_data: Dict[str, Any] = None,
        verify_state_change: bool = True,
    ) -> ToolResult:
        """Call a Home Assistant service with enhanced validation and state verification."""
        url = f"{self.hass_url}/api/services/{domain}/{service}"

        # Prepare payload
        payload = {}
        if entity_id:
            payload["entity_id"] = entity_id
        if service_data:
            payload.update(service_data)

        # Convert entity_id to list for consistent handling
        entity_list = []
        if entity_id:
            if isinstance(entity_id, list):
                entity_list = entity_id
            elif isinstance(entity_id, str):
                entity_list = [entity_id] if entity_id else []

        self.logger.info(
            f"Calling HA service {domain}.{service} on entities: {entity_list}"
        )
        self.logger.debug(f"Service payload: {payload}")

        # Step 1: Get initial states if verification is requested
        initial_states = {}
        if verify_state_change and entity_list:
            for entity in entity_list:
                try:
                    state_result = await self._get_states(entity_id=entity)
                    if state_result.success and state_result.data.get("entities"):
                        entity_data = state_result.data["entities"][0]
                        initial_states[entity] = {
                            "state": entity_data.get("state"),
                            "attributes": entity_data.get("attributes", {}),
                            "last_changed": entity_data.get("last_changed"),
                        }
                        self.logger.debug(
                            f"Initial state for {entity}: {entity_data.get('state')}"
                        )
                except Exception as e:
                    self.logger.warning(
                        f"Could not get initial state for {entity}: {e}"
                    )

        # Step 2: Execute the service call with retry logic
        max_retries = 3
        self.logger.debug(f"Starting POST request to: {url}")
        self.logger.debug(f"Payload: {payload}")
        self.logger.debug(f"Headers: {dict(self.headers)}")

        for attempt in range(max_retries):
            try:
                self.logger.debug(
                    f"Service call attempt {attempt + 1}/{max_retries}: Creating session..."
                )
                async with aiohttp.ClientSession(
                    connector=self._get_connector(), timeout=self.timeout
                ) as session:
                    self.logger.debug(f"Session created, making POST request to {url}")
                    async with session.post(
                        url, headers=self.headers, json=payload
                    ) as response:
                        self.logger.debug(
                            f"Service call received response: {response.status}"
                        )
                        if response.status == 200:
                            try:
                                response_data = await response.json()
                            except:
                                response_data = []
                            break  # Success, exit retry loop
                        else:
                            if attempt == max_retries - 1:  # Last attempt
                                response_text = await response.text()
                                self.logger.error(
                                    f"HA service call failed after {max_retries} attempts: {response.status} - {response_text}"
                                )
                                return ToolResult(
                                    success=False,
                                    message=f"Service call failed: {response.status} - {response_text}",
                                    data={
                                        "url": url,
                                        "payload": payload,
                                        "status": response.status,
                                    },
                                )
                            else:
                                self.logger.warning(
                                    f"Service call HTTP {response.status} on attempt {attempt + 1}, retrying..."
                                )
                                await asyncio.sleep(1)  # Brief delay before retry
                                continue

            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                if attempt == max_retries - 1:  # Last attempt
                    self.logger.error(
                        f"Service call connection failed after {max_retries} attempts: {e}"
                    )
                    return ToolResult(
                        success=False,
                        message=f"Connection to Home Assistant failed: {str(e)}",
                        data={"url": url, "payload": payload, "error": str(e)},
                    )
                else:
                    self.logger.warning(
                        f"Service call connection error on attempt {attempt + 1}: {e}, retrying..."
                    )
                    await asyncio.sleep(1 * (attempt + 1))  # Exponential backoff

        self.logger.info(f"HA service call successful: {domain}.{service}")

        # Step 3: Verify state changes if requested
        if verify_state_change and entity_list:
            await asyncio.sleep(1.5)  # Wait for state change propagation

            successful_changes = []
            failed_changes = []

            for entity in entity_list:
                try:
                    state_result = await self._get_states(entity_id=entity)
                    if state_result.success and state_result.data.get("entities"):
                        entity_data = state_result.data["entities"][0]
                        new_state = entity_data.get("state")
                        old_state = initial_states.get(entity, {}).get(
                            "state", "unknown"
                        )

                        # Check if state actually changed or is in expected state
                        state_changed = self._verify_expected_state_change(
                            domain, service, old_state, new_state, service_data
                        )

                        if state_changed:
                            successful_changes.append(
                                {
                                    "entity_id": entity,
                                    "old_state": old_state,
                                    "new_state": new_state,
                                    "friendly_name": entity_data.get(
                                        "attributes", {}
                                    ).get("friendly_name", entity),
                                }
                            )
                            self.logger.info(
                                f"Verified state change for {entity}: {old_state} → {new_state}"
                            )
                        else:
                            failed_changes.append(
                                {
                                    "entity_id": entity,
                                    "old_state": old_state,
                                    "new_state": new_state,
                                    "friendly_name": entity_data.get(
                                        "attributes", {}
                                    ).get("friendly_name", entity),
                                }
                            )
                            self.logger.warning(
                                f"No state change verified for {entity}: {old_state} → {new_state}"
                            )
                    else:
                        failed_changes.append(
                            {
                                "entity_id": entity,
                                "error": "Could not retrieve new state",
                                "friendly_name": entity,
                            }
                        )
                        self.logger.warning(
                            f"Could not retrieve new state for {entity}"
                        )

                except Exception as e:
                    failed_changes.append(
                        {"entity_id": entity, "error": str(e), "friendly_name": entity}
                    )
                    self.logger.error(f"Error verifying state change for {entity}: {e}")

            # Generate detailed response message
            total_entities = len(entity_list)
            success_count = len(successful_changes)
            failure_count = len(failed_changes)

            if success_count == total_entities:
                message = (
                    f"Successfully {service.replace('_', ' ')}d {success_count} device"
                )
                message += "s" if success_count != 1 else ""
                if successful_changes:
                    names = [change["friendly_name"] for change in successful_changes]
                    message += f": {', '.join(names)}"
            elif success_count > 0:
                message = f"Partially successful: {success_count}/{total_entities} devices responded"
                if successful_changes:
                    names = [change["friendly_name"] for change in successful_changes]
                    message += f". Working: {', '.join(names)}"
                if failed_changes:
                    failed_names = [
                        change["friendly_name"] for change in failed_changes
                    ]
                    message += f". Not responding: {', '.join(failed_names)}"
            else:
                message = f"Service call completed but no devices responded ({failure_count}/{total_entities})"
                if failed_changes:
                    failed_names = [
                        change["friendly_name"] for change in failed_changes
                    ]
                    message += f": {', '.join(failed_names)}"

            return ToolResult(
                success=success_count > 0,
                data={
                    "successful_changes": successful_changes,
                    "failed_changes": failed_changes,
                    "service_response": response_data,
                    "verification_summary": {
                        "total_entities": total_entities,
                        "successful": success_count,
                        "failed": failure_count,
                    },
                },
                message=message,
            )
        else:
            # No verification requested - just return service call success
            return ToolResult(
                success=True,
                data=response_data,
                message=f"Successfully called {domain}.{service} on {len(entity_list) if entity_list else 'all'} entities",
            )

    async def _toggle_entity(self, entity_id: str) -> ToolResult:
        """Toggle an entity."""
        domain = entity_id.split(".")[0]
        return await self._call_service(domain, "toggle", entity_id=entity_id)

    async def _get_areas(self) -> ToolResult:
        """Get all areas/rooms from Home Assistant registry."""
        url = f"{self.hass_url}/api/config/area_registry"
        
        try:
            async with aiohttp.ClientSession(
                connector=self._get_connector(), timeout=self.timeout
            ) as session:
                async with session.get(url, headers=self.headers) as response:
                    if response.status == 200:
                        areas = await response.json()
                        
                        # Process areas for easier use
                        processed_areas = []
                        for area in areas:
                            processed_areas.append({
                                "area_id": area.get("area_id"),
                                "name": area.get("name"),
                                "aliases": area.get("aliases", []),
                                "picture": area.get("picture")
                            })
                        
                        return ToolResult(
                            success=True,
                            data={"areas": processed_areas},
                            message=f"Retrieved {len(processed_areas)} areas from Home Assistant"
                        )
                    else:
                        return ToolResult(
                            success=False,
                            message=f"Failed to get areas: HTTP {response.status}"
                        )
        except Exception as e:
            self.logger.error(f"Error getting areas: {e}")
            return ToolResult(
                success=False,
                message=f"Error retrieving areas: {str(e)}"
            )

    async def _get_entities_by_area(self, area_name: str, domain: str = None) -> ToolResult:
        """Get entities in a specific area using device and entity registries."""
        try:
            # Step 1: Get area ID from area name
            areas_result = await self._get_areas()
            if not areas_result.success:
                return areas_result
            
            area_id = None
            for area in areas_result.data["areas"]:
                if (area["name"].lower() == area_name.lower() or 
                    area_name.lower() in [alias.lower() for alias in area.get("aliases", [])]):
                    area_id = area["area_id"]
                    break
            
            if not area_id:
                return ToolResult(
                    success=False,
                    message=f"Area '{area_name}' not found in Home Assistant"
                )

            # Step 2: Get device registry to find devices in the area
            device_url = f"{self.hass_url}/api/config/device_registry"
            async with aiohttp.ClientSession(
                connector=self._get_connector(), timeout=self.timeout
            ) as session:
                async with session.get(device_url, headers=self.headers) as response:
                    if response.status != 200:
                        return ToolResult(
                            success=False,
                            message=f"Failed to get device registry: HTTP {response.status}"
                        )
                    devices = await response.json()

            # Find devices in the specified area
            area_device_ids = []
            for device in devices:
                if device.get("area_id") == area_id:
                    area_device_ids.append(device.get("id"))

            # Step 3: Get entity registry to find entities for these devices
            entity_url = f"{self.hass_url}/api/config/entity_registry"
            async with aiohttp.ClientSession(
                connector=self._get_connector(), timeout=self.timeout
            ) as session:
                async with session.get(entity_url, headers=self.headers) as response:
                    if response.status != 200:
                        return ToolResult(
                            success=False,
                            message=f"Failed to get entity registry: HTTP {response.status}"
                        )
                    entities = await response.json()

            # Find entities that belong to devices in this area
            area_entity_ids = []
            for entity in entities:
                if (entity.get("device_id") in area_device_ids and 
                    not entity.get("disabled_by")):  # Only enabled entities
                    if not domain or entity.get("entity_id", "").startswith(f"{domain}."):
                        area_entity_ids.append(entity.get("entity_id"))

            # Step 4: Get current states for these entities
            if not area_entity_ids:
                return ToolResult(
                    success=True,
                    data={"entities": [], "area_name": area_name, "area_id": area_id},
                    message=f"No {domain or 'entities'} found in area '{area_name}'"
                )

            # Get states for all entities
            states_result = await self._get_states()
            if not states_result.success:
                return states_result

            # Filter states to only include our area entities
            area_entities = []
            all_entities = states_result.data.get("entities", [])
            for entity in all_entities:
                if entity.get("entity_id") in area_entity_ids:
                    enhanced_entity = self._enhance_entity_data(entity)
                    enhanced_entity["area_name"] = area_name
                    enhanced_entity["area_id"] = area_id
                    area_entities.append(enhanced_entity)

            return ToolResult(
                success=True,
                data={
                    "entities": area_entities,
                    "area_name": area_name,
                    "area_id": area_id,
                    "total_count": len(area_entities)
                },
                message=f"Found {len(area_entities)} {domain or 'entities'} in area '{area_name}'"
            )

        except Exception as e:
            self.logger.error(f"Error getting entities by area: {e}")
            return ToolResult(
                success=False,
                message=f"Error retrieving entities for area '{area_name}': {str(e)}"
            )

    async def _search_entities(self, query: str, domain: str = None, fuzzy_match: bool = True) -> ToolResult:
        """Search entities by friendly name or entity ID pattern."""
        try:
            # Get all entities
            states_result = await self._get_states(domain=domain)
            if not states_result.success:
                return states_result

            all_entities = states_result.data.get("entities", [])
            matching_entities = []
            query_lower = query.lower()

            for entity in all_entities:
                entity_id = entity.get("entity_id", "")
                friendly_name = entity.get("attributes", {}).get("friendly_name", "")
                
                # Check for matches
                match_found = False
                match_score = 0
                
                # Exact matches get highest score
                if (query_lower == entity_id.lower() or 
                    query_lower == friendly_name.lower()):
                    match_found = True
                    match_score = 100
                
                # Substring matches
                elif (query_lower in entity_id.lower() or 
                      query_lower in friendly_name.lower()):
                    match_found = True
                    match_score = 80
                
                # Fuzzy matching - check individual words
                elif fuzzy_match:
                    query_words = query_lower.split()
                    if len(query_words) > 0:  # Prevent division by zero
                        entity_words = (entity_id.lower() + " " + friendly_name.lower()).split()
                        
                        matches = sum(1 for qword in query_words 
                                     if any(qword in eword for eword in entity_words))
                        
                        if matches > 0:
                            match_found = True
                            match_score = int((matches / len(query_words)) * 60)
                
                if match_found:
                    enhanced_entity = self._enhance_entity_data(entity)
                    enhanced_entity["match_score"] = match_score
                    matching_entities.append(enhanced_entity)

            # Sort by match score (highest first)
            matching_entities.sort(key=lambda x: x.get("match_score", 0), reverse=True)

            return ToolResult(
                success=True,
                data={
                    "entities": matching_entities,
                    "query": query,
                    "domain_filter": domain,
                    "total_matches": len(matching_entities)
                },
                message=f"Found {len(matching_entities)} entities matching '{query}'"
            )

        except Exception as e:
            self.logger.error(f"Error searching entities: {e}")
            return ToolResult(
                success=False,
                message=f"Error searching entities with query '{query}': {str(e)}"
            )

    def _verify_expected_state_change(
        self,
        domain: str,
        service: str,
        old_state: str,
        new_state: str,
        service_data: Dict[str, Any] = None,
    ) -> bool:
        """Verify if the state change matches what we expected from the service call."""
        service_data = service_data or {}

        # Handle different service types
        if domain == "light":
            if service == "turn_on":
                return new_state == "on"
            elif service == "turn_off":
                return new_state == "off"
            elif service == "toggle":
                return new_state != old_state and new_state in ["on", "off"]
            elif service == "brightness" or "brightness" in service_data:
                return new_state == "on"  # Should be on if brightness was set

        elif domain == "switch":
            if service == "turn_on":
                return new_state == "on"
            elif service == "turn_off":
                return new_state == "off"
            elif service == "toggle":
                return new_state != old_state and new_state in ["on", "off"]

        elif domain == "fan":
            if service == "turn_on":
                return new_state == "on"
            elif service == "turn_off":
                return new_state == "off"
            elif service == "toggle":
                return new_state != old_state

        elif domain == "climate":
            if service == "set_temperature":
                # For climate, we just check that it's not unavailable
                return new_state != "unavailable"
            elif service in ["turn_on", "turn_off"]:
                return new_state != "unavailable"

        # Default: any state change or maintained expected state is good
        # If we can't determine expected behavior, assume success if entity is available
        return new_state != "unavailable"

    def _enhance_entity_data(self, entity: Dict[str, Any]) -> Dict[str, Any]:
        """Enhance entity data with computed properties and better organization."""
        if not isinstance(entity, dict):
            return entity

        enhanced = entity.copy()
        attributes = enhanced.get("attributes", {})

        # Add computed properties
        enhanced["domain"] = enhanced.get("entity_id", "").split(".")[0]
        enhanced["name"] = attributes.get(
            "friendly_name", enhanced.get("entity_id", "").split(".")[-1]
        )
        enhanced["is_available"] = enhanced.get("state") != "unavailable"

        # Domain-specific enhancements
        domain = enhanced["domain"]

        if domain == "light":
            enhanced["is_on"] = enhanced.get("state") == "on"
            enhanced["is_dimmable"] = "brightness" in attributes
            enhanced["brightness_percent"] = None
            if enhanced["is_dimmable"] and "brightness" in attributes:
                brightness = attributes.get("brightness", 0)
                if brightness is not None and brightness != 0:
                    enhanced["brightness_percent"] = round((brightness / 255) * 100, 1)
                else:
                    enhanced["brightness_percent"] = 0
            enhanced["color_capable"] = any(
                attr in attributes for attr in ["rgb_color", "hs_color", "color_temp"]
            )

        elif domain == "climate":
            enhanced["current_temperature"] = attributes.get("current_temperature")
            enhanced["target_temperature"] = attributes.get("temperature")
            enhanced["hvac_mode"] = attributes.get("hvac_mode")
            enhanced["hvac_modes"] = attributes.get("hvac_modes", [])

        elif domain == "media_player":
            enhanced["is_playing"] = enhanced.get("state") == "playing"
            enhanced["volume_level"] = attributes.get("volume_level")
            enhanced["media_title"] = attributes.get("media_title")
            enhanced["media_artist"] = attributes.get("media_artist")

        elif domain == "sensor":
            enhanced["unit_of_measurement"] = attributes.get("unit_of_measurement")
            enhanced["device_class"] = attributes.get("device_class")

        elif domain == "switch":
            enhanced["is_on"] = enhanced.get("state") == "on"

        # Add room/area information if available
        enhanced["area_name"] = attributes.get("area_name")
        enhanced["device_class"] = attributes.get("device_class")

        return enhanced

    async def close(self):
        """Clean up HTTP connections"""
        if self.connector and not self.connector.closed:
            await self.connector.close()

    def __del__(self):
        """Cleanup on deletion"""
        if hasattr(self, "connector") and self.connector and not self.connector.closed:
            # Note: This is not ideal for async cleanup, but provides a fallback
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self.connector.close())
            except RuntimeError:
                pass  # No running loop, connector will be cleaned up by GC
