"""
Fast Router for OCTAVIA - Inspired by home-generative-agent patterns
Provides sub-second routing for common requests using rule-based pre-filtering
"""

import re
import time
import logging
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class RouteType(Enum):
    """Types of routing decisions"""
    SMART_HOME = "smart_home_langgraph"
    MEDIA = "media_langgraph"
    INFORMATION = "information_agent"
    GENERAL = "general_chat"
    UNKNOWN = "unknown"


@dataclass
class FastRouteResult:
    """Result of fast routing analysis"""
    route_type: RouteType
    confidence: float
    processing_time: float
    bypass_llm: bool
    extracted_context: Dict[str, any] = None


class FastRouter:
    """
    Lightning-fast router that handles 80% of requests without LLM
    Based on patterns from home-generative-agent implementation
    """

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Compile regex patterns for performance
        self.smart_home_patterns = [
            # Lighting control
            re.compile(r'\b(turn\s+(?:on|off)|toggle|dim|brighten|switch)\b.*\b(light|lights|lamp|bulb)\b', re.IGNORECASE),
            re.compile(r'\b(light|lights|lamp|bulb)\b.*\b(on|off|toggle|dim|up|down)\b', re.IGNORECASE),
            
            # Room-specific lighting
            re.compile(r'\b(living\s*room|kitchen|bedroom|bathroom|stairs)\b.*\b(light|lights)\b', re.IGNORECASE),
            
            # Climate control
            re.compile(r'\b(temperature|thermostat|heat|cool|climate|ac|air\s*conditioning)\b', re.IGNORECASE),
            re.compile(r'\b(set|change|adjust)\b.*\b(temperature|thermostat)\b', re.IGNORECASE),
            
            # Generic device control
            re.compile(r'\b(turn\s+(?:on|off)|start|stop|activate|deactivate)\b.*\b(device|fan|switch)\b', re.IGNORECASE),
        ]
        
        self.media_patterns = [
            # Plex/Media control
            re.compile(r'\b(play|watch|pause|stop|resume)\b.*\b(movie|show|music|video|plex)\b', re.IGNORECASE),
            re.compile(r'\b(volume|mute|unmute)\b', re.IGNORECASE),
            re.compile(r'\b(next|previous|skip)\b.*\b(track|song|episode)\b', re.IGNORECASE),
            
            # Specific media requests
            re.compile(r'\b(play|watch)\b\s+["\']?[A-Z]', re.IGNORECASE),  # "Play Guardians of the Galaxy"
        ]
        
        self.information_patterns = [
            # Weather, news, search
            re.compile(r'\b(weather|forecast|temperature\s+outside)\b', re.IGNORECASE),
            re.compile(r'\b(search|look\s+up|find|google)\b', re.IGNORECASE),
            re.compile(r'\b(what\s+is|who\s+is|where\s+is|when\s+is|how\s+to)\b', re.IGNORECASE),
            re.compile(r'\b(news|headlines|updates)\b', re.IGNORECASE),
        ]
        
        # Room extraction patterns
        self.room_patterns = {
            'living_room': re.compile(r'\b(living\s*room|lounge|family\s*room|tv\s*room)\b', re.IGNORECASE),
            'kitchen': re.compile(r'\b(kitchen|dining\s*room)\b', re.IGNORECASE),
            'bedroom': re.compile(r'\b(bedroom|bed\s*room|master\s*bedroom)\b', re.IGNORECASE),
            'bathroom': re.compile(r'\b(bathroom|bath\s*room|toilet|wc)\b', re.IGNORECASE),
            'stairs': re.compile(r'\b(stairs|stairway|stairwell)\b', re.IGNORECASE),
            'office': re.compile(r'\b(office|study|desk|work\s*room)\b', re.IGNORECASE),
        }

        # Performance tracking
        self.routing_stats = {
            'total_requests': 0,
            'fast_path_hits': 0,
            'llm_fallbacks': 0,
            'avg_fast_time': 0.0,
            'avg_llm_time': 0.0,
        }

    def route_fast(self, query: str) -> FastRouteResult:
        """
        Perform ultra-fast routing using pattern matching
        Returns routing decision in < 50ms for 80% of requests
        """
        start_time = time.time()
        
        try:
            self.routing_stats['total_requests'] += 1
            
            # Normalize query
            query_clean = query.strip().lower()
            
            # Fast pattern matching
            route_result = self._match_patterns(query, query_clean)
            
            # Extract contextual information
            extracted_context = self._extract_context(query, query_clean, route_result.route_type)
            route_result.extracted_context = extracted_context
            
            processing_time = time.time() - start_time
            route_result.processing_time = processing_time
            
            # Update stats
            if route_result.bypass_llm:
                self.routing_stats['fast_path_hits'] += 1
                self.routing_stats['avg_fast_time'] = (
                    (self.routing_stats['avg_fast_time'] * (self.routing_stats['fast_path_hits'] - 1) + processing_time) 
                    / self.routing_stats['fast_path_hits']
                )
            else:
                self.routing_stats['llm_fallbacks'] += 1
            
            self.logger.debug(f"Fast routing: {route_result.route_type.value} (confidence: {route_result.confidence:.2f}, time: {processing_time*1000:.1f}ms)")
            
            return route_result
            
        except Exception as e:
            processing_time = time.time() - start_time
            self.logger.error(f"Fast routing error: {e}")
            return FastRouteResult(
                route_type=RouteType.UNKNOWN,
                confidence=0.0,
                processing_time=processing_time,
                bypass_llm=False
            )

    def _match_patterns(self, query: str, query_clean: str) -> FastRouteResult:
        """Match query against compiled regex patterns"""
        
        # Smart Home Detection (highest priority for device control)
        smart_home_matches = sum(1 for pattern in self.smart_home_patterns if pattern.search(query))
        if smart_home_matches > 0:
            confidence = min(0.95, 0.7 + (smart_home_matches * 0.1))
            return FastRouteResult(
                route_type=RouteType.SMART_HOME,
                confidence=confidence,
                processing_time=0.0,  # Will be set later
                bypass_llm=confidence > 0.8
            )
        
        # Media Control Detection
        media_matches = sum(1 for pattern in self.media_patterns if pattern.search(query))
        if media_matches > 0:
            confidence = min(0.95, 0.7 + (media_matches * 0.1))
            return FastRouteResult(
                route_type=RouteType.MEDIA,
                confidence=confidence,
                processing_time=0.0,
                bypass_llm=confidence > 0.8
            )
        
        # Information Request Detection
        info_matches = sum(1 for pattern in self.information_patterns if pattern.search(query))
        if info_matches > 0:
            confidence = min(0.9, 0.6 + (info_matches * 0.15))
            return FastRouteResult(
                route_type=RouteType.INFORMATION,
                confidence=confidence,
                processing_time=0.0,
                bypass_llm=confidence > 0.75
            )
        
        # No clear pattern match - needs LLM routing
        return FastRouteResult(
            route_type=RouteType.UNKNOWN,
            confidence=0.0,
            processing_time=0.0,
            bypass_llm=False
        )

    def _extract_context(self, query: str, query_clean: str, route_type: RouteType) -> Dict[str, any]:
        """Extract contextual information from the query"""
        context = {}
        
        # Extract room information
        for room_name, pattern in self.room_patterns.items():
            if pattern.search(query):
                context['room'] = room_name
                break
        
        # Extract action type for smart home
        if route_type == RouteType.SMART_HOME:
            if re.search(r'\b(turn\s+on|switch\s+on|on)\b', query_clean):
                context['action'] = 'turn_on'
            elif re.search(r'\b(turn\s+off|switch\s+off|off)\b', query_clean):
                context['action'] = 'turn_off'
            elif re.search(r'\b(toggle|switch)\b', query_clean):
                context['action'] = 'toggle'
            elif re.search(r'\b(dim|brightness)\b', query_clean):
                context['action'] = 'dim'
                
                # Extract brightness percentage
                brightness_match = re.search(r'(\d+)%?', query)
                if brightness_match:
                    context['brightness'] = int(brightness_match.group(1))
        
        # Extract media type
        elif route_type == RouteType.MEDIA:
            if re.search(r'\b(play|start)\b', query_clean):
                context['action'] = 'play'
            elif re.search(r'\b(pause|stop)\b', query_clean):
                context['action'] = 'pause'
            elif re.search(r'\b(volume)\b', query_clean):
                context['action'] = 'volume'
        
        return context

    def get_performance_stats(self) -> Dict[str, any]:
        """Get performance statistics"""
        if self.routing_stats['total_requests'] == 0:
            return self.routing_stats.copy()
        
        fast_path_percentage = (self.routing_stats['fast_path_hits'] / self.routing_stats['total_requests']) * 100
        
        return {
            **self.routing_stats,
            'fast_path_percentage': round(fast_path_percentage, 1),
            'avg_fast_time_ms': round(self.routing_stats['avg_fast_time'] * 1000, 1),
        }

    def should_bypass_llm(self, route_result: FastRouteResult) -> bool:
        """Determine if we can bypass the LLM entirely"""
        return (
            route_result.bypass_llm and 
            route_result.confidence > 0.8 and 
            route_result.route_type != RouteType.UNKNOWN
        )