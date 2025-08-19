"""
Recent Memory Store for OCTAVIA
In-memory circular buffer for working memory (recent interactions)
"""

import logging
from collections import deque
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any
import threading

from ..schemas.memory_schemas import MemoryInteraction, MemoryLevel
from ..config.memory_config import get_memory_config

logger = logging.getLogger(__name__)


class RecentMemoryStore:
    """
    In-memory store for recent interactions (working memory)
    Uses circular buffer for efficient memory management
    """
    
    def __init__(self, max_size: Optional[int] = None):
        self.config = get_memory_config()
        self.max_size = max_size or self.config.recent_memory_limit
        
        # Thread-safe circular buffer
        self._buffer = deque(maxlen=self.max_size)
        self._lock = threading.RLock()
        
        # Statistics
        self.stats = {
            "total_stored": 0,
            "total_retrieved": 0,
            "buffer_overflows": 0,
            "last_access": datetime.utcnow()
        }
        
        logger.debug(f"Initialized RecentMemoryStore with max_size={self.max_size}")
    
    def store_interaction(self, interaction: MemoryInteraction) -> bool:
        """Store interaction in recent memory buffer"""
        try:
            with self._lock:
                # Check if buffer is full (will cause overflow)
                if len(self._buffer) == self.max_size:
                    self.stats["buffer_overflows"] += 1
                    logger.debug("Recent memory buffer overflow - oldest interaction will be removed")
                
                # Add to buffer (automatically removes oldest if full)
                self._buffer.append(interaction)
                self.stats["total_stored"] += 1
                
                logger.debug(f"Stored interaction in recent memory: {interaction.interaction_id}")
                return True
                
        except Exception as e:
            logger.error(f"Failed to store interaction in recent memory: {e}")
            return False
    
    def get_recent_interactions(
        self,
        user_id: str,
        session_id: Optional[str] = None,
        limit: Optional[int] = None
    ) -> List[MemoryInteraction]:
        """Get recent interactions for user/session"""
        try:
            with self._lock:
                self.stats["total_retrieved"] += 1
                self.stats["last_access"] = datetime.utcnow()
                
                # Filter by user_id and optionally session_id
                filtered_interactions = []
                for interaction in self._buffer:
                    if interaction.user_id == user_id:
                        if session_id is None or interaction.session_id == session_id:
                            filtered_interactions.append(interaction)
                
                # Apply limit if specified
                if limit:
                    filtered_interactions = filtered_interactions[-limit:]
                
                logger.debug(f"Retrieved {len(filtered_interactions)} recent interactions for user {user_id}")
                return filtered_interactions
                
        except Exception as e:
            logger.error(f"Failed to get recent interactions: {e}")
            return []
    
    def get_interactions_since(
        self,
        user_id: str,
        since: datetime,
        session_id: Optional[str] = None
    ) -> List[MemoryInteraction]:
        """Get interactions since a specific timestamp"""
        try:
            with self._lock:
                filtered_interactions = []
                for interaction in self._buffer:
                    if (interaction.user_id == user_id and 
                        interaction.timestamp >= since):
                        if session_id is None or interaction.session_id == session_id:
                            filtered_interactions.append(interaction)
                
                return filtered_interactions
                
        except Exception as e:
            logger.error(f"Failed to get interactions since timestamp: {e}")
            return []
    
    def search_recent_interactions(
        self,
        user_id: str,
        query: str,
        limit: int = 5
    ) -> List[MemoryInteraction]:
        """Search recent interactions by content"""
        try:
            with self._lock:
                query_lower = query.lower()
                matching_interactions = []
                
                for interaction in self._buffer:
                    if interaction.user_id == user_id:
                        # Search in user input and AI response
                        if (query_lower in interaction.user_input.lower() or 
                            query_lower in interaction.ai_response.lower()):
                            matching_interactions.append(interaction)
                
                # Return most recent matches first
                matching_interactions.reverse()
                return matching_interactions[:limit]
                
        except Exception as e:
            logger.error(f"Failed to search recent interactions: {e}")
            return []
    
    def get_conversation_context(
        self,
        user_id: str,
        session_id: Optional[str] = None,
        max_tokens: int = 1000
    ) -> str:
        """Get formatted conversation context within token limit"""
        try:
            interactions = self.get_recent_interactions(user_id, session_id)
            if not interactions:
                return ""
            
            context_parts = []
            current_tokens = 0
            
            # Add interactions from most recent, working backwards
            for interaction in reversed(interactions):
                # Rough token estimation (4 chars per token)
                interaction_text = f"User: {interaction.user_input}\nAssistant: {interaction.ai_response}\n"
                interaction_tokens = len(interaction_text) // 4
                
                if current_tokens + interaction_tokens > max_tokens:
                    break
                
                context_parts.insert(0, interaction_text)
                current_tokens += interaction_tokens
            
            return "\n".join(context_parts)
            
        except Exception as e:
            logger.error(f"Failed to get conversation context: {e}")
            return ""
    
    def clear_session(self, user_id: str, session_id: str):
        """Clear all interactions for a specific session"""
        try:
            with self._lock:
                # Filter out interactions for this session
                filtered_buffer = deque()
                removed_count = 0
                
                for interaction in self._buffer:
                    if (interaction.user_id == user_id and 
                        interaction.session_id == session_id):
                        removed_count += 1
                    else:
                        filtered_buffer.append(interaction)
                
                self._buffer = filtered_buffer
                logger.debug(f"Cleared {removed_count} interactions for session {session_id}")
                
        except Exception as e:
            logger.error(f"Failed to clear session: {e}")
    
    def clear_user(self, user_id: str):
        """Clear all interactions for a user"""
        try:
            with self._lock:
                # Filter out interactions for this user
                filtered_buffer = deque()
                removed_count = 0
                
                for interaction in self._buffer:
                    if interaction.user_id == user_id:
                        removed_count += 1
                    else:
                        filtered_buffer.append(interaction)
                
                self._buffer = filtered_buffer
                logger.debug(f"Cleared {removed_count} interactions for user {user_id}")
                
        except Exception as e:
            logger.error(f"Failed to clear user: {e}")
    
    def clear_all(self):
        """Clear all interactions from recent memory"""
        try:
            with self._lock:
                removed_count = len(self._buffer)
                self._buffer.clear()
                logger.debug(f"Cleared all {removed_count} interactions from recent memory")
                
        except Exception as e:
            logger.error(f"Failed to clear all interactions: {e}")
    
    def get_buffer_status(self) -> Dict[str, Any]:
        """Get status information about the recent memory buffer"""
        with self._lock:
            return {
                "current_size": len(self._buffer),
                "max_size": self.max_size,
                "utilization": len(self._buffer) / self.max_size,
                "statistics": self.stats.copy(),
                "oldest_interaction": (
                    self._buffer[0].timestamp.isoformat() 
                    if self._buffer else None
                ),
                "newest_interaction": (
                    self._buffer[-1].timestamp.isoformat() 
                    if self._buffer else None
                )
            }
    
    def optimize_buffer(self):
        """Optimize buffer by removing very old interactions"""
        try:
            with self._lock:
                # Remove interactions older than 1 hour from recent memory
                cutoff_time = datetime.utcnow() - timedelta(hours=1)
                
                filtered_buffer = deque()
                removed_count = 0
                
                for interaction in self._buffer:
                    if interaction.timestamp >= cutoff_time:
                        filtered_buffer.append(interaction)
                    else:
                        removed_count += 1
                
                self._buffer = filtered_buffer
                
                if removed_count > 0:
                    logger.debug(f"Optimized buffer: removed {removed_count} old interactions")
                
        except Exception as e:
            logger.error(f"Failed to optimize buffer: {e}")
    
    def get_user_sessions(self, user_id: str) -> List[str]:
        """Get list of active sessions for a user"""
        try:
            with self._lock:
                sessions = set()
                for interaction in self._buffer:
                    if (interaction.user_id == user_id and 
                        interaction.session_id):
                        sessions.add(interaction.session_id)
                
                return list(sessions)
                
        except Exception as e:
            logger.error(f"Failed to get user sessions: {e}")
            return []