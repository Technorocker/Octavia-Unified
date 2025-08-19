"""
Conversation Store for OCTAVIA
MongoDB-backed persistent conversation storage and management
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import asyncio

from ..schemas.memory_schemas import MemoryInteraction, ConversationThread
from ..connectors.mongodb_connector import MongoDBConnector
from ..config.memory_config import get_memory_config

logger = logging.getLogger(__name__)


class ConversationStoreError(Exception):
    """Conversation store specific errors"""
    pass


class ConversationStore:
    """
    MongoDB-backed store for persistent conversation storage
    Manages conversation threads and long-term interaction history
    """
    
    def __init__(self, mongodb_connector: Optional[MongoDBConnector] = None):
        self.config = get_memory_config()
        self.mongodb = mongodb_connector
        self._mongodb_owned = mongodb_connector is None
        
        # Conversation cache for performance  
        self._thread_cache: Dict[str, ConversationThread] = {}
        self._cache_max_size = 100
        
        logger.debug("Initialized ConversationStore")
    
    async def initialize(self) -> bool:
        """Initialize the conversation store"""
        try:
            # Create MongoDB connector if not provided
            if self.mongodb is None:
                self.mongodb = MongoDBConnector()
                
            # Connect to MongoDB if not already connected
            if not self.mongodb.is_connected:
                await self.mongodb.connect()
                
            logger.info("ConversationStore initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize ConversationStore: {e}")
            raise ConversationStoreError(f"Initialization failed: {e}")
    
    async def shutdown(self):
        """Shutdown the conversation store"""
        if self._mongodb_owned and self.mongodb:
            await self.mongodb.disconnect()
        logger.debug("ConversationStore shutdown complete")
    
    # Conversation Thread Management
    
    async def create_conversation_thread(
        self,
        user_id: str,
        session_id: Optional[str] = None,
        initial_summary: str = ""
    ) -> ConversationThread:
        """Create a new conversation thread"""
        try:
            thread = ConversationThread(
                user_id=user_id,
                session_id=session_id or f"session_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}",
                summary=initial_summary
            )
            
            # Cache the thread
            self._thread_cache[thread.thread_id] = thread
            self._manage_cache_size()
            
            logger.debug(f"Created conversation thread: {thread.thread_id}")
            return thread
            
        except Exception as e:
            logger.error(f"Failed to create conversation thread: {e}")
            raise
    
    async def get_conversation_thread(
        self,
        thread_id: str
    ) -> Optional[ConversationThread]:
        """Get conversation thread by ID"""
        try:
            # Check cache first
            if thread_id in self._thread_cache:
                return self._thread_cache[thread_id]
            
            # Load from MongoDB (would need to implement thread storage)
            # For now, return None if not in cache
            logger.debug(f"Thread {thread_id} not found in cache")
            return None
            
        except Exception as e:
            logger.error(f"Failed to get conversation thread: {e}")
            return None
    
    async def get_active_thread_for_session(
        self,
        user_id: str,
        session_id: str
    ) -> Optional[ConversationThread]:
        """Get active conversation thread for a session"""
        try:
            # Search cache for matching session
            for thread in self._thread_cache.values():
                if (thread.user_id == user_id and 
                    thread.session_id == session_id):
                    return thread
            
            # If not in cache, this would query MongoDB
            # For now, create a new thread
            logger.debug(f"No active thread found for session {session_id}, creating new one")
            return await self.create_conversation_thread(user_id, session_id)
            
        except Exception as e:
            logger.error(f"Failed to get active thread for session: {e}")
            return None
    
    # Interaction Storage
    
    async def store_interaction(
        self,
        interaction: MemoryInteraction,
        thread_id: Optional[str] = None
    ) -> bool:
        """Store interaction in MongoDB and update conversation thread"""
        try:
            # Store in MongoDB
            success = await self.mongodb.store_interaction(interaction)
            if not success:
                return False
            
            # Update conversation thread if specified
            if thread_id and thread_id in self._thread_cache:
                thread = self._thread_cache[thread_id]
                thread.interactions.append(interaction)
                thread.total_interactions += 1
                thread.last_activity = interaction.timestamp
                
                # Update metrics
                if thread.total_interactions > 0:
                    total_response_time = sum(i.response_time for i in thread.interactions)
                    thread.avg_response_time = total_response_time / thread.total_interactions
                
                # Update satisfaction if available
                satisfactions = [i.user_satisfaction for i in thread.interactions if i.user_satisfaction is not None]
                if satisfactions:
                    thread.user_satisfaction_avg = sum(satisfactions) / len(satisfactions)
            
            # Update session activity
            if interaction.session_id:
                await self.mongodb.update_session_activity(interaction.session_id)
            
            logger.debug(f"Stored interaction: {interaction.interaction_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to store interaction: {e}")
            return False
    
    async def get_conversation_history(
        self,
        user_id: str,
        session_id: Optional[str] = None,
        limit: int = 50,
        since: Optional[datetime] = None
    ) -> List[MemoryInteraction]:
        """Get conversation history for user/session"""
        try:
            # For recent interactions, check if we have them in thread cache
            if session_id:
                thread = await self.get_active_thread_for_session(user_id, session_id)
                if thread and thread.interactions:
                    # Filter by time if specified
                    if since:
                        filtered_interactions = [
                            i for i in thread.interactions 
                            if i.timestamp >= since
                        ]
                    else:
                        filtered_interactions = thread.interactions
                    
                    # Apply limit
                    return filtered_interactions[-limit:]
            
            # Fall back to MongoDB query
            interactions = await self.mongodb.get_recent_interactions(
                user_id=user_id,
                session_id=session_id,
                limit=limit
            )
            
            # Filter by time if specified
            if since:
                interactions = [i for i in interactions if i.timestamp >= since]
            
            return interactions
            
        except Exception as e:
            logger.error(f"Failed to get conversation history: {e}")
            return []
    
    async def search_conversations(
        self,
        user_id: str,
        query: str,
        limit: int = 10,
        session_id: Optional[str] = None
    ) -> List[MemoryInteraction]:
        """Search conversation history"""
        try:
            # Search in MongoDB
            interactions = await self.mongodb.search_interactions(
                user_id=user_id,
                query=query,
                limit=limit
            )
            
            # Filter by session if specified
            if session_id:
                interactions = [i for i in interactions if i.session_id == session_id]
                interactions = interactions[:limit]
            
            return interactions
            
        except Exception as e:
            logger.error(f"Failed to search conversations: {e}")
            return []
    
    # Summary and Context Management
    
    async def update_thread_summary(
        self,
        thread_id: str,
        summary: str,
        topic_tags: Optional[List[str]] = None
    ) -> bool:
        """Update conversation thread summary and topics"""
        try:
            if thread_id in self._thread_cache:
                thread = self._thread_cache[thread_id]
                thread.summary = summary
                
                if topic_tags:
                    thread.topic_tags = topic_tags
                
                logger.debug(f"Updated thread summary: {thread_id}")
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Failed to update thread summary: {e}")
            return False
    
    async def generate_conversation_summary(
        self,
        user_id: str,
        session_id: str,
        max_interactions: int = 10
    ) -> str:
        """Generate a summary of recent conversation"""
        try:
            interactions = await self.get_conversation_history(
                user_id=user_id,
                session_id=session_id,
                limit=max_interactions
            )
            
            if not interactions:
                return "No recent conversation"
            
            # Simple summary generation (could be enhanced with AI)
            topics = set()
            for interaction in interactions:
                # Extract potential topics from user input
                words = interaction.user_input.lower().split()
                # Simple topic extraction - could be improved
                topics.update([word for word in words if len(word) > 4])
            
            topic_list = list(topics)[:5]  # Top 5 topics
            summary = f"Recent conversation covering: {', '.join(topic_list)}"
            
            return summary
            
        except Exception as e:
            logger.error(f"Failed to generate conversation summary: {e}")
            return "Error generating summary"
    
    # Session Management
    
    async def get_session_context(
        self,
        user_id: str,
        session_id: str
    ) -> Dict[str, Any]:
        """Get comprehensive session context"""
        try:
            # Get session info from MongoDB
            session_info = await self.mongodb.get_session_info(session_id)
            
            # Get conversation thread
            thread = await self.get_active_thread_for_session(user_id, session_id)
            
            # Get recent interactions
            recent_interactions = await self.get_conversation_history(
                user_id=user_id,
                session_id=session_id,
                limit=5
            )
            
            context = {
                "session_id": session_id,
                "user_id": user_id,
                "session_info": session_info,
                "thread_summary": thread.summary if thread else "",
                "topic_tags": thread.topic_tags if thread else [],
                "recent_interactions": len(recent_interactions),
                "last_activity": (
                    recent_interactions[-1].timestamp.isoformat() 
                    if recent_interactions else None
                ),
                "total_interactions": thread.total_interactions if thread else 0
            }
            
            return context
            
        except Exception as e:
            logger.error(f"Failed to get session context: {e}")
            return {}
    
    # Cleanup and Maintenance
    
    async def cleanup_old_conversations(self, days: int = 30) -> int:
        """Clean up old conversation data"""
        try:
            # Clean up MongoDB interactions
            deleted_count = await self.mongodb.cleanup_old_interactions(days)
            
            # Clean up thread cache
            cutoff_time = datetime.utcnow() - timedelta(days=1)  # Keep threads for 1 day
            threads_to_remove = []
            
            for thread_id, thread in self._thread_cache.items():
                if thread.last_activity < cutoff_time:
                    threads_to_remove.append(thread_id)
            
            for thread_id in threads_to_remove:
                del self._thread_cache[thread_id]
            
            logger.info(f"Cleaned up {deleted_count} old interactions and {len(threads_to_remove)} cached threads")
            return deleted_count
            
        except Exception as e:
            logger.error(f"Failed to cleanup old conversations: {e}")
            return 0
    
    def _manage_cache_size(self):
        """Manage conversation thread cache size"""
        if len(self._thread_cache) > self._cache_max_size:
            # Remove oldest threads (by last activity)
            sorted_threads = sorted(
                self._thread_cache.items(),
                key=lambda x: x[1].last_activity
            )
            
            # Remove oldest 20% of threads
            remove_count = len(sorted_threads) - int(self._cache_max_size * 0.8)
            for i in range(remove_count):
                thread_id, _ = sorted_threads[i]
                del self._thread_cache[thread_id]
    
    def get_store_status(self) -> Dict[str, Any]:
        """Get conversation store status"""
        return {
            "cache_size": len(self._thread_cache),
            "cache_max_size": self._cache_max_size,
            "mongodb_connected": self.mongodb.is_connected if self.mongodb else False,
            "active_threads": len(self._thread_cache)
        }