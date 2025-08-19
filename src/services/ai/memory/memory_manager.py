"""
Memory Manager for OCTAVIA
Central orchestrator for the multi-layered memory system
"""

import asyncio
import logging
import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Union
import time

from .schemas.memory_schemas import (
    MemoryInteraction, MemoryContext, RAGResult, UserProfile, 
    InteractionType, MemoryLevel
)
from .stores.recent_memory import RecentMemoryStore
from .stores.conversation_store import ConversationStore
from .stores.learning_store import LearningStore
from .rag.embedding_service import EmbeddingService
from .rag.retrieval_engine import RetrievalEngine
from .rag.context_builder import ContextBuilder
from .connectors.mongodb_connector import MongoDBConnector
from .connectors.qdrant_connector import QdrantConnector
from .config.memory_config import get_memory_config

logger = logging.getLogger(__name__)


class MemoryManagerError(Exception):
    """Memory manager specific errors"""
    pass


class MemoryManager:
    """
    Central memory management system for OCTAVIA
    Orchestrates recent memory, conversation storage, learning, and RAG
    """
    
    def __init__(self):
        self.config = get_memory_config()
        
        # Core stores
        self.recent_memory: Optional[RecentMemoryStore] = None
        self.conversation_store: Optional[ConversationStore] = None
        self.learning_store: Optional[LearningStore] = None
        
        # RAG pipeline
        self.embedding_service: Optional[EmbeddingService] = None
        self.retrieval_engine: Optional[RetrievalEngine] = None
        self.context_builder: Optional[ContextBuilder] = None
        
        # Database connectors
        self.mongodb: Optional[MongoDBConnector] = None
        self.qdrant: Optional[QdrantConnector] = None
        
        # State management
        self.is_initialized = False
        self.active_sessions: Dict[str, str] = {}  # session_id -> user_id
        
        # Performance tracking
        self.stats = {
            "total_interactions_stored": 0,
            "total_contexts_built": 0,
            "total_searches_performed": 0,
            "avg_context_build_time": 0.0,
            "avg_search_time": 0.0,
            "memory_efficiency": 0.0,
            "last_activity": datetime.utcnow()
        }
        
        logger.info("MemoryManager initialized")
    
    async def initialize(self) -> bool:
        """Initialize the complete memory system"""
        try:
            logger.info("Initializing OCTAVIA Memory System...")
            
            # Initialize database connectors
            await self._initialize_database_connections()
            
            # Initialize stores
            await self._initialize_memory_stores()
            
            # Initialize RAG pipeline
            await self._initialize_rag_pipeline()
            
            # Validate system health
            await self._validate_system_health()
            
            self.is_initialized = True
            logger.info("Memory system initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Memory system initialization failed: {e}")
            raise MemoryManagerError(f"Initialization failed: {e}")
    
    async def _initialize_database_connections(self):
        """Initialize MongoDB and Qdrant connections"""
        # MongoDB
        self.mongodb = MongoDBConnector()
        await self.mongodb.connect()
        
        # Qdrant
        self.qdrant = QdrantConnector()
        await self.qdrant.connect()
        
        logger.debug("Database connections established")
    
    async def _initialize_memory_stores(self):
        """Initialize all memory stores"""
        # Recent memory (in-memory store)
        self.recent_memory = RecentMemoryStore()
        
        # Conversation store (MongoDB-backed)
        self.conversation_store = ConversationStore(self.mongodb)
        await self.conversation_store.initialize()
        
        # Learning store (MongoDB-backed)
        self.learning_store = LearningStore(self.mongodb)
        await self.learning_store.initialize()
        
        logger.debug("Memory stores initialized")
    
    async def _initialize_rag_pipeline(self):
        """Initialize RAG pipeline components"""
        # Embedding service
        self.embedding_service = EmbeddingService()
        await self.embedding_service.initialize()
        
        # Retrieval engine
        self.retrieval_engine = RetrievalEngine(
            mongodb_connector=self.mongodb,
            qdrant_connector=self.qdrant,
            embedding_service=self.embedding_service
        )
        await self.retrieval_engine.initialize()
        
        # Context builder
        self.context_builder = ContextBuilder()
        
        logger.debug("RAG pipeline initialized")
    
    async def _validate_system_health(self):
        """Validate that all components are working"""
        # Test database connections
        mongodb_status = await self.mongodb.get_connection_status()
        if not mongodb_status.get("connected"):
            raise MemoryManagerError("MongoDB connection failed")
        
        qdrant_status = self.qdrant.get_connection_status()
        if not qdrant_status.get("connected"):
            raise MemoryManagerError("Qdrant connection failed")
        
        # Test embedding service
        embedding_health = await self.embedding_service.health_check()
        if embedding_health.get("status") != "healthy":
            raise MemoryManagerError("Embedding service unhealthy")
        
        logger.debug("System health validation passed")
    
    # Main Memory Operations
    
    async def store_interaction(
        self,
        user_input: str,
        ai_response: str,
        user_id: str = None,
        session_id: str = None,
        interaction_type: InteractionType = InteractionType.QUERY,
        response_time: float = 0.0,
        model_used: str = "",
        confidence_score: float = 0.0,
        context_used: List[str] = None
    ) -> str:
        """
        Store a complete interaction in the memory system
        
        Returns:
            interaction_id: Unique identifier for the stored interaction
        """
        try:
            # Use default user if none provided
            user_id = user_id or self.config.default_user_id
            
            # Generate session if none provided
            if not session_id:
                session_id = await self._get_or_create_session(user_id)
            
            # Create interaction object
            interaction = MemoryInteraction(
                user_id=user_id,
                session_id=session_id,
                user_input=user_input,
                ai_response=ai_response,
                interaction_type=interaction_type,
                response_time=response_time,
                model_used=model_used,
                confidence_score=confidence_score,
                context_used=context_used or []
            )
            
            # Store in recent memory (immediate)
            self.recent_memory.store_interaction(interaction)
            
            # Store in conversation store (persistent)
            await self.conversation_store.store_interaction(interaction)
            
            # Generate and store vector embedding (async)
            asyncio.create_task(self._store_interaction_vector(interaction))
            
            # Update statistics
            self.stats["total_interactions_stored"] += 1
            self.stats["last_activity"] = datetime.utcnow()
            
            logger.debug(f"Stored interaction: {interaction.interaction_id}")
            return interaction.interaction_id
            
        except Exception as e:
            logger.error(f"Failed to store interaction: {e}")
            raise MemoryManagerError(f"Failed to store interaction: {e}")
    
    async def _store_interaction_vector(self, interaction: MemoryInteraction):
        """Store interaction vector in Qdrant (async)"""
        try:
            # Generate embedding
            embedding = await self.embedding_service.embed_conversation_interaction(
                user_input=interaction.user_input,
                ai_response=interaction.ai_response
            )
            
            # Store vector
            vector_id = f"interaction_{interaction.interaction_id}"
            content = f"User: {interaction.user_input}\nAssistant: {interaction.ai_response}"
            
            self.qdrant.store_conversation_vector(
                vector_id=vector_id,
                embedding=embedding,
                interaction_id=interaction.interaction_id,
                user_id=interaction.user_id,
                session_id=interaction.session_id,
                content=content,
                timestamp=interaction.timestamp
            )
            
            # Update interaction with vector ID
            interaction.vector_id = vector_id
            
        except Exception as e:
            logger.error(f"Failed to store interaction vector: {e}")
    
    async def get_context(
        self,
        query: str,
        user_id: str = None,
        session_id: str = None,
        max_tokens: int = None,
        include_rag: bool = True,
        search_strategy: str = "hybrid"
    ) -> MemoryContext:
        """
        Get comprehensive memory context for AI processing
        
        Args:
            query: Current user query
            user_id: User identifier
            session_id: Session identifier
            max_tokens: Maximum context tokens
            include_rag: Whether to include RAG results
            search_strategy: RAG search strategy ("semantic", "keyword", "hybrid")
        """
        start_time = time.time()
        
        try:
            user_id = user_id or self.config.default_user_id
            max_tokens = max_tokens or self.config.context_token_limit
            
            # Get recent interactions
            recent_interactions = self.recent_memory.get_recent_interactions(
                user_id=user_id,
                session_id=session_id,
                limit=10
            )
            
            # Get user profile
            user_profile = await self.learning_store.get_user_profile(user_id)
            
            # Get conversation summary if session exists
            conversation_summary = ""
            current_topic = ""
            if session_id:
                session_context = await self.conversation_store.get_session_context(
                    user_id=user_id,
                    session_id=session_id
                )
                conversation_summary = session_context.get("thread_summary", "")
                # Extract current topic from recent interactions
                if recent_interactions:
                    current_topic = self._extract_current_topic(recent_interactions)
            
            # Perform RAG search if requested
            rag_results = None
            if include_rag:
                rag_results = await self.retrieval_engine.search(
                    query=query,
                    user_id=user_id,
                    session_id=session_id,
                    search_strategy=search_strategy,
                    limit=5
                )
            
            # Build comprehensive context
            context = self.context_builder.build_context(
                user_id=user_id,
                current_query=query,
                recent_interactions=recent_interactions,
                rag_results=rag_results,
                user_profile=user_profile,
                session_id=session_id,
                max_tokens=max_tokens,
                conversation_summary=conversation_summary,
                current_topic=current_topic
            )
            
            # Update statistics
            build_time = time.time() - start_time
            self.stats["total_contexts_built"] += 1
            old_avg = self.stats["avg_context_build_time"]
            count = self.stats["total_contexts_built"]
            self.stats["avg_context_build_time"] = (old_avg * (count - 1) + build_time) / count
            
            logger.debug(f"Built context with {context.context_token_count} tokens in {build_time:.3f}s")
            return context
            
        except Exception as e:
            logger.error(f"Failed to get context: {e}")
            # Return minimal context on error
            return MemoryContext(
                user_id=user_id or self.config.default_user_id,
                session_id=session_id
            )
    
    async def search_memory(
        self,
        query: str,
        user_id: str = None,
        search_strategy: str = "hybrid",
        limit: int = 10,
        session_id: str = None
    ) -> RAGResult:
        """Search across all memory stores"""
        try:
            user_id = user_id or self.config.default_user_id
            
            result = await self.retrieval_engine.search(
                query=query,
                user_id=user_id,
                session_id=session_id,
                search_strategy=search_strategy,
                limit=limit
            )
            
            self.stats["total_searches_performed"] += 1
            return result
            
        except Exception as e:
            logger.error(f"Memory search failed: {e}")
            return RAGResult(query=query, search_strategy=f"{search_strategy}_failed")
    
    # Session Management
    
    async def _get_or_create_session(self, user_id: str) -> str:
        """Get existing session or create new one for user"""
        # Check for active session
        active_session = None
        for session_id, session_user_id in self.active_sessions.items():
            if session_user_id == user_id:
                active_session = session_id
                break
        
        if active_session:
            # Update session activity
            await self.conversation_store.mongodb.update_session_activity(active_session)
            return active_session
        
        # Create new session
        session_id = await self.conversation_store.mongodb.create_session(user_id)
        self.active_sessions[session_id] = user_id
        return session_id
    
    async def create_session(self, user_id: str = None) -> str:
        """Explicitly create a new session"""
        user_id = user_id or self.config.default_user_id
        session_id = await self.conversation_store.mongodb.create_session(user_id)
        self.active_sessions[session_id] = user_id
        return session_id
    
    async def end_session(self, session_id: str):
        """End a session and clean up"""
        if session_id in self.active_sessions:
            del self.active_sessions[session_id]
        
        # Generate final session summary
        user_id = self.active_sessions.get(session_id, self.config.default_user_id)
        summary = await self.conversation_store.generate_conversation_summary(
            user_id=user_id,
            session_id=session_id
        )
        
        logger.debug(f"Ended session {session_id} with summary: {summary[:100]}...")
    
    # Learning and Adaptation
    
    async def record_feedback(
        self,
        interaction_id: str,
        feedback: str,
        satisfaction_score: float = None
    ) -> bool:
        """Record user feedback for learning"""
        try:
            # Get the interaction to find user_id
            # This would require looking up the interaction by ID
            # For now, use default user
            user_id = self.config.default_user_id
            
            # Create a minimal interaction object for feedback
            interaction = MemoryInteraction(
                interaction_id=interaction_id,
                user_id=user_id,
                user_satisfaction=satisfaction_score
            )
            
            return await self.learning_store.record_interaction_feedback(
                user_id=user_id,
                interaction=interaction,
                feedback=feedback,
                satisfaction_score=satisfaction_score
            )
            
        except Exception as e:
            logger.error(f"Failed to record feedback: {e}")
            return False
    
    async def update_user_preferences(
        self,
        preferences: Dict[str, Any],
        user_id: str = None
    ) -> bool:
        """Update user preferences"""
        try:
            user_id = user_id or self.config.default_user_id
            return await self.learning_store.update_user_preferences(user_id, preferences)
            
        except Exception as e:
            logger.error(f"Failed to update user preferences: {e}")
            return False
    
    async def get_user_profile(self, user_id: str = None) -> UserProfile:
        """Get user profile with learning data"""
        try:
            user_id = user_id or self.config.default_user_id
            return await self.learning_store.get_user_profile(user_id)
            
        except Exception as e:
            logger.error(f"Failed to get user profile: {e}")
            return UserProfile(user_id=user_id)
    
    # Utility Methods
    
    def _extract_current_topic(self, interactions: List[MemoryInteraction]) -> str:
        """Extract current conversation topic from recent interactions"""
        try:
            if not interactions:
                return ""
            
            # Simple topic extraction from most recent interaction
            recent_input = interactions[-1].user_input.lower()
            
            # Extract nouns/keywords (simplified)
            import re
            words = re.findall(r'\b[a-zA-Z]+\b', recent_input)
            significant_words = [w for w in words if len(w) > 4]
            
            if significant_words:
                return significant_words[0]  # Return first significant word as topic
            
            return ""
            
        except Exception:
            return ""
    
    # Maintenance and Cleanup
    
    async def cleanup_old_data(self, days: int = None) -> Dict[str, int]:
        """Clean up old data across all stores"""
        try:
            days = days or self.config.memory_retention_days
            
            cleanup_results = {}
            
            # Clean up MongoDB data
            mongodb_deleted = await self.conversation_store.cleanup_old_conversations(days)
            cleanup_results["mongodb_interactions"] = mongodb_deleted
            
            # Clean up Qdrant vectors
            conv_vectors_deleted = self.qdrant.cleanup_old_vectors(
                self.qdrant.conversation_collection, days
            )
            cleanup_results["conversation_vectors"] = conv_vectors_deleted
            
            # Optimize recent memory buffer
            self.recent_memory.optimize_buffer()
            cleanup_results["recent_memory_optimized"] = True
            
            logger.info(f"Cleanup completed: {cleanup_results}")
            return cleanup_results
            
        except Exception as e:
            logger.error(f"Cleanup failed: {e}")
            return {"error": str(e)}
    
    # Status and Analytics
    
    async def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive memory system status"""
        try:
            status = {
                "initialized": self.is_initialized,
                "active_sessions": len(self.active_sessions),
                "statistics": self.stats,
                "stores": {
                    "recent_memory": self.recent_memory.get_buffer_status() if self.recent_memory else {},
                    "conversation_store": self.conversation_store.get_store_status() if self.conversation_store else {},
                    "learning_store": self.learning_store.get_store_status() if self.learning_store else {}
                },
                "rag_pipeline": {
                    "embedding_service": self.embedding_service.get_service_status() if self.embedding_service else {},
                    "retrieval_engine": self.retrieval_engine.get_search_analytics() if self.retrieval_engine else {},
                    "context_builder": self.context_builder.get_context_analytics() if self.context_builder else {}
                },
                "databases": {
                    "mongodb": await self.mongodb.get_connection_status() if self.mongodb else {},
                    "qdrant": self.qdrant.get_connection_status() if self.qdrant else {}
                }
            }
            
            return status
            
        except Exception as e:
            logger.error(f"Failed to get system status: {e}")
            return {"error": str(e), "initialized": False}
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform comprehensive health check"""
        try:
            health = {
                "status": "healthy",
                "components": {},
                "overall_score": 0.0
            }
            
            component_scores = []
            
            # Check recent memory
            recent_status = self.recent_memory.get_buffer_status()
            health["components"]["recent_memory"] = {
                "status": "healthy" if recent_status["current_size"] >= 0 else "unhealthy",
                "details": recent_status
            }
            component_scores.append(1.0 if recent_status["current_size"] >= 0 else 0.0)
            
            # Check databases
            mongodb_status = await self.mongodb.get_connection_status()
            health["components"]["mongodb"] = {
                "status": "healthy" if mongodb_status["connected"] else "unhealthy",
                "details": mongodb_status
            }
            component_scores.append(1.0 if mongodb_status["connected"] else 0.0)
            
            qdrant_status = self.qdrant.get_connection_status()
            health["components"]["qdrant"] = {
                "status": "healthy" if qdrant_status["connected"] else "unhealthy",
                "details": qdrant_status
            }
            component_scores.append(1.0 if qdrant_status["connected"] else 0.0)
            
            # Check RAG pipeline
            embedding_health = await self.embedding_service.health_check()
            health["components"]["embedding_service"] = {
                "status": embedding_health["status"],
                "details": embedding_health
            }
            component_scores.append(1.0 if embedding_health["status"] == "healthy" else 0.0)
            
            retrieval_health = await self.retrieval_engine.health_check()
            health["components"]["retrieval_engine"] = {
                "status": retrieval_health["status"],
                "details": retrieval_health
            }
            component_scores.append(1.0 if retrieval_health["status"] == "healthy" else 0.0)
            
            # Calculate overall score
            health["overall_score"] = sum(component_scores) / len(component_scores)
            
            if health["overall_score"] < 0.8:
                health["status"] = "degraded"
            if health["overall_score"] < 0.5:
                health["status"] = "unhealthy"
            
            return health
            
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {
                "status": "unhealthy",
                "error": str(e),
                "overall_score": 0.0
            }
    
    async def shutdown(self):
        """Graceful shutdown of memory system"""
        try:
            logger.info("Shutting down memory system...")
            
            # Shutdown stores
            if self.conversation_store:
                await self.conversation_store.shutdown()
            
            if self.learning_store:
                await self.learning_store.shutdown()
            
            # Shutdown RAG pipeline
            if self.retrieval_engine:
                await self.retrieval_engine.shutdown()
            
            # Disconnect databases
            if self.mongodb:
                await self.mongodb.disconnect()
            
            if self.qdrant:
                self.qdrant.disconnect()
            
            self.is_initialized = False
            logger.info("Memory system shutdown complete")
            
        except Exception as e:
            logger.error(f"Error during memory system shutdown: {e}")


# Factory function for easy instantiation
async def create_memory_manager() -> MemoryManager:
    """Create and initialize memory manager"""
    manager = MemoryManager()
    await manager.initialize()
    return manager