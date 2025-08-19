"""
MongoDB Connector for OCTAVIA Memory System
Async MongoDB operations using Motor driver
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Union
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase, AsyncIOMotorCollection
from pymongo.errors import ConnectionFailure, OperationFailure

from ..config.memory_config import get_memory_config
from ..schemas.memory_schemas import (
    MemoryInteraction, 
    ConversationThread, 
    UserProfile
)

logger = logging.getLogger(__name__)


class MongoDBConnectionError(Exception):
    """MongoDB connection specific errors"""
    pass


class MongoDBConnector:
    """
    Async MongoDB connector for OCTAVIA memory system
    Handles all MongoDB operations for memory storage
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = get_memory_config()
        if config:
            # Override with custom config
            for key, value in config.items():
                setattr(self.config, key, value)
        
        self.client: Optional[AsyncIOMotorClient] = None
        self.database: Optional[AsyncIOMotorDatabase] = None
        self.is_connected = False
        
        # Collection shortcuts
        self._memory_collection: Optional[AsyncIOMotorCollection] = None
        self._sessions_collection: Optional[AsyncIOMotorCollection] = None
        self._configs_collection: Optional[AsyncIOMotorCollection] = None
        self._user_profiles_collection: Optional[AsyncIOMotorCollection] = None
        self._knowledge_base_collection: Optional[AsyncIOMotorCollection] = None
    
    async def connect(self) -> bool:
        """Establish connection to MongoDB"""
        try:
            logger.info("Connecting to MongoDB...")
            
            # Create client with connection options
            self.client = AsyncIOMotorClient(
                self.config.mongodb_uri,
                serverSelectionTimeoutMS=5000,
                connectTimeoutMS=5000,
                socketTimeoutMS=5000
            )
            
            # Test connection
            await self.client.admin.command('ping')
            
            # Get database
            self.database = self.client[self.config.mongodb_database]
            
            # Initialize collections
            await self._initialize_collections()
            
            # Create indexes for performance
            await self._create_indexes()
            
            self.is_connected = True
            logger.info(f"Connected to MongoDB database: {self.config.mongodb_database}")
            return True
            
        except ConnectionFailure as e:
            logger.error(f"Failed to connect to MongoDB: {e}")
            raise MongoDBConnectionError(f"Connection failed: {e}")
        except Exception as e:
            logger.error(f"Unexpected error connecting to MongoDB: {e}")
            raise MongoDBConnectionError(f"Unexpected error: {e}")
    
    async def _initialize_collections(self):
        """Initialize collection shortcuts"""
        self._memory_collection = self.database[self.config.memory_collection]
        self._sessions_collection = self.database[self.config.sessions_collection] 
        self._configs_collection = self.database[self.config.configs_collection]
        self._user_profiles_collection = self.database[self.config.user_profiles_collection]
        self._knowledge_base_collection = self.database[self.config.knowledge_base_collection]
    
    async def _create_indexes(self):
        """Create database indexes for performance"""
        try:
            # Memory collection indexes
            await self._memory_collection.create_index([("user_id", 1), ("timestamp", -1)])
            await self._memory_collection.create_index([("session_id", 1), ("timestamp", -1)])
            await self._memory_collection.create_index("interaction_id")
            
            # Sessions collection indexes  
            await self._sessions_collection.create_index([("user_id", 1), ("last_activity", -1)])
            await self._sessions_collection.create_index("session_id")
            
            # User profiles indexes
            await self._user_profiles_collection.create_index("user_id")
            await self._user_profiles_collection.create_index("updated_at")
            
            # Knowledge base indexes
            await self._knowledge_base_collection.create_index("title")
            await self._knowledge_base_collection.create_index("indexed_at")
            
            logger.debug("Created MongoDB indexes")
            
        except Exception as e:
            logger.warning(f"Failed to create some indexes: {e}")
    
    async def disconnect(self):
        """Close MongoDB connection"""
        if self.client:
            self.client.close()
            self.is_connected = False
            logger.info("Disconnected from MongoDB")
    
    # Memory Interaction Operations
    
    async def store_interaction(self, interaction: MemoryInteraction) -> bool:
        """Store a memory interaction"""
        if not self.is_connected:
            raise MongoDBConnectionError("Not connected to MongoDB")
        
        try:
            doc = interaction.to_dict()
            result = await self._memory_collection.insert_one(doc)
            logger.debug(f"Stored interaction: {interaction.interaction_id}")
            return result.acknowledged
            
        except OperationFailure as e:
            logger.error(f"Failed to store interaction: {e}")
            return False
    
    async def get_recent_interactions(
        self, 
        user_id: str,
        session_id: Optional[str] = None,
        limit: int = 20
    ) -> List[MemoryInteraction]:
        """Get recent interactions for a user"""
        if not self.is_connected:
            raise MongoDBConnectionError("Not connected to MongoDB")
        
        try:
            query = {"user_id": user_id}
            if session_id:
                query["session_id"] = session_id
            
            cursor = self._memory_collection.find(query).sort("timestamp", -1).limit(limit)
            interactions = []
            
            async for doc in cursor:
                interaction = self._doc_to_interaction(doc)
                interactions.append(interaction)
            
            # Return in chronological order (oldest first)
            interactions.reverse()
            return interactions
            
        except Exception as e:
            logger.error(f"Failed to get recent interactions: {e}")
            return []
    
    async def search_interactions(
        self,
        user_id: str,
        query: str,
        limit: int = 10
    ) -> List[MemoryInteraction]:
        """Search interactions by text content"""
        if not self.is_connected:
            raise MongoDBConnectionError("Not connected to MongoDB")
        
        try:
            # Use text search if available, otherwise regex
            search_filter = {
                "user_id": user_id,
                "$or": [
                    {"interaction.user_input": {"$regex": query, "$options": "i"}},
                    {"interaction.ai_response": {"$regex": query, "$options": "i"}}
                ]
            }
            
            cursor = self._memory_collection.find(search_filter).sort("timestamp", -1).limit(limit)
            interactions = []
            
            async for doc in cursor:
                interaction = self._doc_to_interaction(doc)
                interactions.append(interaction)
            
            return interactions
            
        except Exception as e:
            logger.error(f"Failed to search interactions: {e}")
            return []
    
    # Session Operations
    
    async def create_session(
        self,
        user_id: str,
        session_id: Optional[str] = None
    ) -> str:
        """Create a new conversation session"""
        if not self.is_connected:
            raise MongoDBConnectionError("Not connected to MongoDB")
        
        try:
            if not session_id:
                import uuid
                session_id = str(uuid.uuid4())
            
            session_doc = {
                "session_id": session_id,
                "user_id": user_id,
                "started_at": datetime.utcnow(),
                "last_activity": datetime.utcnow(),
                "context_summary": "",
                "total_interactions": 0,
                "user_preferences": {}
            }
            
            await self._sessions_collection.insert_one(session_doc)
            logger.debug(f"Created session: {session_id}")
            return session_id
            
        except Exception as e:
            logger.error(f"Failed to create session: {e}")
            raise
    
    async def update_session_activity(self, session_id: str) -> bool:
        """Update session last activity timestamp"""
        if not self.is_connected:
            raise MongoDBConnectionError("Not connected to MongoDB")
        
        try:
            result = await self._sessions_collection.update_one(
                {"session_id": session_id},
                {"$set": {"last_activity": datetime.utcnow()}}
            )
            return result.modified_count > 0
            
        except Exception as e:
            logger.error(f"Failed to update session activity: {e}")
            return False
    
    async def get_session_info(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get session information"""
        if not self.is_connected:
            raise MongoDBConnectionError("Not connected to MongoDB")
        
        try:
            doc = await self._sessions_collection.find_one({"session_id": session_id})
            return doc
            
        except Exception as e:
            logger.error(f"Failed to get session info: {e}")
            return None
    
    # User Profile Operations
    
    async def get_user_profile(self, user_id: str) -> Optional[UserProfile]:
        """Get user profile"""
        if not self.is_connected:
            raise MongoDBConnectionError("Not connected to MongoDB")
        
        try:
            doc = await self._user_profiles_collection.find_one({"user_id": user_id})
            if doc:
                return self._doc_to_user_profile(doc)
            return None
            
        except Exception as e:
            logger.error(f"Failed to get user profile: {e}")
            return None
    
    async def save_user_profile(self, profile: UserProfile) -> bool:
        """Save or update user profile"""
        if not self.is_connected:
            raise MongoDBConnectionError("Not connected to MongoDB")
        
        try:
            profile.updated_at = datetime.utcnow()
            doc = profile.to_dict()
            
            result = await self._user_profiles_collection.replace_one(
                {"user_id": profile.user_id},
                doc,
                upsert=True
            )
            return result.acknowledged
            
        except Exception as e:
            logger.error(f"Failed to save user profile: {e}")
            return False
    
    # Cleanup Operations
    
    async def cleanup_old_interactions(self, days: int = 30) -> int:
        """Clean up interactions older than specified days"""
        if not self.is_connected:
            raise MongoDBConnectionError("Not connected to MongoDB")
        
        try:
            cutoff_date = datetime.utcnow() - timedelta(days=days)
            result = await self._memory_collection.delete_many({
                "timestamp": {"$lt": cutoff_date}
            })
            
            deleted_count = result.deleted_count
            logger.info(f"Cleaned up {deleted_count} old interactions")
            return deleted_count
            
        except Exception as e:
            logger.error(f"Failed to cleanup old interactions: {e}")
            return 0
    
    # Utility Methods
    
    def _doc_to_interaction(self, doc: Dict[str, Any]) -> MemoryInteraction:
        """Convert MongoDB document to MemoryInteraction"""
        interaction_data = doc.get("interaction", {})
        metadata = doc.get("metadata", {})
        vector_data = doc.get("vector_data", {})
        
        return MemoryInteraction(
            interaction_id=doc["interaction_id"],
            user_id=doc["user_id"],
            session_id=doc.get("session_id"),
            timestamp=doc["timestamp"],
            user_input=interaction_data.get("user_input", ""),
            ai_response=interaction_data.get("ai_response", ""),
            interaction_type=interaction_data.get("type", "query"),
            context_used=metadata.get("context_used", []),
            response_time=metadata.get("response_time", 0.0),
            model_used=metadata.get("model_used", ""),
            confidence_score=metadata.get("confidence_score", 0.0),
            feedback=metadata.get("feedback"),
            user_satisfaction=metadata.get("user_satisfaction"),
            vector_id=vector_data.get("vector_id"),
            embedding_model=vector_data.get("embedding_model", "nomic-embed-text")
        )
    
    def _doc_to_user_profile(self, doc: Dict[str, Any]) -> UserProfile:
        """Convert MongoDB document to UserProfile"""
        profile_data = doc.get("profile", {})
        behavioral_data = doc.get("behavioral_data", {})
        learning_data = doc.get("learning", {})
        stats = doc.get("statistics", {})
        
        return UserProfile(
            user_id=doc["user_id"],
            created_at=doc["created_at"],
            updated_at=doc["updated_at"],
            preferences=profile_data.get("preferences", {}),
            communication_style=profile_data.get("communication_style", "balanced"),
            preferred_response_length=profile_data.get("preferred_response_length", "medium"),
            behavioral_patterns=behavioral_data.get("patterns", {}),
            common_topics=behavioral_data.get("common_topics", []),
            interaction_frequency=behavioral_data.get("interaction_frequency", {}),
            learning_data=learning_data.get("data", {}),
            successful_patterns=learning_data.get("successful_patterns", []),
            failed_patterns=learning_data.get("failed_patterns", []),
            total_interactions=stats.get("total_interactions", 0),
            avg_satisfaction=stats.get("avg_satisfaction", 0.0),
            last_active=stats.get("last_active", datetime.utcnow())
        )
    
    async def get_connection_status(self) -> Dict[str, Any]:
        """Get connection status and database information"""
        if not self.is_connected:
            return {"connected": False, "error": "Not connected"}
        
        try:
            # Get database stats
            stats = await self.database.command("dbStats")
            
            # Get collection counts
            memory_count = await self._memory_collection.count_documents({})
            sessions_count = await self._sessions_collection.count_documents({})
            profiles_count = await self._user_profiles_collection.count_documents({})
            
            return {
                "connected": True,
                "database": self.config.mongodb_database,
                "collections": {
                    "memory": memory_count,
                    "sessions": sessions_count, 
                    "user_profiles": profiles_count
                },
                "database_size": stats.get("dataSize", 0),
                "indexes": stats.get("indexes", 0)
            }
            
        except Exception as e:
            logger.error(f"Failed to get connection status: {e}")
            return {"connected": False, "error": str(e)}