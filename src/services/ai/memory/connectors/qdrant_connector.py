"""
Qdrant Connector for OCTAVIA Memory System  
Vector database operations for semantic search and RAG
"""

import asyncio
import logging
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, Distance, PointStruct, Filter, 
    FieldCondition, MatchValue, SearchRequest
)
from qdrant_client.http.exceptions import UnexpectedResponse

from ..config.memory_config import get_memory_config
from ..schemas.memory_schemas import RAGResult

logger = logging.getLogger(__name__)


class QdrantConnectionError(Exception):
    """Qdrant connection specific errors"""
    pass


class QdrantConnector:
    """
    Qdrant vector database connector for OCTAVIA memory system
    Handles vector storage and semantic search operations
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = get_memory_config()
        if config:
            # Override with custom config
            for key, value in config.items():
                setattr(self.config, key, value)
        
        self.client: Optional[QdrantClient] = None
        self.is_connected = False
        
        # Collection names
        self.conversation_collection = self.config.conversation_vectors_collection
        self.knowledge_collection = self.config.knowledge_vectors_collection
        self.user_context_collection = self.config.user_context_vectors_collection
        
        # Vector dimensions (will be set based on embedding model)
        self.vector_size = 768  # Default for nomic-embed-text
    
    async def connect(self) -> bool:
        """Establish connection to Qdrant"""
        try:
            logger.info("Connecting to Qdrant...")
            
            # Parse URL
            qdrant_url = self.config.qdrant_url
            if qdrant_url.startswith("http://"):
                host = qdrant_url.replace("http://", "").split(":")[0]
                port = int(qdrant_url.split(":")[-1])
            else:
                host = qdrant_url.split(":")[0] 
                port = int(qdrant_url.split(":")[-1])
            
            # Create client
            self.client = QdrantClient(host=host, port=port, timeout=10.0)
            
            # Test connection
            info = self.client.get_collections()
            
            # Initialize collections
            await self._initialize_collections()
            
            self.is_connected = True
            logger.info(f"Connected to Qdrant at {host}:{port}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to connect to Qdrant: {e}")
            raise QdrantConnectionError(f"Connection failed: {e}")
    
    async def _initialize_collections(self):
        """Initialize Qdrant collections if they don't exist"""
        try:
            collections = self.client.get_collections().collections
            existing_names = [col.name for col in collections]
            
            # Create conversation vectors collection
            if self.conversation_collection not in existing_names:
                self.client.create_collection(
                    collection_name=self.conversation_collection,
                    vectors_config=VectorParams(
                        size=self.vector_size,
                        distance=Distance.COSINE
                    )
                )
                logger.info(f"Created collection: {self.conversation_collection}")
            
            # Create knowledge vectors collection
            if self.knowledge_collection not in existing_names:
                self.client.create_collection(
                    collection_name=self.knowledge_collection,
                    vectors_config=VectorParams(
                        size=self.vector_size,
                        distance=Distance.COSINE
                    )
                )
                logger.info(f"Created collection: {self.knowledge_collection}")
            
            # Create user context vectors collection
            if self.user_context_collection not in existing_names:
                self.client.create_collection(
                    collection_name=self.user_context_collection,
                    vectors_config=VectorParams(
                        size=self.vector_size,
                        distance=Distance.COSINE
                    )
                )
                logger.info(f"Created collection: {self.user_context_collection}")
                
        except Exception as e:
            logger.error(f"Failed to initialize collections: {e}")
            raise
    
    def disconnect(self):
        """Close Qdrant connection"""
        self.client = None
        self.is_connected = False
        logger.info("Disconnected from Qdrant")
    
    # Vector Storage Operations
    
    def store_conversation_vector(
        self,
        vector_id: str,
        embedding: List[float],
        interaction_id: str,
        user_id: str,
        session_id: Optional[str] = None,
        content: str = "",
        timestamp: Optional[datetime] = None
    ) -> bool:
        """Store conversation interaction vector"""
        if not self.is_connected:
            raise QdrantConnectionError("Not connected to Qdrant")
        
        try:
            payload = {
                "interaction_id": interaction_id,
                "user_id": user_id,
                "session_id": session_id or "",
                "content": content,
                "timestamp": (timestamp or datetime.utcnow()).isoformat(),
                "vector_type": "conversation"
            }
            
            point = PointStruct(
                id=vector_id,
                vector=embedding,
                payload=payload
            )
            
            self.client.upsert(
                collection_name=self.conversation_collection,
                points=[point]
            )
            
            logger.debug(f"Stored conversation vector: {vector_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to store conversation vector: {e}")
            return False
    
    def store_knowledge_vector(
        self,
        vector_id: str,
        embedding: List[float],
        title: str,
        content: str,
        source: str = "",
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Store knowledge base document vector"""
        if not self.is_connected:
            raise QdrantConnectionError("Not connected to Qdrant")
        
        try:
            payload = {
                "title": title,
                "content": content,
                "source": source,
                "metadata": metadata or {},
                "indexed_at": datetime.utcnow().isoformat(),
                "vector_type": "knowledge"
            }
            
            point = PointStruct(
                id=vector_id,
                vector=embedding,
                payload=payload
            )
            
            self.client.upsert(
                collection_name=self.knowledge_collection,
                points=[point]
            )
            
            logger.debug(f"Stored knowledge vector: {vector_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to store knowledge vector: {e}")
            return False
    
    # Vector Search Operations
    
    def search_conversations(
        self,
        query_embedding: List[float],
        user_id: str,
        session_id: Optional[str] = None,
        limit: int = 5,
        similarity_threshold: Optional[float] = None
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """Search conversation vectors by similarity"""
        if not self.is_connected:
            raise QdrantConnectionError("Not connected to Qdrant")
        
        try:
            # Build filter for user (and optionally session)
            filter_conditions = [
                FieldCondition(key="user_id", match=MatchValue(value=user_id))
            ]
            
            if session_id:
                filter_conditions.append(
                    FieldCondition(key="session_id", match=MatchValue(value=session_id))
                )
            
            search_filter = Filter(must=filter_conditions) if filter_conditions else None
            
            # Perform search
            results = self.client.search(
                collection_name=self.conversation_collection,
                query_vector=query_embedding,
                query_filter=search_filter,
                limit=limit,
                score_threshold=similarity_threshold or self.config.rag_similarity_threshold
            )
            
            # Format results
            search_results = []
            for result in results:
                search_results.append((
                    str(result.id),
                    result.score,
                    result.payload
                ))
            
            return search_results
            
        except Exception as e:
            logger.error(f"Failed to search conversations: {e}")
            return []
    
    def search_knowledge(
        self,
        query_embedding: List[float],
        limit: int = 5,
        similarity_threshold: Optional[float] = None,
        source_filter: Optional[str] = None
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """Search knowledge base vectors by similarity"""
        if not self.is_connected:
            raise QdrantConnectionError("Not connected to Qdrant")
        
        try:
            # Build filter for source if specified
            search_filter = None
            if source_filter:
                search_filter = Filter(
                    must=[FieldCondition(key="source", match=MatchValue(value=source_filter))]
                )
            
            # Perform search
            results = self.client.search(
                collection_name=self.knowledge_collection,
                query_vector=query_embedding,
                query_filter=search_filter,
                limit=limit,
                score_threshold=similarity_threshold or self.config.rag_similarity_threshold
            )
            
            # Format results
            search_results = []
            for result in results:
                search_results.append((
                    str(result.id),
                    result.score,
                    result.payload
                ))
            
            return search_results
            
        except Exception as e:
            logger.error(f"Failed to search knowledge: {e}")
            return []
    
    def hybrid_search(
        self,
        query_embedding: List[float],
        user_id: str,
        session_id: Optional[str] = None,
        limit: int = 10,
        similarity_threshold: Optional[float] = None,
        conversation_weight: float = 0.7,
        knowledge_weight: float = 0.3
    ) -> RAGResult:
        """Perform hybrid search across conversations and knowledge"""
        if not self.is_connected:
            raise QdrantConnectionError("Not connected to Qdrant")
        
        start_time = datetime.utcnow()
        
        try:
            # Search conversations
            conv_limit = max(1, int(limit * conversation_weight))
            conversation_results = self.search_conversations(
                query_embedding=query_embedding,
                user_id=user_id,
                session_id=session_id,
                limit=conv_limit,
                similarity_threshold=similarity_threshold
            )
            
            # Search knowledge
            know_limit = max(1, int(limit * knowledge_weight))
            knowledge_results = self.search_knowledge(
                query_embedding=query_embedding,
                limit=know_limit,
                similarity_threshold=similarity_threshold
            )
            
            # Combine and sort results
            all_results = []
            
            # Add conversation results
            for vector_id, score, payload in conversation_results:
                all_results.append({
                    "content": payload.get("content", ""),
                    "source": f"conversation:{payload.get('interaction_id', vector_id)}",
                    "score": score * conversation_weight,
                    "type": "conversation"
                })
            
            # Add knowledge results  
            for vector_id, score, payload in knowledge_results:
                all_results.append({
                    "content": payload.get("content", ""),
                    "source": f"knowledge:{payload.get('title', vector_id)}",
                    "score": score * knowledge_weight,
                    "type": "knowledge"
                })
            
            # Sort by weighted score
            all_results.sort(key=lambda x: x["score"], reverse=True)
            
            # Limit final results
            final_results = all_results[:limit]
            
            # Build RAG result
            search_time = (datetime.utcnow() - start_time).total_seconds()
            
            return RAGResult(
                query="",  # Will be filled by calling code
                retrieved_contexts=[r["content"] for r in final_results],
                context_sources=[r["source"] for r in final_results],
                relevance_scores=[r["score"] for r in final_results],
                search_time=search_time,
                total_candidates=len(conversation_results) + len(knowledge_results),
                returned_count=len(final_results),
                search_strategy="hybrid",
                embedding_model=self.config.embedding_model,
                similarity_threshold=similarity_threshold or self.config.rag_similarity_threshold
            )
            
        except Exception as e:
            logger.error(f"Hybrid search failed: {e}")
            search_time = (datetime.utcnow() - start_time).total_seconds()
            return RAGResult(
                query="",
                search_time=search_time,
                search_strategy="hybrid_failed"
            )
    
    # Collection Management
    
    def delete_vector(self, collection_name: str, vector_id: str) -> bool:
        """Delete a vector from collection"""
        if not self.is_connected:
            raise QdrantConnectionError("Not connected to Qdrant")
        
        try:
            self.client.delete(
                collection_name=collection_name,
                points_selector=[vector_id]
            )
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete vector {vector_id}: {e}")
            return False
    
    def cleanup_old_vectors(
        self,
        collection_name: str,
        days: int = 30
    ) -> int:
        """Clean up vectors older than specified days"""
        if not self.is_connected:
            raise QdrantConnectionError("Not connected to Qdrant")
        
        try:
            cutoff_date = datetime.utcnow() - timedelta(days=days)
            
            # For conversation vectors, use timestamp field
            if collection_name == self.conversation_collection:
                filter_condition = Filter(
                    must=[
                        FieldCondition(
                            key="timestamp",
                            range={
                                "lt": cutoff_date.isoformat()
                            }
                        )
                    ]
                )
            else:
                # For knowledge vectors, use indexed_at field
                filter_condition = Filter(
                    must=[
                        FieldCondition(
                            key="indexed_at", 
                            range={
                                "lt": cutoff_date.isoformat()
                            }
                        )
                    ]
                )
            
            # Get points to delete (Qdrant doesn't return count from delete)
            search_result = self.client.scroll(
                collection_name=collection_name,
                scroll_filter=filter_condition,
                limit=10000,  # Max batch size
                with_payload=False,
                with_vectors=False
            )
            
            if search_result[0]:
                point_ids = [point.id for point in search_result[0]]
                self.client.delete(
                    collection_name=collection_name,
                    points_selector=point_ids
                )
                
                deleted_count = len(point_ids)
                logger.info(f"Cleaned up {deleted_count} old vectors from {collection_name}")
                return deleted_count
            
            return 0
            
        except Exception as e:
            logger.error(f"Failed to cleanup old vectors: {e}")
            return 0
    
    def get_collection_info(self, collection_name: str) -> Dict[str, Any]:
        """Get information about a collection"""
        if not self.is_connected:
            raise QdrantConnectionError("Not connected to Qdrant")
        
        try:
            info = self.client.get_collection(collection_name)
            return {
                "name": collection_name,
                "vectors_count": info.vectors_count,
                "indexed_vectors_count": info.indexed_vectors_count,
                "points_count": info.points_count,
                "status": info.status.value,
                "optimizer_status": info.optimizer_status.ok,
                "vector_size": info.config.params.vectors.size
            }
            
        except Exception as e:
            logger.error(f"Failed to get collection info: {e}")
            return {"error": str(e)}
    
    def get_connection_status(self) -> Dict[str, Any]:
        """Get connection status and cluster information"""
        if not self.is_connected:
            return {"connected": False, "error": "Not connected"}
        
        try:
            collections = self.client.get_collections()
            
            collection_info = {}
            for collection in collections.collections:
                # Get detailed collection info
                try:
                    detailed_info = self.client.get_collection(collection.name)
                    collection_info[collection.name] = {
                        "vectors_count": detailed_info.vectors_count if hasattr(detailed_info, 'vectors_count') else 0,
                        "points_count": detailed_info.points_count if hasattr(detailed_info, 'points_count') else 0
                    }
                except Exception as e:
                    collection_info[collection.name] = {
                        "vectors_count": 0,
                        "points_count": 0,
                        "error": str(e)
                    }
            
            return {
                "connected": True,
                "url": self.config.qdrant_url,
                "collections": collection_info,
                "total_collections": len(collections.collections)
            }
            
        except Exception as e:
            logger.error(f"Failed to get connection status: {e}")
            return {"connected": False, "error": str(e)}