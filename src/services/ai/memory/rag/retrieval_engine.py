"""
Retrieval Engine for OCTAVIA Memory System
Handles hybrid search across MongoDB and Qdrant for RAG functionality
"""

import logging
import asyncio
from datetime import datetime
from typing import List, Optional, Dict, Any, Tuple
import re
from collections import defaultdict

from ..schemas.memory_schemas import RAGResult, MemoryInteraction
from ..connectors.mongodb_connector import MongoDBConnector
from ..connectors.qdrant_connector import QdrantConnector
from ..rag.embedding_service import EmbeddingService
from ..config.memory_config import get_memory_config

logger = logging.getLogger(__name__)


class RetrievalError(Exception):
    """Retrieval engine specific errors"""
    pass


class RetrievalEngine:
    """
    Hybrid retrieval engine combining semantic and keyword search
    Searches across conversation history and knowledge base
    """
    
    def __init__(
        self,
        mongodb_connector: Optional[MongoDBConnector] = None,
        qdrant_connector: Optional[QdrantConnector] = None,
        embedding_service: Optional[EmbeddingService] = None
    ):
        self.config = get_memory_config()
        
        # Database connectors
        self.mongodb = mongodb_connector
        self.qdrant = qdrant_connector
        self.embedding_service = embedding_service
        
        # Track ownership for cleanup
        self._mongodb_owned = mongodb_connector is None
        self._qdrant_owned = qdrant_connector is None
        self._embedding_owned = embedding_service is None
        
        # Performance tracking
        self.stats = {
            "total_searches": 0,
            "semantic_searches": 0,
            "keyword_searches": 0,
            "hybrid_searches": 0,
            "avg_search_time": 0.0,
            "total_search_time": 0.0,
            "last_search": None
        }
        
        logger.debug("Initialized RetrievalEngine")
    
    async def initialize(self) -> bool:
        """Initialize retrieval engine and all dependencies"""
        try:
            # Initialize MongoDB connector
            if self.mongodb is None:
                self.mongodb = MongoDBConnector()
            if not self.mongodb.is_connected:
                await self.mongodb.connect()
            
            # Initialize Qdrant connector
            if self.qdrant is None:
                self.qdrant = QdrantConnector()
            if not self.qdrant.is_connected:
                await self.qdrant.connect()
            
            # Initialize embedding service
            if self.embedding_service is None:
                self.embedding_service = EmbeddingService()
            await self.embedding_service.initialize()
            
            logger.info("RetrievalEngine initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize RetrievalEngine: {e}")
            raise RetrievalError(f"Initialization failed: {e}")
    
    async def shutdown(self):
        """Shutdown retrieval engine and cleanup resources"""
        if self._mongodb_owned and self.mongodb:
            await self.mongodb.disconnect()
        
        if self._qdrant_owned and self.qdrant:
            self.qdrant.disconnect()
        
        # Embedding service doesn't need explicit shutdown
        
        logger.debug("RetrievalEngine shutdown complete")
    
    # Main Retrieval Methods
    
    async def search(
        self,
        query: str,
        user_id: str,
        session_id: Optional[str] = None,
        search_strategy: str = "hybrid",
        limit: int = 5,
        similarity_threshold: Optional[float] = None
    ) -> RAGResult:
        """
        Main search method supporting multiple strategies
        
        Args:
            query: Search query text
            user_id: User identifier for filtering
            session_id: Optional session for context filtering
            search_strategy: "semantic", "keyword", or "hybrid"
            limit: Maximum number of results
            similarity_threshold: Minimum similarity score for semantic search
        """
        start_time = datetime.utcnow()
        
        try:
            # Update statistics
            self.stats["total_searches"] += 1
            
            if search_strategy == "semantic":
                result = await self._semantic_search(
                    query, user_id, session_id, limit, similarity_threshold
                )
                self.stats["semantic_searches"] += 1
                
            elif search_strategy == "keyword":
                result = await self._keyword_search(
                    query, user_id, session_id, limit
                )
                self.stats["keyword_searches"] += 1
                
            elif search_strategy == "hybrid":
                result = await self._hybrid_search(
                    query, user_id, session_id, limit, similarity_threshold
                )
                self.stats["hybrid_searches"] += 1
                
            else:
                raise RetrievalError(f"Unsupported search strategy: {search_strategy}")
            
            # Update performance statistics
            search_time = (datetime.utcnow() - start_time).total_seconds()
            self.stats["total_search_time"] += search_time
            self.stats["avg_search_time"] = (
                self.stats["total_search_time"] / self.stats["total_searches"]
            )
            self.stats["last_search"] = datetime.utcnow().isoformat()
            
            # Set result metadata
            result.query = query
            result.search_time = search_time
            result.search_strategy = search_strategy
            
            logger.debug(f"Search completed in {search_time:.3f}s with {len(result.retrieved_contexts)} results")
            return result
            
        except Exception as e:
            search_time = (datetime.utcnow() - start_time).total_seconds()
            logger.error(f"Search failed after {search_time:.3f}s: {e}")
            
            # Return empty result with error info
            return RAGResult(
                query=query,
                search_time=search_time,
                search_strategy=f"{search_strategy}_failed"
            )
    
    async def _semantic_search(
        self,
        query: str,
        user_id: str,
        session_id: Optional[str],
        limit: int,
        similarity_threshold: Optional[float]
    ) -> RAGResult:
        """Perform semantic search using vector embeddings"""
        try:
            # Generate query embedding
            query_embedding = await self.embedding_service.generate_embedding(query)
            
            # Search conversations and knowledge
            rag_result = self.qdrant.hybrid_search(
                query_embedding=query_embedding,
                user_id=user_id,
                session_id=session_id,
                limit=limit,
                similarity_threshold=similarity_threshold,
                conversation_weight=0.8,  # Prioritize conversations for semantic search
                knowledge_weight=0.2
            )
            
            return rag_result
            
        except Exception as e:
            logger.error(f"Semantic search failed: {e}")
            raise
    
    async def _keyword_search(
        self,
        query: str,
        user_id: str,
        session_id: Optional[str],
        limit: int
    ) -> RAGResult:
        """Perform keyword-based search using MongoDB"""
        try:
            # Search conversations in MongoDB
            conversation_results = await self.mongodb.search_interactions(
                user_id=user_id,
                query=query,
                limit=limit
            )
            
            # Format results
            contexts = []
            sources = []
            scores = []
            
            for interaction in conversation_results:
                # Create context from interaction
                context = f"User: {interaction.user_input}\nAssistant: {interaction.ai_response}"
                contexts.append(context)
                sources.append(f"conversation:{interaction.interaction_id}")
                
                # Simple relevance scoring based on keyword matches
                score = self._calculate_keyword_relevance(query, context)
                scores.append(score)
            
            return RAGResult(
                query=query,
                retrieved_contexts=contexts,
                context_sources=sources,
                relevance_scores=scores,
                total_candidates=len(conversation_results),
                returned_count=len(contexts),
                search_strategy="keyword"
            )
            
        except Exception as e:
            logger.error(f"Keyword search failed: {e}")
            raise
    
    async def _hybrid_search(
        self,
        query: str,
        user_id: str,
        session_id: Optional[str],
        limit: int,
        similarity_threshold: Optional[float]
    ) -> RAGResult:
        """Perform hybrid search combining semantic and keyword approaches"""
        try:
            # Run both searches concurrently
            semantic_task = self._semantic_search(
                query, user_id, session_id, limit//2 + 2, similarity_threshold
            )
            keyword_task = self._keyword_search(
                query, user_id, session_id, limit//2 + 2
            )
            
            semantic_result, keyword_result = await asyncio.gather(
                semantic_task, keyword_task, return_exceptions=True
            )
            
            # Handle exceptions
            if isinstance(semantic_result, Exception):
                logger.warning(f"Semantic search failed in hybrid: {semantic_result}")
                semantic_result = RAGResult(query=query, search_strategy="semantic_failed")
            
            if isinstance(keyword_result, Exception):
                logger.warning(f"Keyword search failed in hybrid: {keyword_result}")
                keyword_result = RAGResult(query=query, search_strategy="keyword_failed")
            
            # Combine and rank results
            combined_results = self._combine_search_results(
                semantic_result, keyword_result, limit
            )
            
            return combined_results
            
        except Exception as e:
            logger.error(f"Hybrid search failed: {e}")
            raise
    
    def _combine_search_results(
        self,
        semantic_result: RAGResult,
        keyword_result: RAGResult,
        limit: int
    ) -> RAGResult:
        """Combine semantic and keyword search results with deduplication"""
        try:
            combined_contexts = []
            combined_sources = []
            combined_scores = []
            seen_contexts = set()
            
            # Weight semantic results higher (0.7) vs keyword (0.3)
            semantic_weight = 0.7
            keyword_weight = 0.3
            
            # Add semantic results first
            for i, context in enumerate(semantic_result.retrieved_contexts):
                context_hash = hash(context)
                if context_hash not in seen_contexts:
                    seen_contexts.add(context_hash)
                    combined_contexts.append(context)
                    combined_sources.append(semantic_result.context_sources[i])
                    
                    # Weight the semantic score
                    original_score = semantic_result.relevance_scores[i] if i < len(semantic_result.relevance_scores) else 0.5
                    weighted_score = original_score * semantic_weight
                    combined_scores.append(weighted_score)
            
            # Add keyword results
            for i, context in enumerate(keyword_result.retrieved_contexts):
                context_hash = hash(context)
                if context_hash not in seen_contexts and len(combined_contexts) < limit:
                    seen_contexts.add(context_hash)
                    combined_contexts.append(context)
                    combined_sources.append(keyword_result.context_sources[i])
                    
                    # Weight the keyword score
                    original_score = keyword_result.relevance_scores[i] if i < len(keyword_result.relevance_scores) else 0.3
                    weighted_score = original_score * keyword_weight
                    combined_scores.append(weighted_score)
            
            # Sort by combined score
            if combined_scores:
                sorted_results = sorted(
                    zip(combined_contexts, combined_sources, combined_scores),
                    key=lambda x: x[2],
                    reverse=True
                )
                
                combined_contexts = [r[0] for r in sorted_results[:limit]]
                combined_sources = [r[1] for r in sorted_results[:limit]]
                combined_scores = [r[2] for r in sorted_results[:limit]]
            
            return RAGResult(
                query=semantic_result.query or keyword_result.query,
                retrieved_contexts=combined_contexts,
                context_sources=combined_sources,
                relevance_scores=combined_scores,
                total_candidates=semantic_result.total_candidates + keyword_result.total_candidates,
                returned_count=len(combined_contexts),
                search_strategy="hybrid"
            )
            
        except Exception as e:
            logger.error(f"Failed to combine search results: {e}")
            # Return semantic results as fallback
            return semantic_result
    
    def _calculate_keyword_relevance(self, query: str, context: str) -> float:
        """Calculate relevance score for keyword-based search"""
        try:
            query_words = set(re.findall(r'\b\w+\b', query.lower()))
            context_words = set(re.findall(r'\b\w+\b', context.lower()))
            
            if not query_words:
                return 0.0
            
            # Calculate Jaccard similarity
            intersection = query_words.intersection(context_words)
            union = query_words.union(context_words)
            
            if not union:
                return 0.0
            
            jaccard_score = len(intersection) / len(union)
            
            # Boost score for exact phrase matches
            if query.lower() in context.lower():
                jaccard_score += 0.3
            
            return min(jaccard_score, 1.0)
            
        except Exception:
            return 0.0
    
    # Specialized Search Methods
    
    async def search_conversations_only(
        self,
        query: str,
        user_id: str,
        session_id: Optional[str] = None,
        limit: int = 5
    ) -> List[MemoryInteraction]:
        """Search only conversation history"""
        try:
            # Use keyword search for conversations
            interactions = await self.mongodb.search_interactions(
                user_id=user_id,
                query=query,
                limit=limit
            )
            
            # Filter by session if specified
            if session_id:
                interactions = [i for i in interactions if i.session_id == session_id]
            
            return interactions
            
        except Exception as e:
            logger.error(f"Conversation search failed: {e}")
            return []
    
    async def search_by_timeframe(
        self,
        query: str,
        user_id: str,
        start_time: datetime,
        end_time: datetime,
        limit: int = 10
    ) -> RAGResult:
        """Search within a specific timeframe"""
        try:
            # Get interactions in timeframe
            all_interactions = await self.mongodb.get_recent_interactions(
                user_id=user_id,
                limit=100  # Get more to filter by time
            )
            
            # Filter by timeframe
            filtered_interactions = [
                i for i in all_interactions
                if start_time <= i.timestamp <= end_time
            ]
            
            # Convert to context format
            contexts = []
            sources = []
            scores = []
            
            for interaction in filtered_interactions[:limit]:
                context = f"User: {interaction.user_input}\nAssistant: {interaction.ai_response}"
                contexts.append(context)
                sources.append(f"conversation:{interaction.interaction_id}")
                
                # Score based on keyword relevance and recency
                keyword_score = self._calculate_keyword_relevance(query, context)
                recency_score = 1.0 - ((end_time - interaction.timestamp).total_seconds() / 
                                     (end_time - start_time).total_seconds())
                combined_score = (keyword_score * 0.7) + (recency_score * 0.3)
                scores.append(combined_score)
            
            return RAGResult(
                query=query,
                retrieved_contexts=contexts,
                context_sources=sources,
                relevance_scores=scores,
                total_candidates=len(filtered_interactions),
                returned_count=len(contexts),
                search_strategy="timeframe"
            )
            
        except Exception as e:
            logger.error(f"Timeframe search failed: {e}")
            return RAGResult(query=query, search_strategy="timeframe_failed")
    
    async def find_similar_conversations(
        self,
        reference_interaction: MemoryInteraction,
        user_id: str,
        limit: int = 5,
        similarity_threshold: float = 0.7
    ) -> List[MemoryInteraction]:
        """Find conversations similar to a reference interaction"""
        try:
            # Generate embedding for reference interaction
            reference_text = f"User: {reference_interaction.user_input}\nAssistant: {reference_interaction.ai_response}"
            reference_embedding = await self.embedding_service.generate_embedding(reference_text)
            
            # Search for similar conversations
            similar_results = self.qdrant.search_conversations(
                query_embedding=reference_embedding,
                user_id=user_id,
                limit=limit + 1,  # +1 to exclude the reference itself
                similarity_threshold=similarity_threshold
            )
            
            # Convert results back to interactions
            similar_interactions = []
            for vector_id, score, payload in similar_results:
                # Skip if this is the reference interaction
                if payload.get("interaction_id") == reference_interaction.interaction_id:
                    continue
                
                # This would require looking up the full interaction from MongoDB
                # For now, create a simplified interaction from payload
                interaction = MemoryInteraction(
                    interaction_id=payload.get("interaction_id", vector_id),
                    user_id=payload.get("user_id", user_id),
                    session_id=payload.get("session_id"),
                    timestamp=datetime.fromisoformat(payload.get("timestamp", datetime.utcnow().isoformat())),
                    user_input=payload.get("content", "").split("Assistant:")[0].replace("User:", "").strip(),
                    ai_response=payload.get("content", "").split("Assistant:")[-1].strip() if "Assistant:" in payload.get("content", "") else "",
                    confidence_score=score
                )
                
                similar_interactions.append(interaction)
                
                if len(similar_interactions) >= limit:
                    break
            
            return similar_interactions
            
        except Exception as e:
            logger.error(f"Similar conversation search failed: {e}")
            return []
    
    # Analytics and Status
    
    def get_search_analytics(self) -> Dict[str, Any]:
        """Get search performance analytics"""
        return {
            "total_searches": self.stats["total_searches"],
            "search_breakdown": {
                "semantic": self.stats["semantic_searches"],
                "keyword": self.stats["keyword_searches"],
                "hybrid": self.stats["hybrid_searches"]
            },
            "performance": {
                "avg_search_time": self.stats["avg_search_time"],
                "total_search_time": self.stats["total_search_time"],
                "last_search": self.stats["last_search"]
            },
            "most_used_strategy": self._get_most_used_strategy()
        }
    
    def _get_most_used_strategy(self) -> str:
        """Get the most frequently used search strategy"""
        strategies = {
            "semantic": self.stats["semantic_searches"],
            "keyword": self.stats["keyword_searches"],
            "hybrid": self.stats["hybrid_searches"]
        }
        
        if not any(strategies.values()):
            return "none"
        
        return max(strategies.items(), key=lambda x: x[1])[0]
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on retrieval engine"""
        try:
            # Test basic search functionality
            test_result = await self.search(
                query="test query",
                user_id="test_user",
                search_strategy="hybrid",
                limit=1
            )
            
            return {
                "status": "healthy",
                "mongodb_connected": self.mongodb.is_connected,
                "qdrant_connected": self.qdrant.is_connected,
                "embedding_service_available": self.embedding_service is not None,
                "test_search_time": test_result.search_time,
                "analytics": self.get_search_analytics()
            }
            
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {
                "status": "unhealthy",
                "error": str(e),
                "mongodb_connected": self.mongodb.is_connected if self.mongodb else False,
                "qdrant_connected": self.qdrant.is_connected if self.qdrant else False,
                "embedding_service_available": self.embedding_service is not None
            }