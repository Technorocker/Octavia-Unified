"""
Embedding Service for OCTAVIA Memory System
Handles text embedding generation using Ollama and other providers
"""

import logging
import asyncio
from typing import List, Optional, Dict, Any, Union
from datetime import datetime
import time
import hashlib
from collections import OrderedDict

from ollama import AsyncClient as OllamaAsyncClient
from langchain_community.embeddings import OllamaEmbeddings

from ..config.memory_config import get_memory_config

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """Embedding generation specific errors"""
    pass


class EmbeddingService:
    """
    Service for generating text embeddings using various providers
    Supports Ollama local embeddings with caching for performance
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = get_memory_config()
        if config:
            # Override with custom config
            for key, value in config.items():
                setattr(self.config, key, value)
        
        self.provider = self.config.embedding_provider
        self.model = self.config.embedding_model
        self.ollama_client = None
        self.langchain_embedder = None
        
        # Embedding cache for performance
        self._cache: OrderedDict = OrderedDict()
        self._cache_max_size = 1000
        self._cache_hits = 0
        self._cache_misses = 0
        
        # Performance tracking
        self.stats = {
            "total_embeddings": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "total_time": 0.0,
            "avg_time": 0.0,
            "last_embedding": None
        }
        
        logger.debug(f"Initialized EmbeddingService with provider: {self.provider}, model: {self.model}")
    
    async def initialize(self) -> bool:
        """Initialize the embedding service"""
        try:
            if self.provider == "ollama":
                await self._initialize_ollama()
            elif self.provider == "langchain":
                await self._initialize_langchain()
            else:
                raise EmbeddingError(f"Unsupported embedding provider: {self.provider}")
            
            logger.info(f"EmbeddingService initialized with {self.provider} provider")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize EmbeddingService: {e}")
            raise EmbeddingError(f"Initialization failed: {e}")
    
    async def _initialize_ollama(self):
        """Initialize Ollama embedding client"""
        try:
            self.ollama_client = OllamaAsyncClient(host=self.config.ollama_base_url)
            
            # Test if model is available
            await self._ensure_model_available()
            
            logger.debug("Ollama embedding client initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize Ollama client: {e}")
            raise
    
    async def _initialize_langchain(self):
        """Initialize LangChain embedding client"""
        try:
            self.langchain_embedder = OllamaEmbeddings(
                base_url=self.config.ollama_base_url,
                model=self.model
            )
            
            logger.debug("LangChain Ollama embedder initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize LangChain embedder: {e}")
            raise
    
    async def _ensure_model_available(self):
        """Ensure embedding model is available in Ollama"""
        try:
            # List available models
            models = await self.ollama_client.list()
            
            # Handle different response formats
            if 'models' in models:
                model_names = []
                for model in models['models']:
                    # Handle different model object structures
                    if isinstance(model, dict):
                        model_name = model.get('name', model.get('model', ''))
                    else:
                        model_name = getattr(model, 'name', getattr(model, 'model', ''))
                    
                    if model_name:
                        model_names.append(model_name)
            else:
                model_names = []
            
            # Check if our model is available
            if self.model not in model_names:
                logger.warning(f"Embedding model '{self.model}' not found. Available models: {model_names}")
                # Try to pull the model
                logger.info(f"Attempting to pull embedding model: {self.model}")
                try:
                    await self.ollama_client.pull(self.model)
                    logger.info(f"Successfully pulled embedding model: {self.model}")
                except Exception as pull_error:
                    logger.warning(f"Failed to pull model {self.model}: {pull_error}")
                    logger.info(f"Continuing with available models: {model_names}")
            
        except Exception as e:
            logger.error(f"Failed to ensure model availability: {e}")
            # Don't raise - allow fallback to continue testing
            logger.warning("Continuing without model validation")
    
    async def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text"""
        try:
            # Check cache first
            cache_key = self._get_cache_key(text)
            if cache_key in self._cache:
                self._cache_hits += 1
                self.stats["cache_hits"] += 1
                
                # Move to end (LRU)
                embedding = self._cache.pop(cache_key)
                self._cache[cache_key] = embedding
                
                logger.debug("Embedding retrieved from cache")
                return embedding
            
            # Generate new embedding
            start_time = time.time()
            
            if self.provider == "ollama":
                embedding = await self._generate_ollama_embedding(text)
            elif self.provider == "langchain":
                embedding = await self._generate_langchain_embedding(text)
            else:
                raise EmbeddingError(f"Unsupported provider: {self.provider}")
            
            generation_time = time.time() - start_time
            
            # Update statistics
            self._cache_misses += 1
            self.stats["cache_misses"] += 1
            self.stats["total_embeddings"] += 1
            self.stats["total_time"] += generation_time
            self.stats["avg_time"] = self.stats["total_time"] / self.stats["total_embeddings"]
            self.stats["last_embedding"] = datetime.utcnow().isoformat()
            
            # Cache the embedding
            self._cache_embedding(cache_key, embedding)
            
            logger.debug(f"Generated embedding in {generation_time:.3f}s")
            return embedding
            
        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            raise EmbeddingError(f"Embedding generation failed: {e}")
    
    async def _generate_ollama_embedding(self, text: str) -> List[float]:
        """Generate embedding using Ollama client"""
        try:
            response = await self.ollama_client.embeddings(
                model=self.model,
                prompt=text
            )
            
            return response['embedding']
            
        except Exception as e:
            logger.error(f"Ollama embedding generation failed: {e}")
            raise
    
    async def _generate_langchain_embedding(self, text: str) -> List[float]:
        """Generate embedding using LangChain"""
        try:
            # LangChain embedder is not async, so run in executor
            loop = asyncio.get_event_loop()
            embedding = await loop.run_in_executor(
                None, 
                self.langchain_embedder.embed_query,
                text
            )
            
            return embedding
            
        except Exception as e:
            logger.error(f"LangChain embedding generation failed: {e}")
            raise
    
    async def generate_embeddings_batch(
        self, 
        texts: List[str],
        batch_size: int = 10
    ) -> List[List[float]]:
        """Generate embeddings for multiple texts in batches"""
        try:
            embeddings = []
            
            # Process in batches to avoid overwhelming the service
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                batch_embeddings = []
                
                # Generate embeddings concurrently within batch
                tasks = [self.generate_embedding(text) for text in batch_texts]
                batch_results = await asyncio.gather(*tasks, return_exceptions=True)
                
                for result in batch_results:
                    if isinstance(result, Exception):
                        logger.error(f"Batch embedding failed: {result}")
                        # Use zero vector as fallback
                        batch_embeddings.append([0.0] * 768)  # Default dimension
                    else:
                        batch_embeddings.append(result)
                
                embeddings.extend(batch_embeddings)
                
                # Small delay between batches
                if i + batch_size < len(texts):
                    await asyncio.sleep(0.1)
            
            logger.debug(f"Generated {len(embeddings)} embeddings in batches")
            return embeddings
            
        except Exception as e:
            logger.error(f"Batch embedding generation failed: {e}")
            raise EmbeddingError(f"Batch embedding failed: {e}")
    
    async def embed_conversation_interaction(
        self,
        user_input: str,
        ai_response: str,
        context: str = ""
    ) -> List[float]:
        """Generate embedding for conversation interaction"""
        try:
            # Combine user input and AI response for comprehensive embedding
            combined_text = f"User: {user_input}\nAssistant: {ai_response}"
            
            # Add context if available
            if context:
                combined_text = f"Context: {context}\n{combined_text}"
            
            return await self.generate_embedding(combined_text)
            
        except Exception as e:
            logger.error(f"Failed to embed conversation interaction: {e}")
            raise
    
    async def embed_knowledge_document(
        self,
        title: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[float]:
        """Generate embedding for knowledge document"""
        try:
            # Combine title and content for comprehensive embedding
            combined_text = f"Title: {title}\nContent: {content}"
            
            # Add metadata if available
            if metadata:
                metadata_text = " ".join([f"{k}: {v}" for k, v in metadata.items()])
                combined_text += f"\nMetadata: {metadata_text}"
            
            return await self.generate_embedding(combined_text)
            
        except Exception as e:
            logger.error(f"Failed to embed knowledge document: {e}")
            raise
    
    # Cache Management
    
    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text"""
        # Use model name and text hash for cache key
        text_hash = hashlib.md5(text.encode('utf-8')).hexdigest()
        return f"{self.model}:{text_hash}"
    
    def _cache_embedding(self, cache_key: str, embedding: List[float]):
        """Cache an embedding with LRU eviction"""
        # Add to cache
        self._cache[cache_key] = embedding
        
        # Evict oldest if cache is full
        if len(self._cache) > self._cache_max_size:
            # Remove oldest item (first item in OrderedDict)
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]
    
    def clear_cache(self):
        """Clear embedding cache"""
        cleared_count = len(self._cache)
        self._cache.clear()
        logger.debug(f"Cleared {cleared_count} embeddings from cache")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """Get cache information"""
        total_requests = self._cache_hits + self._cache_misses
        hit_rate = self._cache_hits / total_requests if total_requests > 0 else 0
        
        return {
            "cache_size": len(self._cache),
            "max_cache_size": self._cache_max_size,
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "hit_rate": hit_rate,
            "utilization": len(self._cache) / self._cache_max_size
        }
    
    # Service Management
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on embedding service"""
        try:
            # Test embedding generation
            test_text = "This is a test embedding."
            start_time = time.time()
            
            embedding = await self.generate_embedding(test_text)
            
            response_time = time.time() - start_time
            
            return {
                "status": "healthy",
                "provider": self.provider,
                "model": self.model,
                "embedding_dimension": len(embedding),
                "test_response_time": response_time,
                "cache_info": self.get_cache_info(),
                "stats": self.stats
            }
            
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {
                "status": "unhealthy",
                "error": str(e),
                "provider": self.provider,
                "model": self.model
            }
    
    def get_service_status(self) -> Dict[str, Any]:
        """Get comprehensive service status"""
        return {
            "provider": self.provider,
            "model": self.model,
            "ollama_base_url": self.config.ollama_base_url,
            "cache_info": self.get_cache_info(),
            "statistics": self.stats,
            "initialized": self.ollama_client is not None or self.langchain_embedder is not None
        }