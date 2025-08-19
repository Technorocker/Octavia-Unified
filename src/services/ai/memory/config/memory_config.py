"""
Memory System Configuration
Centralized configuration for OCTAVIA's memory system
"""

import os
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List


@dataclass
class MemoryConfig:
    """Configuration for the memory system"""
    
    # Database configuration
    mongodb_uri: str = field(default_factory=lambda: os.getenv(
        "MONGODB_URI", 
        "mongodb://technorocker:mongodb1@10.10.10.10:27017/"
    ))
    mongodb_database: str = field(default_factory=lambda: os.getenv(
        "OCTAVIA_MONGODB_DATABASE", 
        "octavia"
    ))
    
    qdrant_url: str = field(default_factory=lambda: os.getenv(
        "QDRANT_URL", 
        "http://10.10.10.10:6333"
    ))
    
    # User identification
    default_user_id: str = field(default_factory=lambda: os.getenv(
        "OCTAVIA_DEFAULT_USER_ID",
        "octavia_primary_user"
    ))
    
    # Memory limits and retention
    recent_memory_limit: int = field(default_factory=lambda: int(os.getenv(
        "OCTAVIA_MEMORY_RECENT_LIMIT", "20"
    )))
    context_token_limit: int = field(default_factory=lambda: int(os.getenv(
        "OCTAVIA_MEMORY_CONTEXT_TOKENS", "4000"
    )))
    memory_retention_days: int = field(default_factory=lambda: int(os.getenv(
        "OCTAVIA_MEMORY_RETENTION_DAYS", "30"
    )))
    
    # Embedding configuration
    embedding_model: str = field(default_factory=lambda: os.getenv(
        "OCTAVIA_EMBEDDING_MODEL",
        "nomic-embed-text:latest"
    ))
    embedding_provider: str = field(default_factory=lambda: os.getenv(
        "OCTAVIA_EMBEDDING_PROVIDER",
        "ollama"
    ))
    ollama_base_url: str = field(default_factory=lambda: os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434"
    ))
    
    # RAG configuration
    rag_similarity_threshold: float = field(default_factory=lambda: float(os.getenv(
        "OCTAVIA_RAG_SIMILARITY_THRESHOLD", "0.7"
    )))
    rag_max_results: int = field(default_factory=lambda: int(os.getenv(
        "OCTAVIA_RAG_MAX_RESULTS", "5"
    )))
    rag_search_strategy: str = field(default_factory=lambda: os.getenv(
        "OCTAVIA_RAG_SEARCH_STRATEGY", "hybrid"
    ))  # semantic, keyword, hybrid
    
    # Learning configuration  
    learning_enabled: bool = field(default_factory=lambda: os.getenv(
        "OCTAVIA_LEARNING_ENABLED", "true"
    ).lower() == "true")
    feedback_weight: float = field(default_factory=lambda: float(os.getenv(
        "OCTAVIA_FEEDBACK_WEIGHT", "0.8"
    )))
    adaptation_rate: float = field(default_factory=lambda: float(os.getenv(
        "OCTAVIA_ADAPTATION_RATE", "0.1"
    )))
    
    # Performance configuration
    max_concurrent_operations: int = field(default_factory=lambda: int(os.getenv(
        "OCTAVIA_MEMORY_MAX_CONCURRENT", "5"
    )))
    operation_timeout: float = field(default_factory=lambda: float(os.getenv(
        "OCTAVIA_MEMORY_TIMEOUT", "10.0"
    )))
    cache_size: int = field(default_factory=lambda: int(os.getenv(
        "OCTAVIA_MEMORY_CACHE_SIZE", "1000"
    )))
    
    # MongoDB collection names
    memory_collection: str = "memory"
    sessions_collection: str = "sessions"
    configs_collection: str = "configs"
    user_profiles_collection: str = "user_profiles"
    knowledge_base_collection: str = "knowledge_base"
    
    # Qdrant collection names
    conversation_vectors_collection: str = "octavia_conversations"
    knowledge_vectors_collection: str = "octavia_knowledge"
    user_context_vectors_collection: str = "octavia_user_context"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary"""
        return {
            "database": {
                "mongodb_uri": self.mongodb_uri,
                "mongodb_database": self.mongodb_database,
                "qdrant_url": self.qdrant_url
            },
            "user": {
                "default_user_id": self.default_user_id
            },
            "memory": {
                "recent_memory_limit": self.recent_memory_limit,
                "context_token_limit": self.context_token_limit,
                "memory_retention_days": self.memory_retention_days
            },
            "embedding": {
                "model": self.embedding_model,
                "provider": self.embedding_provider,
                "ollama_base_url": self.ollama_base_url
            },
            "rag": {
                "similarity_threshold": self.rag_similarity_threshold,
                "max_results": self.rag_max_results,
                "search_strategy": self.rag_search_strategy
            },
            "learning": {
                "enabled": self.learning_enabled,
                "feedback_weight": self.feedback_weight,
                "adaptation_rate": self.adaptation_rate
            },
            "performance": {
                "max_concurrent_operations": self.max_concurrent_operations,
                "operation_timeout": self.operation_timeout,
                "cache_size": self.cache_size
            }
        }
    
    def validate(self) -> bool:
        """Validate configuration settings"""
        errors = []
        
        # Check required settings
        if not self.mongodb_uri:
            errors.append("MongoDB URI is required")
        if not self.qdrant_url:
            errors.append("Qdrant URL is required")
        if not self.embedding_model:
            errors.append("Embedding model is required")
        
        # Check numeric ranges
        if self.recent_memory_limit < 1:
            errors.append("Recent memory limit must be positive")
        if self.context_token_limit < 100:
            errors.append("Context token limit too low")
        if self.rag_similarity_threshold < 0 or self.rag_similarity_threshold > 1:
            errors.append("RAG similarity threshold must be between 0 and 1")
        
        if errors:
            raise ValueError(f"Configuration validation failed: {', '.join(errors)}")
        
        return True


# Global configuration instance
_config_instance: Optional[MemoryConfig] = None

def get_memory_config() -> MemoryConfig:
    """Get global memory configuration instance"""
    global _config_instance
    if _config_instance is None:
        _config_instance = MemoryConfig()
        _config_instance.validate()
    return _config_instance


def update_memory_config(**kwargs) -> MemoryConfig:
    """Update global memory configuration"""
    global _config_instance
    _config_instance = MemoryConfig(**kwargs)
    _config_instance.validate()
    return _config_instance