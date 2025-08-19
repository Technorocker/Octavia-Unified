"""
Memory System Data Schemas
Defines data models for OCTAVIA's multi-layered memory system
"""

from datetime import datetime
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field
from enum import Enum
import uuid


class InteractionType(Enum):
    """Types of user-AI interactions"""
    VOICE_COMMAND = "voice_command"
    CHAT = "chat" 
    QUERY = "query"
    TASK_REQUEST = "task_request"


class MemoryLevel(Enum):
    """Memory storage levels"""
    WORKING = "working"        # Recent memory (in-memory)
    CONVERSATION = "conversation"  # Session-based storage
    LONG_TERM = "long_term"   # Persistent learning storage


@dataclass
class MemoryInteraction:
    """Individual interaction stored in memory"""
    interaction_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str = "octavia_primary_user"
    session_id: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.utcnow)
    
    # Interaction content
    user_input: str = ""
    ai_response: str = ""
    interaction_type: InteractionType = InteractionType.QUERY
    
    # Context and metadata
    context_used: List[str] = field(default_factory=list)
    response_time: float = 0.0
    model_used: str = ""
    confidence_score: float = 0.0
    
    # Learning data
    feedback: Optional[str] = None  # "positive", "negative", or None
    user_satisfaction: Optional[float] = None  # 0.0 to 1.0
    
    # Vector data
    vector_id: Optional[str] = None
    embedding_model: str = "nomic-embed-text"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to MongoDB document"""
        return {
            "interaction_id": self.interaction_id,
            "user_id": self.user_id, 
            "session_id": self.session_id,
            "timestamp": self.timestamp,
            "interaction": {
                "user_input": self.user_input,
                "ai_response": self.ai_response,
                "type": self.interaction_type.value
            },
            "metadata": {
                "context_used": self.context_used,
                "response_time": self.response_time,
                "model_used": self.model_used,
                "confidence_score": self.confidence_score,
                "feedback": self.feedback,
                "user_satisfaction": self.user_satisfaction
            },
            "vector_data": {
                "vector_id": self.vector_id,
                "embedding_model": self.embedding_model
            }
        }


@dataclass  
class ConversationThread:
    """Conversation thread containing multiple interactions"""
    thread_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str = "octavia_primary_user" 
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    started_at: datetime = field(default_factory=datetime.utcnow)
    last_activity: datetime = field(default_factory=datetime.utcnow)
    
    # Thread content
    interactions: List[MemoryInteraction] = field(default_factory=list)
    summary: str = ""
    topic_tags: List[str] = field(default_factory=list)
    
    # Thread metadata
    total_interactions: int = 0
    avg_response_time: float = 0.0
    user_satisfaction_avg: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to MongoDB document"""
        return {
            "thread_id": self.thread_id,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "started_at": self.started_at,
            "last_activity": self.last_activity,
            "thread_data": {
                "interactions": [interaction.to_dict() for interaction in self.interactions],
                "summary": self.summary,
                "topic_tags": self.topic_tags
            },
            "metrics": {
                "total_interactions": self.total_interactions,
                "avg_response_time": self.avg_response_time, 
                "user_satisfaction_avg": self.user_satisfaction_avg
            }
        }


@dataclass
class UserProfile:
    """User profile for personalization and learning"""
    user_id: str = "octavia_primary_user"
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    
    # User preferences
    preferences: Dict[str, Any] = field(default_factory=dict)
    communication_style: str = "balanced"  # concise, detailed, balanced
    preferred_response_length: str = "medium"  # short, medium, long
    
    # Behavioral patterns
    behavioral_patterns: Dict[str, Any] = field(default_factory=dict)
    common_topics: List[str] = field(default_factory=list)
    interaction_frequency: Dict[str, int] = field(default_factory=dict)
    
    # Learning data
    learning_data: Dict[str, Any] = field(default_factory=dict)
    successful_patterns: List[str] = field(default_factory=list)
    failed_patterns: List[str] = field(default_factory=list)
    
    # Statistics
    total_interactions: int = 0
    avg_satisfaction: float = 0.0
    last_active: datetime = field(default_factory=datetime.utcnow)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to MongoDB document"""
        return {
            "user_id": self.user_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "profile": {
                "preferences": self.preferences,
                "communication_style": self.communication_style,
                "preferred_response_length": self.preferred_response_length
            },
            "behavioral_data": {
                "patterns": self.behavioral_patterns,
                "common_topics": self.common_topics,
                "interaction_frequency": self.interaction_frequency
            },
            "learning": {
                "data": self.learning_data,
                "successful_patterns": self.successful_patterns,
                "failed_patterns": self.failed_patterns
            },
            "statistics": {
                "total_interactions": self.total_interactions,
                "avg_satisfaction": self.avg_satisfaction,
                "last_active": self.last_active
            }
        }


@dataclass
class MemoryContext:
    """Assembled memory context for AI processing"""
    user_id: str = "octavia_primary_user"
    session_id: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.utcnow)
    
    # Recent context (working memory)
    recent_interactions: List[MemoryInteraction] = field(default_factory=list)
    
    # Conversation context
    conversation_summary: str = ""
    current_topic: str = ""
    topic_tags: List[str] = field(default_factory=list)
    
    # Retrieved context (RAG)
    retrieved_context: List[str] = field(default_factory=list)
    context_sources: List[str] = field(default_factory=list)
    relevance_scores: List[float] = field(default_factory=list)
    
    # User context
    user_preferences: Dict[str, Any] = field(default_factory=dict)
    communication_style: str = "balanced"
    
    # Context metadata
    context_token_count: int = 0
    max_tokens: int = 4000
    truncated: bool = False
    
    def get_context_text(self) -> str:
        """Generate formatted context text for AI prompt"""
        context_parts = []
        
        # Add conversation summary if available
        if self.conversation_summary:
            context_parts.append(f"Conversation Summary: {self.conversation_summary}")
        
        # Add current topic
        if self.current_topic:
            context_parts.append(f"Current Topic: {self.current_topic}")
        
        # Add recent interactions
        if self.recent_interactions:
            context_parts.append("Recent Conversation:")
            for interaction in self.recent_interactions[-5:]:  # Last 5 interactions
                context_parts.append(f"User: {interaction.user_input}")
                context_parts.append(f"Assistant: {interaction.ai_response}")
        
        # Add retrieved context
        if self.retrieved_context:
            context_parts.append("Relevant Information:")
            for ctx in self.retrieved_context:
                context_parts.append(ctx)
        
        # Add user preferences
        if self.user_preferences:
            prefs = ", ".join([f"{k}: {v}" for k, v in self.user_preferences.items()])
            context_parts.append(f"User Preferences: {prefs}")
        
        return "\n\n".join(context_parts)


@dataclass
class RAGResult:
    """Result from RAG retrieval operation"""
    query: str
    retrieved_contexts: List[str] = field(default_factory=list)
    context_sources: List[str] = field(default_factory=list)  
    relevance_scores: List[float] = field(default_factory=list)
    
    # Search metadata
    search_time: float = 0.0
    total_candidates: int = 0
    returned_count: int = 0
    search_strategy: str = "hybrid"  # semantic, keyword, hybrid
    
    # Vector search details
    embedding_model: str = "nomic-embed-text"
    similarity_threshold: float = 0.7
    
    def get_best_contexts(self, top_k: int = 3) -> List[str]:
        """Get top-k most relevant contexts"""
        if not self.retrieved_contexts:
            return []
        
        # Sort by relevance scores
        scored_contexts = list(zip(self.retrieved_contexts, self.relevance_scores))
        scored_contexts.sort(key=lambda x: x[1], reverse=True)
        
        return [ctx for ctx, score in scored_contexts[:top_k]]