"""
OCTAVIA Enterprise Memory System
Multi-layered memory and RAG system with MongoDB and Qdrant integration
"""

from .memory_manager import MemoryManager, MemoryManagerError
from .schemas.memory_schemas import (
    MemoryInteraction,
    ConversationThread, 
    UserProfile,
    MemoryContext,
    RAGResult
)

__version__ = "1.0.0"
__all__ = [
    "MemoryManager", 
    "MemoryManagerError",
    "MemoryInteraction",
    "ConversationThread",
    "UserProfile", 
    "MemoryContext",
    "RAGResult"
]