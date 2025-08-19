"""
Memory-Enhanced AI Engine for OCTAVIA
Integrates the memory system with AI processing for context-aware responses
"""

import asyncio
import logging
import time
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

from .ai_engine import AIEngine, AIResponse, AIEngineConfig
from .memory.memory_manager import MemoryManager, create_memory_manager
from .memory.schemas.memory_schemas import InteractionType, MemoryContext

logger = logging.getLogger(__name__)


@dataclass
class MemoryEnhancedResponse(AIResponse):
    """Enhanced AI response with memory context information"""
    memory_context_used: bool = False
    context_token_count: int = 0
    rag_results_count: int = 0
    user_preferences_applied: bool = False
    learning_feedback_id: Optional[str] = None


class MemoryEnhancedAIEngine:
    """
    Memory-enhanced AI Engine that provides context-aware responses
    Combines the base AI Engine with the OCTAVIA memory system
    """
    
    def __init__(self, config: Optional[AIEngineConfig] = None):
        self.config = config
        
        # Core AI Engine
        self.ai_engine: Optional[AIEngine] = None
        
        # Memory system
        self.memory_manager: Optional[MemoryManager] = None
        
        # State
        self.is_initialized = False
        
        # Enhanced performance tracking
        self.enhanced_stats = {
            "total_memory_enhanced_queries": 0,
            "context_improved_responses": 0,
            "rag_enhanced_responses": 0,
            "learning_adaptations": 0,
            "avg_context_relevance": 0.0,
            "memory_system_latency": 0.0
        }
        
        logger.debug("Initialized MemoryEnhancedAIEngine")
    
    async def initialize(self) -> bool:
        """Initialize the memory-enhanced AI engine"""
        try:
            logger.info("Initializing Memory-Enhanced AI Engine...")
            
            # Initialize base AI Engine
            self.ai_engine = AIEngine(self.config)
            if not await self.ai_engine.initialize():
                raise Exception("Base AI Engine initialization failed")
            
            # Initialize memory system
            self.memory_manager = await create_memory_manager()
            
            # Validate integration
            await self._validate_integration()
            
            self.is_initialized = True
            logger.info("Memory-Enhanced AI Engine initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Memory-Enhanced AI Engine initialization failed: {e}")
            return False
    
    async def _validate_integration(self):
        """Validate that memory and AI systems work together"""
        try:
            # Test memory system
            memory_health = await self.memory_manager.health_check()
            if memory_health["status"] != "healthy":
                logger.warning("Memory system health check failed, but continuing")
            
            # Test AI engine
            ai_health = self.ai_engine.get_health_status()
            if not ai_health["ready"]:
                raise Exception("AI Engine not ready")
            
            logger.debug("Memory-AI integration validation passed")
            
        except Exception as e:
            logger.error(f"Integration validation failed: {e}")
            raise
    
    async def process_query(
        self,
        query: str,
        user_id: str = None,
        session_id: str = None,
        timeout: Optional[float] = None,
        interaction_type: InteractionType = InteractionType.QUERY,
        use_memory: bool = True,
        memory_strategy: str = "hybrid",
        max_context_tokens: int = None,
        learn_from_interaction: bool = True
    ) -> MemoryEnhancedResponse:
        """
        Process query with memory-enhanced context
        
        Args:
            query: User input query
            user_id: User identifier (uses default if None)
            session_id: Session identifier (creates new if None)
            timeout: Processing timeout
            interaction_type: Type of interaction
            use_memory: Whether to use memory context
            memory_strategy: Memory search strategy ("semantic", "keyword", "hybrid")
            max_context_tokens: Maximum context tokens
            learn_from_interaction: Whether to store interaction for learning
        """
        if not self.is_initialized:
            raise Exception("Memory-Enhanced AI Engine not initialized")
        
        start_time = time.time()
        memory_start_time = start_time
        
        try:
            # Get user ID from config if not provided
            if not user_id:
                user_id = self.memory_manager.config.default_user_id
            
            # Build memory context if requested
            memory_context = None
            if use_memory:
                memory_context = await self.memory_manager.get_context(
                    query=query,
                    user_id=user_id,
                    session_id=session_id,
                    max_tokens=max_context_tokens,
                    include_rag=True,
                    search_strategy=memory_strategy
                )
                
            memory_time = time.time() - memory_start_time
            
            # Build enhanced prompt with memory context
            enhanced_prompt = self._build_memory_enhanced_prompt(query, memory_context)
            
            # Process with base AI engine
            ai_start_time = time.time()
            base_response = await self.ai_engine.process_query(
                enhanced_prompt,
                timeout=timeout
            )
            ai_time = time.time() - ai_start_time
            
            # Create enhanced response
            enhanced_response = MemoryEnhancedResponse(
                content=base_response.content,
                confidence=base_response.confidence,
                processing_time=base_response.processing_time,
                source=f"memory_enhanced_{base_response.source}",
                metadata=base_response.metadata.copy(),
                memory_context_used=memory_context is not None,
                context_token_count=memory_context.context_token_count if memory_context else 0,
                rag_results_count=len(memory_context.retrieved_context) if memory_context else 0,
                user_preferences_applied=bool(memory_context and memory_context.user_preferences)
            )
            
            # Store interaction for learning if requested
            if learn_from_interaction:
                interaction_id = await self._store_interaction(
                    user_input=query,
                    ai_response=enhanced_response.content,
                    user_id=user_id,
                    session_id=session_id,
                    interaction_type=interaction_type,
                    response_time=enhanced_response.processing_time,
                    model_used=enhanced_response.metadata.get("model", ""),
                    confidence_score=enhanced_response.confidence,
                    context_used=memory_context.retrieved_context if memory_context else []
                )
                enhanced_response.learning_feedback_id = interaction_id
            
            # Update statistics
            self._update_enhanced_stats(enhanced_response, memory_time, ai_time)
            
            total_time = time.time() - start_time
            logger.debug(f"Memory-enhanced query processed in {total_time:.3f}s (memory: {memory_time:.3f}s, AI: {ai_time:.3f}s)")
            
            return enhanced_response
            
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"Memory-enhanced query processing failed after {processing_time:.3f}s: {e}")
            
            # Fallback to base AI engine
            try:
                fallback_response = await self.ai_engine.process_query(query, timeout)
                return MemoryEnhancedResponse(
                    content=fallback_response.content,
                    confidence=fallback_response.confidence * 0.8,  # Reduce confidence for fallback
                    processing_time=fallback_response.processing_time,
                    source=f"fallback_{fallback_response.source}",
                    metadata={"error": str(e), **fallback_response.metadata},
                    memory_context_used=False
                )
            except Exception as fallback_error:
                logger.error(f"Fallback also failed: {fallback_error}")
                return MemoryEnhancedResponse(
                    content=f"I apologize, but I encountered an error processing your request: {str(e)}",
                    confidence=0.0,
                    processing_time=processing_time,
                    source="error_handler",
                    metadata={"error": str(e), "fallback_error": str(fallback_error)},
                    memory_context_used=False
                )
    
    def _build_memory_enhanced_prompt(
        self,
        query: str,
        memory_context: Optional[MemoryContext]
    ) -> str:
        """Build enhanced prompt with memory context"""
        try:
            if not memory_context:
                return f"As an AI assistant, please respond to: {query}"
            
            # Build context-aware prompt
            prompt_parts = []
            
            # Add context information
            context_text = memory_context.get_context_text()
            if context_text:
                prompt_parts.append("Context and Memory:")
                prompt_parts.append(context_text)
                prompt_parts.append("")  # Empty line separator
            
            # Add user preferences guidance
            if memory_context.user_preferences:
                prefs = memory_context.user_preferences
                guidance_parts = []
                
                if memory_context.communication_style:
                    guidance_parts.append(f"communication style: {memory_context.communication_style}")
                
                if "response_length" in prefs:
                    guidance_parts.append(f"preferred response length: {prefs['response_length']}")
                
                if "detail_level" in prefs:
                    guidance_parts.append(f"detail level: {prefs['detail_level']}")
                
                if guidance_parts:
                    prompt_parts.append(f"User preferences: {', '.join(guidance_parts)}")
                    prompt_parts.append("")
            
            # Add the actual query
            prompt_parts.append(f"User query: {query}")
            prompt_parts.append("")
            prompt_parts.append("Please provide a helpful response based on the context and user preferences above.")
            
            return "\n".join(prompt_parts)
            
        except Exception as e:
            logger.error(f"Failed to build enhanced prompt: {e}")
            return f"As an AI assistant, please respond to: {query}"
    
    async def _store_interaction(
        self,
        user_input: str,
        ai_response: str,
        user_id: str,
        session_id: Optional[str],
        interaction_type: InteractionType,
        response_time: float,
        model_used: str,
        confidence_score: float,
        context_used: List[str]
    ) -> str:
        """Store interaction in memory system"""
        try:
            return await self.memory_manager.store_interaction(
                user_input=user_input,
                ai_response=ai_response,
                user_id=user_id,
                session_id=session_id,
                interaction_type=interaction_type,
                response_time=response_time,
                model_used=model_used,
                confidence_score=confidence_score,
                context_used=context_used
            )
        except Exception as e:
            logger.error(f"Failed to store interaction: {e}")
            return ""
    
    def _update_enhanced_stats(
        self,
        response: MemoryEnhancedResponse,
        memory_time: float,
        ai_time: float
    ):
        """Update enhanced statistics"""
        self.enhanced_stats["total_memory_enhanced_queries"] += 1
        
        if response.memory_context_used:
            self.enhanced_stats["context_improved_responses"] += 1
        
        if response.rag_results_count > 0:
            self.enhanced_stats["rag_enhanced_responses"] += 1
        
        if response.user_preferences_applied:
            self.enhanced_stats["learning_adaptations"] += 1
        
        # Update average memory system latency
        old_avg = self.enhanced_stats["memory_system_latency"]
        count = self.enhanced_stats["total_memory_enhanced_queries"]
        self.enhanced_stats["memory_system_latency"] = (
            old_avg * (count - 1) + memory_time
        ) / count
    
    # Learning and Feedback Methods
    
    async def record_feedback(
        self,
        interaction_id: str,
        feedback: str,
        satisfaction_score: Optional[float] = None
    ) -> bool:
        """Record user feedback for learning"""
        try:
            return await self.memory_manager.record_feedback(
                interaction_id=interaction_id,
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
            return await self.memory_manager.update_user_preferences(
                preferences=preferences,
                user_id=user_id
            )
        except Exception as e:
            logger.error(f"Failed to update user preferences: {e}")
            return False
    
    async def search_memory(
        self,
        query: str,
        user_id: str = None,
        search_strategy: str = "hybrid",
        limit: int = 10
    ) -> Dict[str, Any]:
        """Search memory for relevant information"""
        try:
            rag_result = await self.memory_manager.search_memory(
                query=query,
                user_id=user_id,
                search_strategy=search_strategy,
                limit=limit
            )
            
            return {
                "query": rag_result.query,
                "results": [
                    {
                        "content": context,
                        "source": source,
                        "relevance": score
                    }
                    for context, source, score in zip(
                        rag_result.retrieved_contexts,
                        rag_result.context_sources,
                        rag_result.relevance_scores
                    )
                ],
                "search_time": rag_result.search_time,
                "strategy": rag_result.search_strategy,
                "total_found": rag_result.total_candidates
            }
            
        except Exception as e:
            logger.error(f"Memory search failed: {e}")
            return {"error": str(e), "query": query, "results": []}
    
    # Session Management
    
    async def create_session(self, user_id: str = None) -> str:
        """Create a new conversation session"""
        try:
            return await self.memory_manager.create_session(user_id)
        except Exception as e:
            logger.error(f"Failed to create session: {e}")
            import uuid
            return str(uuid.uuid4())  # Fallback session ID
    
    async def end_session(self, session_id: str):
        """End a conversation session"""
        try:
            await self.memory_manager.end_session(session_id)
        except Exception as e:
            logger.error(f"Failed to end session: {e}")
    
    # Status and Health
    
    async def get_enhanced_health_status(self) -> Dict[str, Any]:
        """Get comprehensive health status including memory system"""
        try:
            # Get base AI engine status
            base_status = self.ai_engine.get_health_status()
            
            # Get memory system status
            memory_status = await self.memory_manager.get_system_status()
            memory_health = await self.memory_manager.health_check()
            
            return {
                "status": "healthy" if (base_status["ready"] and memory_health["status"] == "healthy") else "degraded",
                "ai_engine": base_status,
                "memory_system": {
                    "status": memory_health["status"],
                    "overall_score": memory_health["overall_score"],
                    "components": memory_health["components"],
                    "system_stats": memory_status
                },
                "enhanced_stats": self.enhanced_stats,
                "integration": {
                    "memory_enhanced_queries": self.enhanced_stats["total_memory_enhanced_queries"],
                    "context_usage_rate": (
                        self.enhanced_stats["context_improved_responses"] / 
                        max(1, self.enhanced_stats["total_memory_enhanced_queries"])
                    ),
                    "rag_usage_rate": (
                        self.enhanced_stats["rag_enhanced_responses"] / 
                        max(1, self.enhanced_stats["total_memory_enhanced_queries"])
                    ),
                    "avg_memory_latency": self.enhanced_stats["memory_system_latency"]
                }
            }
            
        except Exception as e:
            logger.error(f"Failed to get enhanced health status: {e}")
            return {
                "status": "unhealthy",
                "error": str(e),
                "ai_engine": self.ai_engine.get_health_status() if self.ai_engine else {},
                "memory_system": {"status": "unknown"}
            }
    
    async def cleanup_old_data(self, days: int = None) -> Dict[str, Any]:
        """Clean up old memory data"""
        try:
            return await self.memory_manager.cleanup_old_data(days)
        except Exception as e:
            logger.error(f"Cleanup failed: {e}")
            return {"error": str(e)}
    
    async def shutdown(self):
        """Graceful shutdown of enhanced AI engine"""
        try:
            logger.info("Shutting down Memory-Enhanced AI Engine...")
            
            if self.memory_manager:
                await self.memory_manager.shutdown()
            
            if self.ai_engine:
                await self.ai_engine.shutdown()
            
            self.is_initialized = False
            logger.info("Memory-Enhanced AI Engine shutdown complete")
            
        except Exception as e:
            logger.error(f"Error during enhanced AI engine shutdown: {e}")


# Factory function for easy instantiation
async def create_memory_enhanced_ai_engine(
    config: Optional[AIEngineConfig] = None
) -> MemoryEnhancedAIEngine:
    """Create and initialize memory-enhanced AI engine"""
    engine = MemoryEnhancedAIEngine(config)
    
    if await engine.initialize():
        return engine
    else:
        raise Exception("Failed to initialize Memory-Enhanced AI Engine")