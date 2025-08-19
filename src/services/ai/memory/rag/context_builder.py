"""
Context Builder for OCTAVIA Memory System
Assembles intelligent context from memory stores and RAG results
"""

import logging
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any, Tuple
import re

from ..schemas.memory_schemas import (
    MemoryContext, MemoryInteraction, RAGResult, UserProfile
)
from ..config.memory_config import get_memory_config

logger = logging.getLogger(__name__)


class ContextBuilderError(Exception):
    """Context builder specific errors"""
    pass


class ContextBuilder:
    """
    Intelligent context assembly for AI processing
    Combines recent memory, conversation history, and RAG results
    """
    
    def __init__(self):
        self.config = get_memory_config()
        
        # Token estimation (rough approximation: 4 chars per token)
        self.chars_per_token = 4
        
        # Context section weights for prioritization
        self.section_weights = {
            "recent_interactions": 0.4,
            "retrieved_context": 0.3,
            "conversation_summary": 0.15,
            "user_preferences": 0.1,
            "topic_context": 0.05
        }
        
        # Performance tracking
        self.stats = {
            "contexts_built": 0,
            "avg_context_tokens": 0,
            "truncations": 0,
            "avg_build_time": 0.0,
            "total_build_time": 0.0
        }
        
        logger.debug("Initialized ContextBuilder")
    
    def build_context(
        self,
        user_id: str,
        current_query: str,
        recent_interactions: List[MemoryInteraction],
        rag_results: Optional[RAGResult] = None,
        user_profile: Optional[UserProfile] = None,
        session_id: Optional[str] = None,
        max_tokens: Optional[int] = None,
        conversation_summary: str = "",
        current_topic: str = ""
    ) -> MemoryContext:
        """
        Build comprehensive memory context for AI processing
        
        Args:
            user_id: User identifier
            current_query: Current user query/input
            recent_interactions: Recent conversation interactions
            rag_results: Retrieved augmentation results
            user_profile: User profile with preferences
            session_id: Optional session identifier
            max_tokens: Maximum token limit for context
            conversation_summary: Summary of conversation so far
            current_topic: Current conversation topic
        """
        start_time = datetime.utcnow()
        
        try:
            max_tokens = max_tokens or self.config.context_token_limit
            
            # Initialize context object
            context = MemoryContext(
                user_id=user_id,
                session_id=session_id,
                recent_interactions=recent_interactions,
                conversation_summary=conversation_summary,
                current_topic=current_topic,
                max_tokens=max_tokens
            )
            
            # Add RAG results if available
            if rag_results:
                context.retrieved_context = rag_results.get_best_contexts(top_k=5)
                context.context_sources = rag_results.context_sources[:5]
                context.relevance_scores = rag_results.relevance_scores[:5]
            
            # Add user preferences if available
            if user_profile:
                context.user_preferences = user_profile.preferences.copy()
                context.communication_style = user_profile.communication_style
                
                # Add topic tags from user's common topics
                context.topic_tags.extend(user_profile.common_topics[:5])
            
            # Extract topic tags from current query
            query_topics = self._extract_topics_from_text(current_query)
            context.topic_tags.extend(query_topics)
            
            # Remove duplicates from topic tags
            context.topic_tags = list(set(context.topic_tags))
            
            # Build and optimize context text
            context = self._optimize_context_for_tokens(context, max_tokens)
            
            # Update statistics
            build_time = (datetime.utcnow() - start_time).total_seconds()
            self._update_stats(context, build_time)
            
            logger.debug(f"Built context with {context.context_token_count} tokens in {build_time:.3f}s")
            return context
            
        except Exception as e:
            logger.error(f"Failed to build context: {e}")
            raise ContextBuilderError(f"Context building failed: {e}")
    
    def _optimize_context_for_tokens(
        self,
        context: MemoryContext,
        max_tokens: int
    ) -> MemoryContext:
        """Optimize context to fit within token limit"""
        try:
            # Build sections with priorities
            sections = self._build_context_sections(context)
            
            # Estimate initial token count
            total_text = "\n\n".join(sections.values())
            estimated_tokens = len(total_text) // self.chars_per_token
            
            context.context_token_count = estimated_tokens
            
            # If within limit, we're done
            if estimated_tokens <= max_tokens:
                context.truncated = False
                return context
            
            # Need to truncate - prioritize sections
            context.truncated = True
            self.stats["truncations"] += 1
            
            # Truncate sections based on priority
            optimized_sections = self._truncate_sections(sections, max_tokens)
            
            # Rebuild context with optimized sections
            context = self._rebuild_context_from_sections(context, optimized_sections)
            
            # Recalculate token count
            final_text = "\n\n".join(optimized_sections.values())
            context.context_token_count = len(final_text) // self.chars_per_token
            
            logger.debug(f"Optimized context from {estimated_tokens} to {context.context_token_count} tokens")
            return context
            
        except Exception as e:
            logger.error(f"Failed to optimize context: {e}")
            return context
    
    def _build_context_sections(self, context: MemoryContext) -> Dict[str, str]:
        """Build individual context sections"""
        sections = {}
        
        # 1. Conversation Summary
        if context.conversation_summary:
            sections["conversation_summary"] = f"Conversation Summary: {context.conversation_summary}"
        
        # 2. Current Topic
        if context.current_topic:
            sections["current_topic"] = f"Current Topic: {context.current_topic}"
        
        # 3. Recent Interactions
        if context.recent_interactions:
            recent_text = self._format_recent_interactions(context.recent_interactions)
            sections["recent_interactions"] = f"Recent Conversation:\n{recent_text}"
        
        # 4. Retrieved Context (RAG)
        if context.retrieved_context:
            retrieved_text = self._format_retrieved_context(
                context.retrieved_context,
                context.context_sources,
                context.relevance_scores
            )
            sections["retrieved_context"] = f"Relevant Information:\n{retrieved_text}"
        
        # 5. User Preferences
        if context.user_preferences:
            prefs_text = self._format_user_preferences(context.user_preferences, context.communication_style)
            sections["user_preferences"] = f"User Preferences: {prefs_text}"
        
        # 6. Topic Context
        if context.topic_tags:
            topics_text = ", ".join(context.topic_tags[:10])  # Limit to top 10
            sections["topic_context"] = f"Related Topics: {topics_text}"
        
        return sections
    
    def _format_recent_interactions(self, interactions: List[MemoryInteraction]) -> str:
        """Format recent interactions for context"""
        try:
            formatted_lines = []
            
            # Limit to most recent 5 interactions to save space
            recent_interactions = interactions[-5:]
            
            for interaction in recent_interactions:
                # Format timestamp
                time_str = interaction.timestamp.strftime("%H:%M")
                
                # Add interaction
                formatted_lines.append(f"[{time_str}] User: {interaction.user_input}")
                formatted_lines.append(f"[{time_str}] Assistant: {interaction.ai_response}")
            
            return "\n".join(formatted_lines)
            
        except Exception as e:
            logger.error(f"Failed to format recent interactions: {e}")
            return "Error formatting recent interactions"
    
    def _format_retrieved_context(
        self,
        contexts: List[str],
        sources: List[str],
        scores: List[float]
    ) -> str:
        """Format retrieved context with source attribution"""
        try:
            formatted_lines = []
            
            for i, context in enumerate(contexts):
                score = scores[i] if i < len(scores) else 0.0
                source = sources[i] if i < len(sources) else "unknown"
                
                # Add relevance indicator
                relevance = "★★★" if score > 0.8 else "★★" if score > 0.6 else "★"
                
                # Format source
                if source.startswith("conversation:"):
                    source_text = "from conversation"
                elif source.startswith("knowledge:"):
                    source_text = f"from {source.split(':', 1)[1]}"
                else:
                    source_text = f"from {source}"
                
                formatted_lines.append(f"{relevance} {context} ({source_text})")
            
            return "\n".join(formatted_lines)
            
        except Exception as e:
            logger.error(f"Failed to format retrieved context: {e}")
            return "Error formatting retrieved context"
    
    def _format_user_preferences(
        self,
        preferences: Dict[str, Any],
        communication_style: str
    ) -> str:
        """Format user preferences for context"""
        try:
            pref_parts = []
            
            # Add communication style
            pref_parts.append(f"style: {communication_style}")
            
            # Add key preferences (limit to most important)
            important_prefs = ["response_length", "formality", "detail_level", "tone"]
            
            for key in important_prefs:
                if key in preferences:
                    pref_parts.append(f"{key}: {preferences[key]}")
                
                # Stop at 5 preferences to save space
                if len(pref_parts) >= 5:
                    break
            
            return ", ".join(pref_parts)
            
        except Exception as e:
            logger.error(f"Failed to format user preferences: {e}")
            return "Error formatting preferences"
    
    def _truncate_sections(
        self,
        sections: Dict[str, str],
        max_tokens: int
    ) -> Dict[str, str]:
        """Truncate context sections based on priority weights"""
        try:
            target_chars = max_tokens * self.chars_per_token
            
            # Calculate current sizes
            section_sizes = {key: len(text) for key, text in sections.items()}
            total_size = sum(section_sizes.values())
            
            if total_size <= target_chars:
                return sections
            
            # Calculate target sizes based on weights
            truncated_sections = {}
            
            for section_name, text in sections.items():
                weight = self.section_weights.get(section_name, 0.1)
                target_size = int(target_chars * weight)
                
                if len(text) <= target_size:
                    truncated_sections[section_name] = text
                else:
                    # Truncate with ellipsis
                    truncated_text = text[:target_size - 10] + "..."
                    truncated_sections[section_name] = truncated_text
            
            return truncated_sections
            
        except Exception as e:
            logger.error(f"Failed to truncate sections: {e}")
            return sections
    
    def _rebuild_context_from_sections(
        self,
        context: MemoryContext,
        sections: Dict[str, str]
    ) -> MemoryContext:
        """Rebuild context object from optimized sections"""
        try:
            # Update conversation summary
            if "conversation_summary" in sections:
                context.conversation_summary = sections["conversation_summary"].replace("Conversation Summary: ", "")
            
            # Update current topic
            if "current_topic" in sections:
                context.current_topic = sections["current_topic"].replace("Current Topic: ", "")
            
            # Update retrieved context
            if "retrieved_context" in sections:
                # Parse back the retrieved context (simplified)
                retrieved_text = sections["retrieved_context"].replace("Relevant Information:\n", "")
                context.retrieved_context = [line.split(" (from ")[0].lstrip("★ ") for line in retrieved_text.split("\n") if line.strip()]
            
            return context
            
        except Exception as e:
            logger.error(f"Failed to rebuild context: {e}")
            return context
    
    def _extract_topics_from_text(self, text: str) -> List[str]:
        """Extract potential topics from text using simple heuristics"""
        try:
            # Remove common stop words
            stop_words = {
                "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
                "of", "with", "by", "how", "what", "when", "where", "why", "who",
                "is", "are", "was", "were", "be", "been", "have", "has", "had",
                "do", "does", "did", "will", "would", "could", "should", "can",
                "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them"
            }
            
            # Extract words (remove punctuation, convert to lowercase)
            words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
            
            # Filter out stop words and short words
            topics = [word for word in words if word not in stop_words and len(word) > 3]
            
            # Return unique topics (limit to 5)
            return list(set(topics))[:5]
            
        except Exception as e:
            logger.error(f"Failed to extract topics: {e}")
            return []
    
    # Specialized Context Builders
    
    def build_minimal_context(
        self,
        user_id: str,
        current_query: str,
        recent_interactions: List[MemoryInteraction],
        max_tokens: int = 1000
    ) -> MemoryContext:
        """Build minimal context with just recent interactions"""
        return self.build_context(
            user_id=user_id,
            current_query=current_query,
            recent_interactions=recent_interactions[-3:],  # Only last 3 interactions
            max_tokens=max_tokens
        )
    
    def build_rag_focused_context(
        self,
        user_id: str,
        current_query: str,
        rag_results: RAGResult,
        user_profile: Optional[UserProfile] = None,
        max_tokens: int = 3000
    ) -> MemoryContext:
        """Build context focused on RAG results"""
        return self.build_context(
            user_id=user_id,
            current_query=current_query,
            recent_interactions=[],  # No recent interactions
            rag_results=rag_results,
            user_profile=user_profile,
            max_tokens=max_tokens
        )
    
    def build_conversation_focused_context(
        self,
        user_id: str,
        current_query: str,
        recent_interactions: List[MemoryInteraction],
        conversation_summary: str,
        session_id: str,
        max_tokens: int = 2500
    ) -> MemoryContext:
        """Build context focused on conversation flow"""
        return self.build_context(
            user_id=user_id,
            current_query=current_query,
            recent_interactions=recent_interactions,
            session_id=session_id,
            conversation_summary=conversation_summary,
            max_tokens=max_tokens
        )
    
    # Analytics and Optimization
    
    def _update_stats(self, context: MemoryContext, build_time: float):
        """Update context building statistics"""
        self.stats["contexts_built"] += 1
        
        # Update average token count
        old_avg = self.stats["avg_context_tokens"]
        count = self.stats["contexts_built"]
        self.stats["avg_context_tokens"] = (old_avg * (count - 1) + context.context_token_count) / count
        
        # Update average build time
        self.stats["total_build_time"] += build_time
        self.stats["avg_build_time"] = self.stats["total_build_time"] / count
    
    def get_context_analytics(self) -> Dict[str, Any]:
        """Get context building analytics"""
        return {
            "contexts_built": self.stats["contexts_built"],
            "avg_context_tokens": self.stats["avg_context_tokens"],
            "truncations": self.stats["truncations"],
            "truncation_rate": (
                self.stats["truncations"] / max(1, self.stats["contexts_built"])
            ),
            "performance": {
                "avg_build_time": self.stats["avg_build_time"],
                "total_build_time": self.stats["total_build_time"]
            },
            "section_weights": self.section_weights,
            "max_token_limit": self.config.context_token_limit
        }
    
    def optimize_section_weights(self, feedback_data: List[Dict[str, Any]]):
        """Optimize section weights based on feedback"""
        try:
            # This would implement learning from user feedback
            # For now, it's a placeholder for future enhancement
            
            # Example: if users consistently rate responses with more retrieved context higher,
            # increase the weight for retrieved_context section
            
            logger.debug("Section weight optimization not yet implemented")
            
        except Exception as e:
            logger.error(f"Failed to optimize section weights: {e}")
    
    def estimate_context_tokens(self, text: str) -> int:
        """Estimate token count for a text"""
        return len(text) // self.chars_per_token
    
    def get_optimal_context_size(
        self,
        available_contexts: Dict[str, str],
        max_tokens: int
    ) -> Dict[str, str]:
        """Get optimal context size distribution"""
        return self._truncate_sections(available_contexts, max_tokens)