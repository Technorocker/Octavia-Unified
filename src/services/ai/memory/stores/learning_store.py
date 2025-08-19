"""
Learning Store for OCTAVIA
MongoDB-backed storage for user learning, adaptation, and behavioral patterns
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
import asyncio
from collections import defaultdict

from ..schemas.memory_schemas import MemoryInteraction, UserProfile
from ..connectors.mongodb_connector import MongoDBConnector
from ..config.memory_config import get_memory_config

logger = logging.getLogger(__name__)


class LearningStoreError(Exception):
    """Learning store specific errors"""
    pass


class LearningStore:
    """
    MongoDB-backed store for user learning and adaptation data
    Tracks behavioral patterns, preferences, and system performance
    """
    
    def __init__(self, mongodb_connector: Optional[MongoDBConnector] = None):
        self.config = get_memory_config()
        self.mongodb = mongodb_connector
        self._mongodb_owned = mongodb_connector is None
        
        # Profile cache for performance
        self._profile_cache: Dict[str, UserProfile] = {}
        self._cache_expiry: Dict[str, datetime] = {}
        self._cache_duration = timedelta(minutes=30)
        
        logger.debug("Initialized LearningStore")
    
    async def initialize(self) -> bool:
        """Initialize the learning store"""
        try:
            # Create MongoDB connector if not provided
            if self.mongodb is None:
                self.mongodb = MongoDBConnector()
                
            # Connect to MongoDB if not already connected
            if not self.mongodb.is_connected:
                await self.mongodb.connect()
                
            logger.info("LearningStore initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize LearningStore: {e}")
            raise LearningStoreError(f"Initialization failed: {e}")
    
    async def shutdown(self):
        """Shutdown the learning store"""
        if self._mongodb_owned and self.mongodb:
            await self.mongodb.disconnect()
        logger.debug("LearningStore shutdown complete")
    
    # User Profile Management
    
    async def get_user_profile(self, user_id: str) -> UserProfile:
        """Get user profile, creating one if it doesn't exist"""
        try:
            # Check cache first
            if (user_id in self._profile_cache and 
                user_id in self._cache_expiry and
                datetime.utcnow() < self._cache_expiry[user_id]):
                return self._profile_cache[user_id]
            
            # Load from MongoDB
            profile = await self.mongodb.get_user_profile(user_id)
            
            # Create new profile if doesn't exist
            if profile is None:
                profile = UserProfile(user_id=user_id)
                await self.mongodb.save_user_profile(profile)
                logger.debug(f"Created new user profile: {user_id}")
            
            # Cache the profile
            self._profile_cache[user_id] = profile
            self._cache_expiry[user_id] = datetime.utcnow() + self._cache_duration
            
            return profile
            
        except Exception as e:
            logger.error(f"Failed to get user profile: {e}")
            # Return default profile on error
            return UserProfile(user_id=user_id)
    
    async def save_user_profile(self, profile: UserProfile) -> bool:
        """Save user profile to storage"""
        try:
            success = await self.mongodb.save_user_profile(profile)
            
            if success:
                # Update cache
                self._profile_cache[profile.user_id] = profile
                self._cache_expiry[profile.user_id] = datetime.utcnow() + self._cache_duration
                logger.debug(f"Saved user profile: {profile.user_id}")
            
            return success
            
        except Exception as e:
            logger.error(f"Failed to save user profile: {e}")
            return False
    
    # Learning and Adaptation
    
    async def record_interaction_feedback(
        self,
        user_id: str,
        interaction: MemoryInteraction,
        feedback: str,
        satisfaction_score: Optional[float] = None
    ) -> bool:
        """Record feedback for an interaction to improve learning"""
        try:
            if not self.config.learning_enabled:
                return True  # Learning disabled
            
            profile = await self.get_user_profile(user_id)
            
            # Update interaction statistics
            profile.total_interactions += 1
            
            # Update satisfaction average
            if satisfaction_score is not None:
                if profile.total_interactions == 1:
                    profile.avg_satisfaction = satisfaction_score
                else:
                    # Weighted average with adaptation rate
                    weight = self.config.adaptation_rate
                    profile.avg_satisfaction = (
                        (1 - weight) * profile.avg_satisfaction + 
                        weight * satisfaction_score
                    )
            
            # Record successful or failed patterns
            pattern_key = f"{interaction.interaction_type.value}:{len(interaction.user_input.split())}"
            
            if feedback == "positive":
                if pattern_key not in profile.successful_patterns:
                    profile.successful_patterns.append(pattern_key)
                
                # Remove from failed patterns if present
                if pattern_key in profile.failed_patterns:
                    profile.failed_patterns.remove(pattern_key)
                    
            elif feedback == "negative":
                if pattern_key not in profile.failed_patterns:
                    profile.failed_patterns.append(pattern_key)
            
            # Update behavioral patterns
            await self._update_behavioral_patterns(profile, interaction)
            
            # Save updated profile
            profile.last_active = datetime.utcnow()
            await self.save_user_profile(profile)
            
            logger.debug(f"Recorded interaction feedback for user {user_id}: {feedback}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to record interaction feedback: {e}")
            return False
    
    async def _update_behavioral_patterns(
        self,
        profile: UserProfile,
        interaction: MemoryInteraction
    ):
        """Update user behavioral patterns based on interaction"""
        try:
            # Update interaction frequency by hour
            hour = interaction.timestamp.hour
            freq_key = f"hour_{hour}"
            if freq_key not in profile.interaction_frequency:
                profile.interaction_frequency[freq_key] = 0
            profile.interaction_frequency[freq_key] += 1
            
            # Update common topics (simple keyword extraction)
            user_words = interaction.user_input.lower().split()
            significant_words = [w for w in user_words if len(w) > 4]
            
            for word in significant_words[:3]:  # Top 3 words
                if word not in profile.common_topics:
                    profile.common_topics.append(word)
                # Keep only top 20 topics
                if len(profile.common_topics) > 20:
                    profile.common_topics = profile.common_topics[-20:]
            
            # Update response time patterns
            response_time_category = self._categorize_response_time(interaction.response_time)
            pattern_key = f"response_time_{response_time_category}"
            
            if "response_patterns" not in profile.behavioral_patterns:
                profile.behavioral_patterns["response_patterns"] = {}
            
            if pattern_key not in profile.behavioral_patterns["response_patterns"]:
                profile.behavioral_patterns["response_patterns"][pattern_key] = 0
            profile.behavioral_patterns["response_patterns"][pattern_key] += 1
            
        except Exception as e:
            logger.error(f"Failed to update behavioral patterns: {e}")
    
    def _categorize_response_time(self, response_time: float) -> str:
        """Categorize response time for pattern tracking"""
        if response_time < 1.0:
            return "very_fast"
        elif response_time < 3.0:
            return "fast"
        elif response_time < 8.0:
            return "normal"
        else:
            return "slow"
    
    # Preference Learning
    
    async def update_user_preferences(
        self,
        user_id: str,
        preferences: Dict[str, Any]
    ) -> bool:
        """Update user preferences based on interactions"""
        try:
            profile = await self.get_user_profile(user_id)
            
            # Merge preferences with existing ones
            for key, value in preferences.items():
                profile.preferences[key] = value
            
            # Update communication style if provided
            if "communication_style" in preferences:
                profile.communication_style = preferences["communication_style"]
            
            if "response_length" in preferences:
                profile.preferred_response_length = preferences["response_length"]
            
            profile.updated_at = datetime.utcnow()
            return await self.save_user_profile(profile)
            
        except Exception as e:
            logger.error(f"Failed to update user preferences: {e}")
            return False
    
    async def learn_from_interaction_patterns(self, user_id: str) -> Dict[str, Any]:
        """Analyze interaction patterns to learn user preferences"""
        try:
            profile = await self.get_user_profile(user_id)
            
            # Get recent interactions for analysis
            recent_interactions = await self.mongodb.get_recent_interactions(
                user_id=user_id,
                limit=50
            )
            
            if not recent_interactions:
                return {}
            
            insights = {}
            
            # Analyze response length preferences
            response_lengths = [len(i.ai_response.split()) for i in recent_interactions]
            avg_response_length = sum(response_lengths) / len(response_lengths)
            
            if avg_response_length < 20:
                insights["preferred_response_length"] = "short"
            elif avg_response_length < 50:
                insights["preferred_response_length"] = "medium"
            else:
                insights["preferred_response_length"] = "long"
            
            # Analyze interaction types
            type_counts = defaultdict(int)
            for interaction in recent_interactions:
                type_counts[interaction.interaction_type.value] += 1
            
            most_common_type = max(type_counts.items(), key=lambda x: x[1])[0]
            insights["primary_interaction_type"] = most_common_type
            
            # Analyze time patterns
            hour_counts = defaultdict(int)
            for interaction in recent_interactions:
                hour_counts[interaction.timestamp.hour] += 1
            
            most_active_hour = max(hour_counts.items(), key=lambda x: x[1])[0]
            insights["most_active_hour"] = most_active_hour
            
            # Update profile with insights
            profile.learning_data.update(insights)
            await self.save_user_profile(profile)
            
            logger.debug(f"Learned interaction patterns for user {user_id}")
            return insights
            
        except Exception as e:
            logger.error(f"Failed to learn from interaction patterns: {e}")
            return {}
    
    # Performance Analytics
    
    async def get_user_performance_analytics(
        self,
        user_id: str,
        days: int = 7
    ) -> Dict[str, Any]:
        """Get performance analytics for a user"""
        try:
            profile = await self.get_user_profile(user_id)
            
            # Get recent interactions for analysis
            since = datetime.utcnow() - timedelta(days=days)
            recent_interactions = []
            
            # This would ideally be a more sophisticated MongoDB query
            all_interactions = await self.mongodb.get_recent_interactions(
                user_id=user_id,
                limit=200
            )
            
            recent_interactions = [
                i for i in all_interactions 
                if i.timestamp >= since
            ]
            
            if not recent_interactions:
                return {"error": "No recent interactions found"}
            
            # Calculate metrics
            analytics = {
                "user_id": user_id,
                "period_days": days,
                "total_interactions": len(recent_interactions),
                "avg_satisfaction": profile.avg_satisfaction,
                "satisfaction_trend": self._calculate_satisfaction_trend(recent_interactions),
                "response_time_stats": self._calculate_response_time_stats(recent_interactions),
                "interaction_frequency": self._calculate_interaction_frequency(recent_interactions),
                "common_topics": profile.common_topics[:10],  # Top 10
                "successful_patterns": len(profile.successful_patterns),
                "failed_patterns": len(profile.failed_patterns),
                "learning_progress": self._calculate_learning_progress(profile)
            }
            
            return analytics
            
        except Exception as e:
            logger.error(f"Failed to get performance analytics: {e}")
            return {"error": str(e)}
    
    def _calculate_satisfaction_trend(
        self,
        interactions: List[MemoryInteraction]
    ) -> str:
        """Calculate satisfaction trend over interactions"""
        try:
            satisfactions = [
                i.user_satisfaction for i in interactions 
                if i.user_satisfaction is not None
            ]
            
            if len(satisfactions) < 2:
                return "insufficient_data"
            
            # Simple trend calculation
            first_half = satisfactions[:len(satisfactions)//2]
            second_half = satisfactions[len(satisfactions)//2:]
            
            avg_first = sum(first_half) / len(first_half)
            avg_second = sum(second_half) / len(second_half)
            
            if avg_second > avg_first + 0.1:
                return "improving"
            elif avg_second < avg_first - 0.1:
                return "declining"
            else:
                return "stable"
                
        except Exception:
            return "unknown"
    
    def _calculate_response_time_stats(
        self,
        interactions: List[MemoryInteraction]
    ) -> Dict[str, float]:
        """Calculate response time statistics"""
        response_times = [i.response_time for i in interactions]
        
        if not response_times:
            return {}
        
        return {
            "avg_response_time": sum(response_times) / len(response_times),
            "min_response_time": min(response_times),
            "max_response_time": max(response_times),
            "fast_responses": len([t for t in response_times if t < 3.0]),
            "slow_responses": len([t for t in response_times if t > 8.0])
        }
    
    def _calculate_interaction_frequency(
        self,
        interactions: List[MemoryInteraction]
    ) -> Dict[str, int]:
        """Calculate interaction frequency by hour"""
        hour_counts = defaultdict(int)
        for interaction in interactions:
            hour_counts[interaction.timestamp.hour] += 1
        
        return dict(hour_counts)
    
    def _calculate_learning_progress(self, profile: UserProfile) -> float:
        """Calculate learning progress score (0.0 to 1.0)"""
        try:
            factors = []
            
            # Factor 1: Satisfaction improvement
            if profile.avg_satisfaction > 0:
                factors.append(min(profile.avg_satisfaction, 1.0))
            
            # Factor 2: Successful vs failed patterns ratio
            total_patterns = len(profile.successful_patterns) + len(profile.failed_patterns)
            if total_patterns > 0:
                success_ratio = len(profile.successful_patterns) / total_patterns
                factors.append(success_ratio)
            
            # Factor 3: Behavioral pattern richness
            pattern_richness = min(len(profile.behavioral_patterns) / 10, 1.0)
            factors.append(pattern_richness)
            
            # Factor 4: Interaction consistency
            if profile.total_interactions > 10:
                factors.append(min(profile.total_interactions / 100, 1.0))
            
            return sum(factors) / len(factors) if factors else 0.0
            
        except Exception:
            return 0.0
    
    # Cache Management
    
    def clear_profile_cache(self, user_id: Optional[str] = None):
        """Clear profile cache for user or all users"""
        if user_id:
            if user_id in self._profile_cache:
                del self._profile_cache[user_id]
            if user_id in self._cache_expiry:
                del self._cache_expiry[user_id]
        else:
            self._profile_cache.clear()
            self._cache_expiry.clear()
        
        logger.debug(f"Cleared profile cache for {user_id or 'all users'}")
    
    def get_store_status(self) -> Dict[str, Any]:
        """Get learning store status"""
        return {
            "cached_profiles": len(self._profile_cache),
            "learning_enabled": self.config.learning_enabled,
            "adaptation_rate": self.config.adaptation_rate,
            "feedback_weight": self.config.feedback_weight,
            "mongodb_connected": self.mongodb.is_connected if self.mongodb else False
        }