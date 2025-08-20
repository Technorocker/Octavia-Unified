#!/usr/bin/env python3
"""
Enhanced confidence scoring for wake word detection
Addresses the VOSK 0.0 confidence issue with custom metrics
"""

import numpy as np
import logging
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
import time


@dataclass
class ConfidenceMetrics:
    """Comprehensive confidence metrics for wake word detection"""
    vosk_confidence: float
    acoustic_confidence: float
    linguistic_confidence: float
    contextual_confidence: float
    temporal_confidence: float
    combined_confidence: float
    confidence_source: str


class EnhancedConfidenceScorer:
    """
    Enhanced confidence scoring system for wake word detection
    Provides meaningful confidence scores when VOSK returns 0.0
    """
    
    def __init__(self, wake_words: List[str]):
        self.logger = logging.getLogger(__name__)
        self.wake_words = [word.lower() for word in wake_words]
        
        # Acoustic analysis parameters
        self.noise_floor = 0.0
        self.signal_strength_history = []
        self.avg_signal_strength = 0.0
        
        # Linguistic patterns
        self.wake_word_patterns = self._build_wake_word_patterns()
        
        # Temporal analysis
        self.detection_history = []
        self.false_positive_patterns = []
        
        # TV dialogue detection patterns (expanded from your feedback)
        self.tv_dialogue_indicators = {
            "common_words": [
                "the", "and", "that", "this", "with", "have", "they", "said", "what", "were",
                "been", "their", "would", "there", "could", "other", "after", "first", "well",
                "just", "like", "over", "think", "also", "back", "where", "much", "before",
                "right", "through", "still", "should", "years", "around", "again", "never",
                "really", "actually", "probably", "maybe", "perhaps", "because"
            ],
            "conversational_phrases": [
                "you know", "i think", "i mean", "you see", "look at", "listen to",
                "what do you", "how do you", "why don't you", "can you", "will you",
                "i don't", "you don't", "he doesn't", "she doesn't", "we don't", "they don't",
                "going to", "want to", "have to", "need to", "used to", "able to"
            ],
            "emotional_words": [
                "love", "hate", "angry", "happy", "sad", "excited", "worried", "scared",
                "amazing", "terrible", "wonderful", "awful", "great", "bad", "good"
            ]
        }
        
        self.logger.info("Enhanced confidence scorer initialized")
    
    def _build_wake_word_patterns(self) -> Dict[str, Any]:
        """Build phonetic and linguistic patterns for wake words"""
        patterns = {}
        
        for wake_word in self.wake_words:
            patterns[wake_word] = {
                "exact_match_bonus": 0.4,
                "phonetic_variations": self._generate_phonetic_variations(wake_word),
                "context_words": self._get_context_words(wake_word),
                "expected_isolation": True  # Wake words are usually isolated
            }
        
        return patterns
    
    def _generate_phonetic_variations(self, word: str) -> List[str]:
        """Generate common phonetic variations and mishearings"""
        variations = [word]
        
        # Common phonetic substitutions for "octavia"
        if word == "octavia":
            variations.extend([
                "octafia", "octavya", "octaivia", "actavia", "obtavia",
                "octavio", "octave", "octopi"
            ])
        
        # Common phonetic substitutions for "computer"
        elif word == "computer":
            variations.extend([
                "compyuter", "computor", "computher", "compter", "puter"
            ])
        
        return variations
    
    def _get_context_words(self, wake_word: str) -> List[str]:
        """Get words that commonly appear with wake words"""
        if wake_word == "octavia":
            return ["hey", "hello", "hi", "okay"]
        elif wake_word == "computer":
            return ["hey", "hello", "hi", "okay"]
        return []
    
    def calculate_acoustic_confidence(
        self, 
        audio_rms: float, 
        is_partial: bool = False
    ) -> float:
        """Calculate confidence based on audio signal characteristics"""
        
        # Update noise floor estimation
        if self.noise_floor == 0:
            self.noise_floor = audio_rms * 0.3
        else:
            self.noise_floor = self.noise_floor * 0.95 + audio_rms * 0.05
        
        # Update signal strength tracking
        self.signal_strength_history.append(audio_rms)
        if len(self.signal_strength_history) > 50:
            self.signal_strength_history = self.signal_strength_history[-50:]
        
        self.avg_signal_strength = np.mean(self.signal_strength_history)
        
        # Calculate signal-to-noise ratio
        snr = audio_rms / max(self.noise_floor, 0.001)
        
        # Base acoustic confidence
        if snr > 5.0:  # Very clear signal
            acoustic_conf = 0.9
        elif snr > 3.0:  # Clear signal
            acoustic_conf = 0.7
        elif snr > 2.0:  # Good signal
            acoustic_conf = 0.5
        elif snr > 1.5:  # Moderate signal
            acoustic_conf = 0.3
        else:  # Poor signal
            acoustic_conf = 0.1
        
        # Adjust for partial vs final results
        if is_partial:
            acoustic_conf *= 0.8  # Partials are less reliable
        
        # Boost if signal is significantly above average
        if audio_rms > self.avg_signal_strength * 1.5:
            acoustic_conf = min(1.0, acoustic_conf + 0.2)
        
        return acoustic_conf
    
    def calculate_linguistic_confidence(
        self, 
        text: str, 
        detected_wake_word: str
    ) -> float:
        """Calculate confidence based on linguistic patterns"""
        
        text_lower = text.lower().strip()
        words = text_lower.split()
        
        if not words:
            return 0.0
        
        # Check for exact wake word match
        exact_match = detected_wake_word in words
        if exact_match:
            base_confidence = 0.8
        else:
            # Check for phonetic variations
            pattern = self.wake_word_patterns.get(detected_wake_word, {})
            variations = pattern.get("phonetic_variations", [])
            
            phonetic_match = any(var in text_lower for var in variations)
            if phonetic_match:
                base_confidence = 0.6
            else:
                base_confidence = 0.2
        
        # Context analysis
        context_bonus = 0.0
        pattern = self.wake_word_patterns.get(detected_wake_word, {})
        context_words = pattern.get("context_words", [])
        
        for context_word in context_words:
            if context_word in text_lower:
                context_bonus += 0.15
        
        # Isolation bonus (wake words work better when isolated)
        if exact_match and len(words) <= 3:
            base_confidence += 0.2
        
        # Penalty for very long phrases (likely TV dialogue)
        if len(words) > 8:
            base_confidence *= 0.5
        
        return min(1.0, base_confidence + context_bonus)
    
    def calculate_tv_dialogue_penalty(self, text: str) -> float:
        """Calculate penalty for TV dialogue patterns"""
        
        text_lower = text.lower().strip()
        words = text_lower.split()
        
        if len(words) < 3:
            return 0.0  # Short phrases unlikely to be TV dialogue
        
        # Count TV dialogue indicators
        tv_word_count = 0
        for word in words:
            if word in self.tv_dialogue_indicators["common_words"]:
                tv_word_count += 1
            elif word in self.tv_dialogue_indicators["emotional_words"]:
                tv_word_count += 2  # Emotional words are strong TV indicators
        
        # Check for conversational phrases
        for phrase in self.tv_dialogue_indicators["conversational_phrases"]:
            if phrase in text_lower:
                tv_word_count += 3
        
        # Calculate TV dialogue ratio
        tv_ratio = tv_word_count / len(words)
        
        # Strong penalty for high TV dialogue content
        if tv_ratio > 0.6:
            return 0.8  # Strong TV dialogue penalty
        elif tv_ratio > 0.4:
            return 0.6  # Moderate penalty
        elif tv_ratio > 0.2:
            return 0.3  # Light penalty
        else:
            return 0.0  # No penalty
    
    def calculate_temporal_confidence(self, current_time: float) -> float:
        """Calculate confidence based on detection timing patterns"""
        
        # Clean old detections (older than 30 seconds)
        cutoff_time = current_time - 30.0
        self.detection_history = [
            detection for detection in self.detection_history 
            if detection["timestamp"] > cutoff_time
        ]
        
        # Analyze recent detection patterns
        recent_detections = len(self.detection_history)
        
        if recent_detections == 0:
            return 0.8  # First detection in a while
        elif recent_detections <= 2:
            return 0.7  # Reasonable detection rate
        elif recent_detections <= 5:
            return 0.5  # Moderate detection rate
        else:
            return 0.2  # Too many recent detections (possible false positives)
    
    def calculate_contextual_confidence(
        self, 
        text: str, 
        detected_wake_word: str,
        recent_system_state: str = "idle"
    ) -> float:
        """Calculate confidence based on system context"""
        
        base_confidence = 0.5
        
        # System state context
        if recent_system_state == "idle":
            base_confidence += 0.3  # More likely during idle
        elif recent_system_state == "processing":
            base_confidence -= 0.2  # Less likely during processing
        elif recent_system_state == "playing_audio":
            base_confidence -= 0.4  # Much less likely during audio playback
        
        # Text length context
        words = text.split()
        if len(words) == 1 and words[0].lower() == detected_wake_word:
            base_confidence += 0.4  # Perfect isolation
        elif len(words) <= 3:
            base_confidence += 0.2  # Good isolation
        elif len(words) > 10:
            base_confidence -= 0.3  # Probably TV dialogue
        
        return max(0.0, min(1.0, base_confidence))
    
    def calculate_enhanced_confidence(
        self,
        text: str,
        detected_wake_word: str,
        vosk_confidence: float,
        audio_rms: float,
        is_partial: bool = False,
        system_state: str = "idle"
    ) -> ConfidenceMetrics:
        """Calculate comprehensive confidence metrics"""
        
        current_time = time.time()
        
        # Individual confidence components
        acoustic_conf = self.calculate_acoustic_confidence(audio_rms, is_partial)
        linguistic_conf = self.calculate_linguistic_confidence(text, detected_wake_word)
        tv_penalty = self.calculate_tv_dialogue_penalty(text)
        temporal_conf = self.calculate_temporal_confidence(current_time)
        contextual_conf = self.calculate_contextual_confidence(
            text, detected_wake_word, system_state
        )
        
        # Apply TV dialogue penalty to linguistic confidence
        linguistic_conf = max(0.0, linguistic_conf - tv_penalty)
        
        # Determine primary confidence source
        if vosk_confidence > 0.1:
            confidence_source = "vosk_enhanced"
            # Use VOSK as base, enhance with our metrics
            combined_conf = (
                vosk_confidence * 0.4 +
                acoustic_conf * 0.2 +
                linguistic_conf * 0.3 +
                temporal_conf * 0.05 +
                contextual_conf * 0.05
            )
        else:
            confidence_source = "acoustic_linguistic"
            # VOSK unreliable, use our metrics
            combined_conf = (
                acoustic_conf * 0.35 +
                linguistic_conf * 0.45 +
                temporal_conf * 0.1 +
                contextual_conf * 0.1
            )
        
        # Final confidence calculation
        combined_conf = max(0.0, min(1.0, combined_conf))
        
        # Record this detection for temporal analysis
        self.detection_history.append({
            "timestamp": current_time,
            "text": text,
            "wake_word": detected_wake_word,
            "confidence": combined_conf,
            "is_partial": is_partial
        })
        
        return ConfidenceMetrics(
            vosk_confidence=vosk_confidence,
            acoustic_confidence=acoustic_conf,
            linguistic_confidence=linguistic_conf,
            contextual_confidence=contextual_conf,
            temporal_confidence=temporal_conf,
            combined_confidence=combined_conf,
            confidence_source=confidence_source
        )
    
    def get_confidence_explanation(self, metrics: ConfidenceMetrics) -> Dict[str, Any]:
        """Get detailed explanation of confidence calculation"""
        return {
            "overall_confidence": metrics.combined_confidence,
            "confidence_grade": self._get_confidence_grade(metrics.combined_confidence),
            "primary_source": metrics.confidence_source,
            "component_scores": {
                "vosk": metrics.vosk_confidence,
                "acoustic": metrics.acoustic_confidence,
                "linguistic": metrics.linguistic_confidence,
                "contextual": metrics.contextual_confidence,
                "temporal": metrics.temporal_confidence
            },
            "environment_stats": {
                "noise_floor": self.noise_floor,
                "avg_signal_strength": self.avg_signal_strength,
                "recent_detections": len(self.detection_history)
            }
        }
    
    def _get_confidence_grade(self, confidence: float) -> str:
        """Convert confidence to letter grade"""
        if confidence >= 0.8:
            return "A"
        elif confidence >= 0.6:
            return "B"
        elif confidence >= 0.4:
            return "C"
        elif confidence >= 0.2:
            return "D"
        else:
            return "F"


if __name__ == "__main__":
    # Test the enhanced confidence scoring
    scorer = EnhancedConfidenceScorer(["octavia", "computer"])
    
    test_cases = [
        {
            "text": "octavia",
            "wake_word": "octavia",
            "vosk_conf": 0.0,
            "audio_rms": 0.8,
            "expected": "High confidence for isolated wake word"
        },
        {
            "text": "hey octavia what time is it",
            "wake_word": "octavia",
            "vosk_conf": 0.0,
            "audio_rms": 0.6,
            "expected": "Good confidence for wake word with command"
        },
        {
            "text": "i think that octavia is really good at what she does",
            "wake_word": "octavia",
            "vosk_conf": 0.0,
            "audio_rms": 0.3,
            "expected": "Low confidence due to TV dialogue pattern"
        }
    ]
    
    print("Enhanced Confidence Scoring Test")
    print("=" * 50)
    
    for i, test in enumerate(test_cases, 1):
        metrics = scorer.calculate_enhanced_confidence(
            test["text"],
            test["wake_word"],
            test["vosk_conf"],
            test["audio_rms"]
        )
        
        explanation = scorer.get_confidence_explanation(metrics)
        
        print(f"\nTest {i}: {test['expected']}")
        print(f"Input: '{test['text']}'")
        print(f"Confidence: {metrics.combined_confidence:.2f} (Grade: {explanation['confidence_grade']})")
        print(f"Source: {metrics.confidence_source}")
        print(f"Components: A={metrics.acoustic_confidence:.2f}, L={metrics.linguistic_confidence:.2f}")