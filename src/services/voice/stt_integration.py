"""
Enhanced STT Integration for Simple Voice System
Optimized for noisy environments, living room usage, and fast response times
Built on top of the robust enhanced_stt_engine with additional optimizations
Supports audio infrastructure integration for coordinated audio handling
"""

import os
import time
import logging
import numpy as np
from typing import Dict, Any, Optional, List, TYPE_CHECKING
from dataclasses import dataclass

from .stt_engine import EnhancedSTTEngine, EnhancedSTTConfig

if TYPE_CHECKING:
    from .audio_infrastructure import UnifiedAudioInfrastructure


@dataclass(frozen=True)
class NoiseAdaptiveSTTConfig(EnhancedSTTConfig):
    """
    Extended STT configuration optimized for noisy environments
    Inherits from proven EnhancedSTTConfig and adds noise-specific optimizations
    """
    
    # Noise environment optimizations
    NOISE_REDUCTION_ENABLED: bool = True
    AGGRESSIVE_VAD: bool = True  # More aggressive voice activity detection
    NOISE_SUPPRESSION_LEVEL: float = 0.3  # 0.0 to 1.0
    
    # Faster response optimizations
    REDUCED_BEAM_SIZE: int = 3  # Faster for short commands
    TEMPERATURE_BOOST: float = 0.1  # Slightly higher temperature for noisy audio
    
    # Living room optimizations
    BACKGROUND_NOISE_THRESHOLD: float = 0.05  # Higher threshold for noisy environments
    SPEECH_ENHANCEMENT: bool = True
    ADAPTIVE_PREPROCESSING: bool = True
    
    # Command-specific optimizations
    SHORT_COMMAND_OPTIMIZATION: bool = True  # Optimize for voice commands vs long speech
    COMMAND_CONFIDENCE_BOOST: float = 0.15  # Boost confidence for likely voice commands
    
    # Common command patterns for better recognition
    COMMAND_VOCABULARY_BOOST: List[str] = None
    
    def __post_init__(self):
        if self.COMMAND_VOCABULARY_BOOST is None:
            # Use object.__setattr__ for frozen dataclass
            object.__setattr__(self, 'COMMAND_VOCABULARY_BOOST', [
                "what", "where", "when", "how", "who", "why",
                "turn", "set", "get", "find", "search", "play", "stop",
                "tell", "show", "open", "close", "start", "end",
                "weather", "time", "date", "news", "music", "lights",
                "temperature", "volume", "call", "message", "email"
            ])


class EnhancedSTTForVoiceCommands:
    """
    Enhanced STT engine optimized for voice commands in noisy environments
    Wraps the robust enhanced_stt_engine with additional optimizations
    """
    
    def __init__(self, config: NoiseAdaptiveSTTConfig = None):
        self.logger = logging.getLogger(__name__)
        self.config = config or NoiseAdaptiveSTTConfig()
        
        # Initialize the core enhanced engine
        self.core_engine = EnhancedSTTEngine(self.config)
        
        # Noise adaptation system
        self.noise_floor = 0.0
        self.noise_samples_count = 0
        self.noise_adaptation_samples = 50  # Adapt quickly
        
        # Command optimization
        self.recent_commands = []  # Store recent commands for context
        self.command_patterns = self._init_command_patterns()
        
        # Performance tracking specific to voice commands
        self.voice_command_stats = {
            "total_commands": 0,
            "successful_commands": 0,
            "low_confidence_commands": 0,
            "noise_adapted_commands": 0,
            "avg_command_length": 0.0,
            "avg_response_time": 0.0
        }
        
        self.logger.info("Enhanced STT for Voice Commands initialized")
    
    def _init_command_patterns(self) -> Dict[str, float]:
        """Initialize common command patterns with confidence boosts"""
        patterns = {}
        
        # Question patterns
        question_words = ["what", "where", "when", "how", "who", "why"]
        for word in question_words:
            patterns[word] = 0.2
        
        # Action patterns  
        action_words = ["turn", "set", "get", "find", "search", "play", "stop", "tell", "show"]
        for word in action_words:
            patterns[word] = 0.15
        
        # Object patterns
        object_words = ["lights", "music", "weather", "time", "temperature", "volume"]
        for word in object_words:
            patterns[word] = 0.1
        
        return patterns
    
    def initialize(self) -> bool:
        """Initialize the enhanced STT engine"""
        try:
            success = self.core_engine.initialize()
            if success:
                self.logger.info("Enhanced STT for Voice Commands ready")
                # Perform noise floor calibration if needed
                self._calibrate_for_environment()
            return success
        except Exception as e:
            self.logger.error(f"Failed to initialize enhanced STT: {e}")
            return False
    
    def _calibrate_for_environment(self):
        """Quick environment calibration for living room usage"""
        self.logger.info("Performing quick noise calibration for living room environment...")
        # This could be enhanced with actual noise sampling
        # For now, set reasonable defaults for living room with TV/games
        self.noise_floor = 0.02  # Assume moderate background noise
        self.logger.info(f"Environment calibrated - noise floor: {self.noise_floor:.3f}")
    
    def _preprocess_audio_for_noise(self, audio: np.ndarray) -> np.ndarray:
        """Enhanced audio preprocessing for noisy environments"""
        if not self.config.NOISE_REDUCTION_ENABLED:
            return audio
        
        # Calculate current noise characteristics
        rms = np.sqrt(np.mean(audio**2))
        
        # Update noise floor adaptation
        if self.noise_samples_count < self.noise_adaptation_samples:
            if self.noise_floor == 0:
                self.noise_floor = rms * 0.3  # Conservative estimate
            else:
                self.noise_floor = (self.noise_floor * 0.9 + rms * 0.1)
            self.noise_samples_count += 1
        
        # Apply noise reduction if needed
        if rms > self.noise_floor * 3.0:  # Significant signal above noise
            # Simple noise gate - reduce very quiet parts that are likely noise
            noise_gate_threshold = self.noise_floor * 1.5
            audio = np.where(np.abs(audio) < noise_gate_threshold, 
                           audio * 0.1,  # Reduce noise by 90%
                           audio)
        
        # Normalize for better recognition
        peak = np.max(np.abs(audio))
        if peak > 0.1:  # Only normalize if there's significant signal
            audio = audio / peak * 0.8  # Normalize to 80% to avoid clipping
        
        return audio
    
    def _enhance_transcription_confidence(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Enhance confidence scores for likely voice commands"""
        if not result.get("success") or not result.get("transcription"):
            return result
        
        transcription = result["transcription"].lower().strip()
        words = transcription.split()
        
        # Calculate command pattern confidence boost
        confidence_boost = 0.0
        for word in words:
            if word in self.command_patterns:
                confidence_boost += self.command_patterns[word]
        
        # Additional boosts for command-like patterns
        if len(words) <= 8:  # Short commands
            confidence_boost += 0.1
        
        if any(transcription.startswith(prefix) for prefix in ["what", "where", "how", "turn", "set"]):
            confidence_boost += 0.15
        
        if transcription.endswith("?"):
            confidence_boost += 0.1
        
        # Apply confidence boost
        if confidence_boost > 0:
            original_confidence = result.get("confidence_score", 0.0)
            boosted_confidence = min(1.0, original_confidence + confidence_boost)
            
            result["confidence_score"] = boosted_confidence
            result["quality_metrics"]["confidence_boost_applied"] = confidence_boost
            result["quality_metrics"]["original_confidence"] = original_confidence
            
            self.voice_command_stats["noise_adapted_commands"] += 1
        
        return result
    
    def _analyze_command_quality(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze and enhance command-specific quality metrics"""
        if not result.get("success"):
            return result
        
        transcription = result.get("transcription", "")
        words = transcription.split() if transcription else []
        
        # Command-specific quality analysis
        quality_metrics = result.get("quality_metrics", {})
        
        # Calculate command characteristics
        quality_metrics.update({
            "word_count": len(words),
            "avg_word_length": np.mean([len(word) for word in words]) if words else 0,
            "contains_question_words": any(word in ["what", "where", "when", "how", "who", "why"] 
                                         for word in [w.lower() for w in words]),
            "contains_action_words": any(word in ["turn", "set", "get", "play", "stop", "show"] 
                                       for word in [w.lower() for w in words]),
            "likely_command": len(words) <= 10 and any(transcription.lower().startswith(prefix) 
                                                     for prefix in ["what", "where", "turn", "set", "get"]),
            "noise_floor_ratio": (result.get("quality_metrics", {}).get("average_logprob", 0) / 
                                max(self.noise_floor, 0.001)) if self.noise_floor > 0 else 1.0
        })
        
        result["quality_metrics"] = quality_metrics
        return result
    
    def transcribe_voice_command(
        self, 
        audio: np.ndarray, 
        request_id: str = None,
        context_hint: str = None
    ) -> Dict[str, Any]:
        """
        Transcribe voice command with noise-aware optimizations
        
        Args:
            audio: Audio array to transcribe
            request_id: Optional request identifier
            context_hint: Optional hint about expected command type
        """
        start_time = time.time()
        
        try:
            # Preprocess audio for noise reduction
            if self.config.NOISE_REDUCTION_ENABLED:
                audio = self._preprocess_audio_for_noise(audio)
            
            # Use core engine for transcription
            result = self.core_engine.transcribe_audio(audio, request_id)
            
            # Enhance result for voice commands
            if result.get("success"):
                result = self._enhance_transcription_confidence(result)
                result = self._analyze_command_quality(result)
                
                # Update voice command statistics
                self.voice_command_stats["total_commands"] += 1
                self.voice_command_stats["successful_commands"] += 1
                
                transcription = result.get("transcription", "")
                if transcription:
                    self.voice_command_stats["avg_command_length"] = (
                        (self.voice_command_stats["avg_command_length"] * 
                         (self.voice_command_stats["successful_commands"] - 1) + 
                         len(transcription.split())) / 
                        self.voice_command_stats["successful_commands"]
                    )
                
                # Check for low confidence
                if result.get("confidence_score", 0) < self.config.CONFIDENCE_THRESHOLD:
                    self.voice_command_stats["low_confidence_commands"] += 1
                
                # Store recent command for context
                self.recent_commands.append({
                    "text": transcription,
                    "timestamp": time.time(),
                    "confidence": result.get("confidence_score", 0)
                })
                
                # Keep only recent commands (last 10)
                if len(self.recent_commands) > 10:
                    self.recent_commands = self.recent_commands[-10:]
            
            else:
                self.voice_command_stats["total_commands"] += 1
            
            # Track response time
            response_time = time.time() - start_time
            self.voice_command_stats["avg_response_time"] = (
                (self.voice_command_stats["avg_response_time"] * 
                 (self.voice_command_stats["total_commands"] - 1) + response_time) / 
                self.voice_command_stats["total_commands"]
            )
            
            # Add voice command specific metadata
            result["voice_command_optimized"] = True
            result["noise_floor"] = self.noise_floor
            result["response_time"] = response_time
            
            return result
            
        except Exception as e:
            self.logger.error(f"Voice command transcription failed: {e}")
            return {
                "success": False,
                "transcription": "",
                "error": str(e),
                "voice_command_optimized": True,
                "noise_floor": self.noise_floor,
                "response_time": time.time() - start_time
            }
    
    def get_voice_command_statistics(self) -> Dict[str, Any]:
        """Get statistics specific to voice command processing"""
        core_stats = self.core_engine.get_statistics()
        
        # Calculate voice command specific metrics
        success_rate = (
            self.voice_command_stats["successful_commands"] / 
            max(self.voice_command_stats["total_commands"], 1)
        )
        
        low_confidence_rate = (
            self.voice_command_stats["low_confidence_commands"] / 
            max(self.voice_command_stats["successful_commands"], 1)
        )
        
        noise_adaptation_rate = (
            self.voice_command_stats["noise_adapted_commands"] / 
            max(self.voice_command_stats["successful_commands"], 1)
        )
        
        return {
            "core_engine_stats": core_stats,
            "voice_command_stats": {
                **self.voice_command_stats,
                "success_rate": success_rate,
                "low_confidence_rate": low_confidence_rate,
                "noise_adaptation_rate": noise_adaptation_rate,
                "noise_floor": self.noise_floor,
                "noise_adaptation_complete": self.noise_samples_count >= self.noise_adaptation_samples
            },
            "recent_commands": self.recent_commands[-5:],  # Last 5 commands
            "environment": {
                "noise_floor": self.noise_floor,
                "samples_processed": self.noise_samples_count,
                "adaptation_progress": min(100, (self.noise_samples_count / self.noise_adaptation_samples) * 100)
            }
        }
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get health status for voice command processing"""
        core_health = self.core_engine.get_health_status()
        
        # Voice command specific health checks
        voice_issues = []
        
        if self.voice_command_stats["total_commands"] > 5:
            success_rate = (
                self.voice_command_stats["successful_commands"] / 
                self.voice_command_stats["total_commands"]
            )
            if success_rate < 0.8:
                voice_issues.append("low_voice_command_success_rate")
        
        if self.voice_command_stats["avg_response_time"] > 3.0:
            voice_issues.append("slow_voice_response")
        
        if (self.voice_command_stats["successful_commands"] > 3 and 
            self.voice_command_stats["low_confidence_commands"] / 
            self.voice_command_stats["successful_commands"] > 0.5):
            voice_issues.append("frequent_low_confidence")
        
        # Combine with core health
        all_issues = core_health.get("issues", []) + voice_issues
        
        if not all_issues:
            status = "healthy"
        elif len(all_issues) == 1 and all_issues[0] in ["slow_voice_response"]:
            status = "degraded"
        else:
            status = "unhealthy"
        
        return {
            "status": status,
            "core_health": core_health,
            "voice_command_issues": voice_issues,
            "noise_adaptation_ready": self.noise_samples_count >= self.noise_adaptation_samples,
            "avg_response_time": self.voice_command_stats["avg_response_time"],
            "success_rate": (
                self.voice_command_stats["successful_commands"] / 
                max(self.voice_command_stats["total_commands"], 1)
            )
        }
    
    def clear_cache(self):
        """Clear all caches"""
        return self.core_engine.clear_cache()
    
    def shutdown(self):
        """Shutdown the enhanced STT engine"""
        try:
            self.logger.info("Shutting down Enhanced STT for Voice Commands...")
            self.core_engine.shutdown()
            self.logger.info("Enhanced STT for Voice Commands shutdown complete")
        except Exception as e:
            self.logger.error(f"Error during shutdown: {e}")


# Simple integration wrapper for the voice system
class SimpleSTTIntegration:
    """
    Simple wrapper for easy integration into the simple voice system
    Provides a clean interface while leveraging all the enhanced capabilities
    Supports audio infrastructure integration for coordinated audio handling
    """
    
    def __init__(
        self, 
        model_name: str = "large-v3-turbo",
        cache_enabled: bool = True,
        vad_enabled: bool = True
    ):
        self.logger = logging.getLogger(__name__)
        
        # Create optimized config for voice commands
        self.config = NoiseAdaptiveSTTConfig(
            MODEL_NAME=model_name,
            CACHE_ENABLED=cache_enabled,
            VAD_ENABLED=vad_enabled,
            NOISE_REDUCTION_ENABLED=True,
            SHORT_COMMAND_OPTIMIZATION=True,
            ADAPTIVE_PREPROCESSING=True
        )
        
        # Create the enhanced engine
        self.engine = EnhancedSTTForVoiceCommands(self.config)
        
        # Audio infrastructure integration
        self.audio_infrastructure = None
        self.vad_callback_id = None
        self.state_callback_id = None
        self.using_audio_infrastructure = False
        self.recording_mode = False
        self.recorded_audio_buffer = []
        
        self.logger.info("Simple STT Integration initialized")
    
    def initialize(self) -> bool:
        """Initialize the STT engine"""
        return self.engine.initialize()
    
    def transcribe_audio(self, audio: np.ndarray, request_id: str = None) -> Dict[str, Any]:
        """Transcribe audio (compatible with existing interface)"""
        return self.engine.transcribe_voice_command(audio, request_id)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive statistics"""
        return self.engine.get_voice_command_statistics()
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get health status"""
        return self.engine.get_health_status()
    
    def shutdown(self):
        """Shutdown the engine"""
        # Unregister from audio infrastructure first
        if self.using_audio_infrastructure:
            self.unregister_from_audio_infrastructure()
        
        self.engine.shutdown()
    
    def register_with_audio_infrastructure(self, audio_infra: 'UnifiedAudioInfrastructure') -> bool:
        """
        Register with audio infrastructure for coordinated audio handling
        
        Args:
            audio_infra: UnifiedAudioInfrastructure instance
            
        Returns:
            bool: True if registration successful
        """
        try:
            self.audio_infrastructure = audio_infra
            
            # Register VAD callback for optimal chunk sizes
            self.vad_callback_id = audio_infra.register_vad_callback(
                self._vad_audio_callback,
                "stt_vad_processor"
            )
            
            # Register state callback to monitor audio stream state
            self.state_callback_id = audio_infra.register_state_callback(
                self._audio_state_callback,
                "stt_state_monitor"
            )
            
            self.using_audio_infrastructure = True
            self.logger.info("Registered with audio infrastructure for STT processing")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to register with audio infrastructure: {e}")
            return False
    
    def unregister_from_audio_infrastructure(self) -> bool:
        """
        Unregister from audio infrastructure
        
        Returns:
            bool: True if unregistration successful
        """
        try:
            success = True
            
            if self.audio_infrastructure:
                if self.vad_callback_id:
                    success &= self.audio_infrastructure.unregister_callback(self.vad_callback_id)
                    self.vad_callback_id = None
                
                if self.state_callback_id:
                    success &= self.audio_infrastructure.unregister_callback(self.state_callback_id)
                    self.state_callback_id = None
                
                self.audio_infrastructure = None
            
            self.using_audio_infrastructure = False
            self.recording_mode = False
            self.recorded_audio_buffer.clear()
            
            if success:
                self.logger.info("Unregistered from audio infrastructure")
            else:
                self.logger.warning("Partial failure unregistering from audio infrastructure")
            
            return success
            
        except Exception as e:
            self.logger.error(f"Error unregistering from audio infrastructure: {e}")
            return False
    
    def start_recording_mode(self):
        """Start recording mode to collect audio for STT processing"""
        if not self.using_audio_infrastructure:
            self.logger.warning("Cannot start recording mode - not using audio infrastructure")
            return
        
        self.recording_mode = True
        self.recorded_audio_buffer.clear()
        self.logger.debug("Started STT recording mode")
    
    def stop_recording_mode(self) -> Optional[np.ndarray]:
        """
        Stop recording mode and return collected audio
        
        Returns:
            Optional[np.ndarray]: Collected audio data or None if no data
        """
        if not self.recording_mode:
            return None
        
        self.recording_mode = False
        
        if not self.recorded_audio_buffer:
            self.logger.debug("No audio collected during recording mode")
            return None
        
        # Combine all audio chunks
        try:
            combined_audio = b''.join(self.recorded_audio_buffer)
            self.recorded_audio_buffer.clear()
            
            # Convert bytes to numpy array
            audio_array = np.frombuffer(combined_audio, dtype=np.int16).astype(np.float32) / 32768.0
            
            self.logger.debug(f"Collected {len(audio_array)} samples for STT processing")
            return audio_array
            
        except Exception as e:
            self.logger.error(f"Error processing recorded audio: {e}")
            return None
    
    def _vad_audio_callback(self, audio_data: bytes):
        """
        Callback for receiving VAD-optimized audio chunks from audio infrastructure
        
        Args:
            audio_data: Raw audio bytes optimized for VAD processing
        """
        try:
            # If in recording mode, collect audio for later STT processing
            if self.recording_mode:
                self.recorded_audio_buffer.append(audio_data)
            
            # Could also do real-time STT processing here if needed
            
        except Exception as e:
            self.logger.error(f"Error processing VAD audio: {e}")
    
    def _audio_state_callback(self, old_state, new_state):
        """
        Callback for audio infrastructure state changes
        
        Args:
            old_state: Previous audio stream state
            new_state: New audio stream state
        """
        try:
            from .audio_infrastructure import AudioStreamState
            
            # Handle audio stream state changes
            if new_state == AudioStreamState.ERROR:
                self.logger.warning("Audio infrastructure encountered error")
                if self.recording_mode:
                    self.stop_recording_mode()
            
            elif new_state == AudioStreamState.STOPPED:
                self.logger.info("Audio infrastructure stopped")
                if self.recording_mode:
                    self.stop_recording_mode()
                    
        except Exception as e:
            self.logger.error(f"Error handling audio state change: {e}")
    
    def transcribe_recorded_audio(self, request_id: str = None) -> Dict[str, Any]:
        """
        Transcribe audio that was collected in recording mode
        
        Args:
            request_id: Optional request identifier
            
        Returns:
            Dict[str, Any]: Transcription result
        """
        if self.recording_mode:
            self.logger.warning("Still in recording mode - stopping recording first")
            audio_data = self.stop_recording_mode()
        else:
            # Use last recorded audio if available
            audio_data = self.stop_recording_mode()
        
        if audio_data is None:
            return {
                "success": False,
                "transcription": "",
                "error": "No audio data available",
                "using_audio_infrastructure": True
            }
        
        # Transcribe using the enhanced engine
        return self.transcribe_audio(audio_data, request_id)
    
    def is_using_audio_infrastructure(self) -> bool:
        """Check if currently using audio infrastructure"""
        return self.using_audio_infrastructure
    
    def is_recording(self) -> bool:
        """Check if currently in recording mode"""
        return self.recording_mode


if __name__ == "__main__":
    # Test the enhanced STT integration
    def test_enhanced_stt_integration():
        print("Testing Enhanced STT Integration for Voice Commands...")
        
        try:
            # Create and initialize
            stt = SimpleSTTIntegration(
                model_name="large-v3-turbo",
                cache_enabled=True,
                vad_enabled=True
            )
            
            if not stt.initialize():
                print("Failed to initialize STT")
                return
            
            print("STT initialized successfully")
            
            # Test with sample audio
            test_audio = np.random.random(16000 * 2).astype(np.float32) * 0.1  # 2 seconds of quiet noise
            
            result = stt.transcribe_audio(test_audio, "test_command")
            
            print(f"Transcription successful: {result['success']}")
            print(f"Text: '{result.get('transcription', '')}'")
            print(f"Confidence: {result.get('confidence_score', 0):.2f}")
            print(f"Response time: {result.get('response_time', 0):.3f}s")
            
            # Get statistics
            stats = stt.get_statistics()
            print(f"Commands processed: {stats['voice_command_stats']['total_commands']}")
            print(f"Success rate: {stats['voice_command_stats']['success_rate']:.2%}")
            print(f"Noise adaptation: {stats['environment']['adaptation_progress']:.0f}%")
            
            # Get health
            health = stt.get_health_status()
            print(f"Health status: {health['status']}")
            
        except Exception as e:
            print(f"Test failed: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if 'stt' in locals():
                stt.shutdown()
            print("Test complete")
    
    test_enhanced_stt_integration()