"""
StyleTTS2 Integration - Simple wrapper for the core engine
Provides clean interface for easy integration into voice systems
Follows the established engine/integration pattern
Supports audio infrastructure integration for coordinated audio handling
"""

import os
import logging
import io
import wave
import warnings
from typing import Optional, Dict, Any, List, TYPE_CHECKING
from pathlib import Path

# Suppress PyTorch warnings for cleaner logs
warnings.filterwarnings("ignore", message=".*torch.nn.utils.weight_norm.*")
warnings.filterwarnings("ignore", message=".*dropout.*num_layers.*")

from .tts_engine import StyleTTS2Engine, StyleTTS2Config

if TYPE_CHECKING:
    from .audio_infrastructure import UnifiedAudioInfrastructure


class SimpleStyleTTS2Integration:
    """
    Simple integration wrapper for StyleTTS2 engine
    Provides clean interface while leveraging enterprise-grade core engine
    Supports audio infrastructure integration for coordinated audio handling
    """
    
    def __init__(
        self,
        styletts2_path: str = "models/styletts2",
        speaker_file: str = None,
        voice_settings: Dict[str, float] = None
    ):
        self.logger = logging.getLogger(__name__)
        
        # Create optimized config for voice system integration
        self.config = StyleTTS2Config(
            STYLETTS2_PATH=Path(styletts2_path),
            WARMUP_ENABLED=True,
            PRELOAD_SPEAKERS=True,
            CACHE_SPEAKERS=True,
            DIFFUSION_STEPS=5,  # Balanced speed/quality
            ALPHA=voice_settings.get("alpha", 0.3) if voice_settings else 0.3,
            BETA=voice_settings.get("beta", 0.7) if voice_settings else 0.7
        )
        
        # Initialize core engine
        self.engine = StyleTTS2Engine(self.config)
        self.speaker_file = speaker_file
        
        # Audio infrastructure integration
        self.audio_infrastructure = None
        self.state_callback_id = None
        self.using_audio_infrastructure = False
        self.playback_in_progress = False
        
        self.logger.info("Simple StyleTTS2 Integration initialized")
    
    def initialize(self, speaker_file: str = None) -> bool:
        """Initialize the TTS engine with speaker file"""
        target_speaker = speaker_file or self.speaker_file
        return self.engine.initialize(target_speaker)
    
    def synthesize_speech(
        self,
        text: str,
        voice_id: str = "default",
        speed: float = 1.0,
        output_format: str = "wav",
        speaker_file: str = None
    ) -> Optional[bytes]:
        """
        Synthesize speech with simple interface
        
        Args:
            text: Text to synthesize
            voice_id: Voice identifier (maintained for compatibility)
            speed: Speech speed (not implemented yet)
            output_format: Output format (always WAV)
            speaker_file: Optional speaker file override
            
        Returns:
            Audio bytes in WAV format or None if failed
        """
        target_speaker = speaker_file or self.speaker_file
        return self.engine.synthesize_speech(text, target_speaker)
    
    def clone_voice(self, voice_id: str, reference_audio_path: str) -> bool:
        """Clone a voice for later use (placeholder for compatibility)"""
        if os.path.exists(reference_audio_path):
            self.logger.info(f"Voice cloning noted for {voice_id}: {reference_audio_path}")
            return True
        return False
    
    def list_voices(self) -> List[Dict[str, Any]]:
        """List available voices"""
        voices = [{"id": "default", "name": "Default Voice", "is_default": True}]
        
        if self.speaker_file:
            voices.append({
                "id": "cloned",
                "name": "Cloned Voice",
                "is_default": False,
                "speaker_file": self.speaker_file
            })
        
        return voices
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        core_stats = self.engine.get_statistics()
        
        return {
            "status": "active" if self.engine.model_ready else "inactive",
            "synthesis_count": core_stats.get("total_syntheses", 0),
            "success_rate": core_stats.get("success_rate", 0.0),
            "avg_synthesis_time": core_stats.get("recent_avg_synthesis_time", 0.0),
            "model_load_time": core_stats.get("model_load_time", 0.0),
            "warmup_completed": core_stats.get("warmup_completed", False),
            "device": core_stats.get("config", {}).get("device", "unknown"),
            "speaker_cache_hit_rate": core_stats.get("speaker_cache", {}).get("hit_rate", 0.0)
        }
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get comprehensive health status"""
        core_health = self.engine.get_health_status()
        
        return {
            "initialized": core_health.get("model_ready", False),
            "warmup_completed": core_health.get("warmup_completed", False),
            "status": core_health.get("status", "unknown"),
            "device": self.config.DEVICE,
            "total_syntheses": core_health.get("total_syntheses", 0),
            "success_rate": core_health.get("success_rate", 0.0),
            "avg_synthesis_time": core_health.get("avg_synthesis_time", 0.0),
            "issues": core_health.get("issues", []),
            "has_default_speaker": self.speaker_file is not None,
            "sample_rate": self.config.SAMPLE_RATE
        }
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive statistics (for compatibility with voice system)"""
        return self.engine.get_statistics()
    
    def optimize_memory(self):
        """Optimize memory usage"""
        try:
            import torch
            import gc
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            
            self.logger.debug("Memory optimization completed")
        except Exception as e:
            self.logger.warning(f"Memory optimization failed: {e}")
    
    def shutdown(self):
        """Clean shutdown"""
        try:
            self.logger.info("Shutting down Simple StyleTTS2 Integration...")
            
            # Unregister from audio infrastructure first
            if self.using_audio_infrastructure:
                self.unregister_from_audio_infrastructure()
            
            self.engine.shutdown()
            self.logger.info("Simple StyleTTS2 Integration shutdown complete")
        except Exception as e:
            self.logger.error(f"Shutdown error: {e}")
    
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
            
            # Register state callback to monitor audio stream state
            self.state_callback_id = audio_infra.register_state_callback(
                self._audio_state_callback,
                "tts_state_monitor"
            )
            
            self.using_audio_infrastructure = True
            self.logger.info("Registered with audio infrastructure for TTS coordination")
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
            if self.audio_infrastructure and self.state_callback_id:
                success = self.audio_infrastructure.unregister_callback(self.state_callback_id)
                
                if success:
                    self.audio_infrastructure = None
                    self.state_callback_id = None
                    self.using_audio_infrastructure = False
                    self.logger.info("Unregistered from audio infrastructure")
                    return True
                else:
                    self.logger.warning("Failed to unregister from audio infrastructure")
                    return False
            
            return True  # Already unregistered
            
        except Exception as e:
            self.logger.error(f"Error unregistering from audio infrastructure: {e}")
            return False
    
    def synthesize_and_play_through_infrastructure(
        self,
        text: str,
        voice_id: str = "default",
        speaker_file: str = None
    ) -> bool:
        """
        Synthesize speech and play through audio infrastructure
        
        Args:
            text: Text to synthesize
            voice_id: Voice identifier (maintained for compatibility)
            speaker_file: Optional speaker file override
            
        Returns:
            bool: True if synthesis and playback successful
        """
        if not self.using_audio_infrastructure:
            self.logger.warning("Cannot play through infrastructure - not registered")
            return False
        
        try:
            # Generate TTS audio
            self.playback_in_progress = True
            audio_bytes = self.synthesize_speech(text, voice_id, speaker_file=speaker_file)
            
            if not audio_bytes:
                self.logger.error("TTS synthesis failed")
                return False
            
            # Play through audio infrastructure's output system
            # Note: This would require audio infrastructure to support output
            # For now, we'll use the existing playback method
            success = self._play_audio_bytes(audio_bytes)
            
            return success
            
        except Exception as e:
            self.logger.error(f"Error playing TTS through infrastructure: {e}")
            return False
        finally:
            self.playback_in_progress = False
    
    def _play_audio_bytes(self, audio_bytes: bytes) -> bool:
        """
        Play audio bytes using system audio output
        
        Args:
            audio_bytes: WAV audio data
            
        Returns:
            bool: True if playback successful
        """
        try:
            import sounddevice as sd
            import numpy as np
            
            # Read WAV data
            with io.BytesIO(audio_bytes) as audio_buffer:
                with wave.open(audio_buffer, "rb") as wav_file:
                    frames = wav_file.getnframes()
                    sample_rate = wav_file.getframerate()
                    channels = wav_file.getnchannels()
                    audio_data = wav_file.readframes(frames)
            
            # Convert to numpy array
            audio_array = np.frombuffer(audio_data, dtype=np.int16)
            
            # Reshape for multi-channel if needed
            if channels > 1:
                audio_array = audio_array.reshape(-1, channels)
            
            # Play audio
            sd.play(audio_array, samplerate=sample_rate)
            sd.wait()  # Wait for playback to complete
            
            self.logger.debug(f"TTS playback completed ({len(audio_array)} samples)")
            return True
            
        except Exception as e:
            self.logger.error(f"Audio playback error: {e}")
            return False
    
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
                if self.playback_in_progress:
                    self.logger.info("Stopping TTS playback due to audio error")
                    self.playback_in_progress = False
            
            elif new_state == AudioStreamState.STOPPED:
                self.logger.info("Audio infrastructure stopped")
                if self.playback_in_progress:
                    self.logger.info("TTS playback interrupted by audio stop")
                    self.playback_in_progress = False
                    
        except Exception as e:
            self.logger.error(f"Error handling audio state change: {e}")
    
    def is_using_audio_infrastructure(self) -> bool:
        """Check if currently using audio infrastructure"""
        return self.using_audio_infrastructure
    
    def is_playing(self) -> bool:
        """Check if currently playing audio"""
        return self.playback_in_progress


# Legacy compatibility class (maintains old interface)
class OptimizedStyleTTS2Engine(SimpleStyleTTS2Integration):
    """
    Legacy compatibility wrapper
    Maintains the old interface while using the new modular architecture
    """
    
    def __init__(self, styletts2_path: str = "models/styletts2"):
        super().__init__(styletts2_path)
        self.logger.info("Legacy OptimizedStyleTTS2Engine initialized (using new architecture)")


# Convenience function
def create_styletts2_integration(
    styletts2_path: str = "models/styletts2",
    speaker_file: str = None,
    voice_settings: Dict[str, float] = None
) -> SimpleStyleTTS2Integration:
    """Create and initialize StyleTTS2 integration"""
    integration = SimpleStyleTTS2Integration(styletts2_path, speaker_file, voice_settings)
    
    if not integration.initialize():
        raise RuntimeError("Failed to initialize StyleTTS2 integration")
    
    return integration


if __name__ == "__main__":
    # Fix relative imports for direct testing
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
    
    from src.services.voice.styletts2_engine import StyleTTS2Engine, StyleTTS2Config
    
    # Test the StyleTTS2 integration
    def test_styletts2_integration():
        print("Testing StyleTTS2 Integration...")
        
        try:
            # Create and initialize
            integration = SimpleStyleTTS2Integration()
            
            # Test with speaker file if available
            speaker_file = "models/StyleTTS2/speakers/jarvis_speaker.wav"
            if os.path.exists(speaker_file):
                print(f"Using speaker file: {speaker_file}")
            else:
                speaker_file = None
                print("No speaker file found, using default voice")
            
            if not integration.initialize(speaker_file):
                print("Failed to initialize integration")
                return
            
            print("Integration initialized successfully")
            
            # Test synthesis
            test_text = "Hello, this is a test of the StyleTTS2 integration wrapper."
            audio_bytes = integration.synthesize_speech(test_text)
            
            if audio_bytes:
                print(f"Synthesis successful: {len(audio_bytes)} bytes")
                
                # Save test output
                with open("test_styletts2_integration.wav", "wb") as f:
                    f.write(audio_bytes)
                print("Test audio saved to test_styletts2_integration.wav")
            else:
                print("Synthesis failed")
            
            # Get performance stats
            stats = integration.get_performance_stats()
            print(f"Success rate: {stats['success_rate']:.2%}")
            print(f"Average synthesis time: {stats['avg_synthesis_time']:.3f}s")
            
            # Get health status
            health = integration.get_health_status()
            print(f"Health status: {health['status']}")
            print(f"Warmup completed: {health['warmup_completed']}")
            
        except Exception as e:
            print(f"Test failed: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if 'integration' in locals():
                integration.shutdown()
            print("Test complete")
    
    test_styletts2_integration()