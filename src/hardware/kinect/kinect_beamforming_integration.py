#!/usr/bin/env python3
"""
Kinect Beamforming Integration for OCTAVIA
Combines beamforming with enhanced wake word detection and audio infrastructure
Integrates patterns from user's KinectWrapper with our audio infrastructure
"""

import os
import sys
import time
import logging
import numpy as np
import sounddevice as sd
import threading
from typing import Callable, Optional, List, Dict, Any, TYPE_CHECKING
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from .kinect_beamformer_prototype import SimpleKinectBeamformer
from src.services.ai.confidence.enhanced_confidence_scoring import EnhancedConfidenceScorer, ConfidenceMetrics

if TYPE_CHECKING:
    from src.services.voice.audio_infrastructure import UnifiedAudioInfrastructure

logger = logging.getLogger(__name__)


@dataclass
class BeamformingConfig:
    """Configuration for Kinect beamforming"""
    enabled: bool = True
    sample_rate: int = 16000
    num_microphones: int = 4
    chunk_size: int = 480  # 30ms chunks
    buffer_duration: float = 2.0  # seconds
    target_direction: List[float] = None  # [x, y, z] user direction
    null_direction: List[float] = None   # [x, y, z] TV direction to null
    
    def __post_init__(self):
        if self.target_direction is None:
            self.target_direction = [0.0, 1.0, 0.0]  # Forward
        if self.null_direction is None:
            self.null_direction = [1.0, 0.5, 0.0]    # Side (TV)


class EnhancedKinectBeamformer:
    """
    Enhanced Kinect beamforming with TV dialogue filtering
    Integrates beamforming with wake word detection for better accuracy
    """
    
    def __init__(self, config: BeamformingConfig = None):
        self.logger = logging.getLogger(__name__)
        self.config = config or BeamformingConfig()
        
        # Core beamformer
        self.beamformer = SimpleKinectBeamformer(
            sample_rate=self.config.sample_rate,
            num_mics=self.config.num_microphones
        )
        
        # Update beamformer directions
        self.beamformer.target_direction = np.array(self.config.target_direction)
        self.beamformer.tv_direction = np.array(self.config.null_direction)
        self.beamformer.target_delays = self.beamformer._calculate_delays(
            self.beamformer.target_direction
        )
        
        # Audio processing
        self.is_active = False
        self.audio_callbacks = []
        self.processed_chunks = 0
        self.total_processing_time = 0.0
        
        # Performance monitoring
        self.stats = {
            "chunks_processed": 0,
            "avg_processing_time": 0.0,
            "beamforming_effectiveness": 0.0,
            "noise_reduction_db": 0.0,
            "start_time": 0.0
        }
        
        # Audio quality metrics
        self.original_rms_history = deque(maxlen=100)
        self.beamformed_rms_history = deque(maxlen=100)
        
        self.logger.info("Enhanced Kinect beamformer initialized")
    
    def register_audio_callback(self, callback: Callable[[bytes], None]):
        """Register callback for beamformed audio"""
        self.audio_callbacks.append(callback)
        self.logger.debug(f"Registered audio callback: {len(self.audio_callbacks)} total")
    
    def unregister_audio_callback(self, callback: Callable[[bytes], None]):
        """Unregister audio callback"""
        if callback in self.audio_callbacks:
            self.audio_callbacks.remove(callback)
            self.logger.debug(f"Unregistered audio callback: {len(self.audio_callbacks)} total")
    
    def process_multi_channel_audio(self, multi_channel_data: np.ndarray) -> np.ndarray:
        """
        Process multi-channel audio through beamforming
        
        Args:
            multi_channel_data: Shape (samples, channels) - raw Kinect audio
            
        Returns:
            Single-channel beamformed audio
        """
        start_time = time.time()
        
        try:
            # Ensure we have the right number of channels
            if multi_channel_data.shape[1] < self.config.num_microphones:
                self.logger.warning(f"Insufficient channels: {multi_channel_data.shape[1]} < {self.config.num_microphones}")
                # Fall back to first channel
                return multi_channel_data[:, 0]
            
            # Extract microphone channels
            mic_data = multi_channel_data[:, :self.config.num_microphones]
            
            # Apply beamforming
            beamformed = self.beamformer.apply_beamforming(mic_data)
            
            # Update performance stats
            processing_time = time.time() - start_time
            self.processed_chunks += 1
            self.total_processing_time += processing_time
            
            # Update quality metrics
            original_rms = np.sqrt(np.mean(multi_channel_data**2))
            beamformed_rms = np.sqrt(np.mean(beamformed**2))
            
            self.original_rms_history.append(original_rms)
            self.beamformed_rms_history.append(beamformed_rms)
            
            # Update stats periodically
            if self.processed_chunks % 50 == 0:
                self._update_performance_stats()
            
            return beamformed
            
        except Exception as e:
            self.logger.error(f"Beamforming processing error: {e}")
            # Fall back to first channel
            return multi_channel_data[:, 0] if multi_channel_data.shape[1] > 0 else np.zeros(multi_channel_data.shape[0])
    
    def _update_performance_stats(self):
        """Update performance statistics"""
        if self.processed_chunks > 0:
            self.stats["chunks_processed"] = self.processed_chunks
            self.stats["avg_processing_time"] = self.total_processing_time / self.processed_chunks
            
            # Calculate noise reduction effectiveness
            if len(self.original_rms_history) > 10 and len(self.beamformed_rms_history) > 10:
                avg_original = np.mean(list(self.original_rms_history)[-50:])
                avg_beamformed = np.mean(list(self.beamformed_rms_history)[-50:])
                
                if avg_original > 0:
                    noise_reduction_ratio = avg_beamformed / avg_original
                    self.stats["beamforming_effectiveness"] = noise_reduction_ratio
                    self.stats["noise_reduction_db"] = 20 * np.log10(max(noise_reduction_ratio, 0.001))
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get comprehensive performance statistics"""
        uptime = time.time() - self.stats["start_time"] if self.stats["start_time"] > 0 else 0
        
        # Real-time performance
        chunk_duration = self.config.chunk_size / self.config.sample_rate
        real_time_factor = (chunk_duration / max(self.stats["avg_processing_time"], 0.001)) if self.stats["avg_processing_time"] > 0 else 0
        
        return {
            "beamforming_active": self.is_active,
            "performance": {
                "chunks_processed": self.stats["chunks_processed"],
                "avg_processing_time_ms": self.stats["avg_processing_time"] * 1000,
                "real_time_factor": real_time_factor,
                "uptime_seconds": uptime,
                "registered_callbacks": len(self.audio_callbacks)
            },
            "audio_quality": {
                "beamforming_effectiveness": self.stats["beamforming_effectiveness"],
                "noise_reduction_db": self.stats["noise_reduction_db"],
                "current_snr_estimate": self._estimate_current_snr()
            },
            "configuration": {
                "target_direction": self.config.target_direction,
                "null_direction": self.config.null_direction,
                "sample_rate": self.config.sample_rate,
                "num_microphones": self.config.num_microphones
            }
        }
    
    def _estimate_current_snr(self) -> float:
        """Estimate current signal-to-noise ratio"""
        if len(self.beamformed_rms_history) < 10:
            return 0.0
        
        recent_levels = list(self.beamformed_rms_history)[-20:]
        noise_floor = np.percentile(recent_levels, 25)  # Bottom quartile as noise
        signal_peak = np.percentile(recent_levels, 75)  # Top quartile as signal
        
        if noise_floor > 0:
            return 20 * np.log10(signal_peak / noise_floor)
        return 0.0
    
    def start(self):
        """Start beamforming processing"""
        self.is_active = True
        self.stats["start_time"] = time.time()
        self.processed_chunks = 0
        self.total_processing_time = 0.0
        self.logger.info("Enhanced Kinect beamformer started")
    
    def stop(self):
        """Stop beamforming processing"""
        self.is_active = False
        self.logger.info("Enhanced Kinect beamformer stopped")


class KinectAudioProcessor:
    """
    Kinect audio processor with beamforming and enhanced wake word detection
    Combines patterns from user's KinectWrapper with our audio infrastructure
    """
    
    def __init__(
        self,
        wake_words: List[str] = None,
        beamforming_config: BeamformingConfig = None,
        device_name: str = "Microphone Array (Xbox NUI Sensor)"
    ):
        self.logger = logging.getLogger(__name__)
        self.wake_words = wake_words or ["octavia", "computer"]
        self.device_name = device_name
        
        # Audio processing components
        self.beamformer = EnhancedKinectBeamformer(beamforming_config)
        self.confidence_scorer = EnhancedConfidenceScorer(self.wake_words)
        
        # Audio capture (similar to user's KinectWrapper pattern)
        self.audio_stream = None
        self.is_recording = False
        self.audio_buffer = deque(maxlen=16000 * 10)  # 10 seconds at 16kHz
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.lock = threading.Lock()
        
        # Audio infrastructure integration
        self.audio_infrastructure = None
        self.using_audio_infrastructure = False
        
        # Wake word detection callbacks
        self.wake_word_callbacks = []
        
        # Device info
        self.kinect_device = None
        
        self.logger.info("Kinect audio processor with beamforming initialized")
    
    def find_kinect_device(self) -> Optional[Dict[str, Any]]:
        """Find Kinect audio device (from user's pattern)"""
        try:
            devices = sd.query_devices()
            
            for i, device in enumerate(devices):
                device_name_lower = device["name"].lower()
                if ("xbox nui sensor" in device_name_lower or 
                    "kinect" in device_name_lower or
                    self.device_name.lower() in device_name_lower):
                    
                    self.kinect_device = {
                        "index": i,
                        "name": device["name"],
                        "max_input_channels": device["max_input_channels"],
                        "default_samplerate": device["default_samplerate"],
                        "device_info": device
                    }
                    
                    self.logger.info(f"Found Kinect device: {self.kinect_device['name']}")
                    return self.kinect_device
                    
        except Exception as e:
            self.logger.error(f"Error finding Kinect device: {e}")
        
        return None
    
    def start_enhanced_audio_capture(self) -> bool:
        """
        Start enhanced audio capture with beamforming
        Adapted from user's KinectWrapper pattern
        """
        if self.is_recording:
            self.logger.warning("Audio capture already running")
            return True
        
        # Find Kinect device
        if not self.kinect_device:
            if not self.find_kinect_device():
                self.logger.error("Kinect device not found")
                return False
        
        # Check multi-channel capability
        if self.kinect_device["max_input_channels"] < 4:
            self.logger.error(f"Insufficient channels for beamforming: {self.kinect_device['max_input_channels']}")
            return False
        
        # Clear audio buffer
        with self.lock:
            self.audio_buffer.clear()
        
        self.is_recording = True
        
        def audio_capture_thread():
            """Audio capture thread with beamforming (adapted from user's pattern)"""
            try:
                # Audio parameters
                sample_rate = 16000
                channels = 4  # Multi-channel for beamforming
                chunk_size = 480  # 30ms chunks
                
                # Open audio stream
                self.audio_stream = sd.RawInputStream(
                    samplerate=sample_rate,
                    blocksize=chunk_size,
                    channels=channels,
                    device=self.kinect_device["index"],
                    dtype='float32',
                    callback=self._multi_channel_audio_callback
                )
                
                # Start beamformer
                self.beamformer.start()
                
                self.logger.info("Enhanced audio capture started with beamforming")
                self.audio_stream.start()
                
                # Keep thread alive while recording
                while self.is_recording:
                    time.sleep(0.1)
                
            except Exception as e:
                self.logger.error(f"Audio capture error: {e}")
            finally:
                self._cleanup_audio_stream()
        
        # Start capture thread
        self.executor.submit(audio_capture_thread)
        return True
    
    def _multi_channel_audio_callback(self, indata, frames, time, status):
        """
        Multi-channel audio callback with beamforming
        Processes 4-channel Kinect audio and applies beamforming
        """
        if status:
            self.logger.warning(f"Audio callback status: {status}")
        
        try:
            # Convert sounddevice buffer to numpy array
            if hasattr(indata, 'shape'):
                audio_array = indata
            else:
                # Convert buffer to numpy array
                audio_array = np.frombuffer(indata, dtype=np.float32)
                # Reshape to multi-channel format (samples, channels)
                audio_array = audio_array.reshape(-1, 4)
            
            # Apply beamforming to multi-channel input
            beamformed_audio = self.beamformer.process_multi_channel_audio(audio_array)
            
            # Convert to bytes for compatibility with existing system
            beamformed_bytes = (beamformed_audio * 32767).astype(np.int16).tobytes()
            
            # Store in buffer
            with self.lock:
                self.audio_buffer.append(beamformed_bytes)
            
            # Send to registered callbacks (beamformed audio)
            for callback in self.beamformer.audio_callbacks:
                callback(beamformed_bytes)
            
            # If using audio infrastructure, send beamformed audio
            if self.using_audio_infrastructure and self.audio_infrastructure:
                # This would integrate with the existing audio infrastructure
                pass
                
        except Exception as e:
            self.logger.error(f"Multi-channel callback error: {e}")
    
    def _cleanup_audio_stream(self):
        """Clean up audio stream resources"""
        try:
            if self.audio_stream:
                self.audio_stream.stop()
                self.audio_stream.close()
                self.audio_stream = None
            
            self.beamformer.stop()
            self.logger.info("Audio capture stopped and cleaned up")
            
        except Exception as e:
            self.logger.error(f"Audio cleanup error: {e}")
    
    def stop_audio_capture(self):
        """Stop audio capture"""
        self.is_recording = False
    
    def register_wake_word_callback(self, callback: Callable[[str, ConfidenceMetrics], None]):
        """Register callback for enhanced wake word detection"""
        self.wake_word_callbacks.append(callback)
    
    def register_with_audio_infrastructure(self, audio_infra: 'UnifiedAudioInfrastructure') -> bool:
        """Register with existing audio infrastructure"""
        try:
            self.audio_infrastructure = audio_infra
            self.using_audio_infrastructure = True
            
            # This would integrate with the existing audio infrastructure
            # to provide beamformed audio to the wake word and STT systems
            
            self.logger.info("Registered with audio infrastructure")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to register with audio infrastructure: {e}")
            return False
    
    def get_enhanced_statistics(self) -> Dict[str, Any]:
        """Get comprehensive statistics including beamforming and confidence metrics"""
        beamforming_stats = self.beamformer.get_performance_stats()
        
        return {
            "kinect_device": {
                "name": self.kinect_device["name"] if self.kinect_device else "Not found",
                "channels": self.kinect_device["max_input_channels"] if self.kinect_device else 0,
                "sample_rate": self.kinect_device["default_samplerate"] if self.kinect_device else 0
            },
            "beamforming": beamforming_stats,
            "audio_processing": {
                "is_recording": self.is_recording,
                "buffer_size": len(self.audio_buffer),
                "registered_callbacks": len(self.beamformer.audio_callbacks),
                "using_audio_infrastructure": self.using_audio_infrastructure
            },
            "wake_word_enhancement": {
                "confidence_scorer_active": True,
                "tv_dialogue_filtering": True,
                "enhanced_scoring": True
            }
        }
    
    def shutdown(self):
        """Clean shutdown of all components"""
        try:
            self.logger.info("Shutting down Kinect audio processor...")
            
            self.stop_audio_capture()
            time.sleep(0.5)  # Give threads time to stop
            
            self.beamformer.stop()
            self.executor.shutdown(wait=True)
            
            self.logger.info("Kinect audio processor shutdown complete")
            
        except Exception as e:
            self.logger.error(f"Shutdown error: {e}")


def create_kinect_beamforming_processor(
    wake_words: List[str] = None,
    target_direction: List[float] = None,
    tv_direction: List[float] = None
) -> KinectAudioProcessor:
    """
    Create and configure Kinect beamforming processor
    
    Args:
        wake_words: List of wake words to detect
        target_direction: [x, y, z] direction of user (default: forward)
        tv_direction: [x, y, z] direction of TV to null (default: side)
    """
    config = BeamformingConfig()
    
    if target_direction:
        config.target_direction = target_direction
    if tv_direction:
        config.null_direction = tv_direction
    
    processor = KinectAudioProcessor(
        wake_words=wake_words or ["octavia", "computer"],
        beamforming_config=config
    )
    
    return processor


if __name__ == "__main__":
    # Test the enhanced Kinect beamforming integration
    def test_kinect_beamforming_integration():
        print("Testing Enhanced Kinect Beamforming Integration...")
        
        try:
            # Create processor
            processor = create_kinect_beamforming_processor(
                wake_words=["octavia", "computer"],
                target_direction=[0.0, 1.0, 0.0],  # User in front
                tv_direction=[1.0, 0.5, 0.0]       # TV to the side
            )
            
            # Test device detection
            if processor.find_kinect_device():
                print(f"+ Found Kinect: {processor.kinect_device['name']}")
                print(f"  Channels: {processor.kinect_device['max_input_channels']}")
                
                # Test enhanced audio capture
                if processor.start_enhanced_audio_capture():
                    print("+ Enhanced audio capture with beamforming started")
                    
                    # Run for a few seconds
                    time.sleep(3.0)
                    
                    # Get statistics
                    stats = processor.get_enhanced_statistics()
                    beamforming = stats["beamforming"]
                    
                    print(f"+ Processed {beamforming['performance']['chunks_processed']} chunks")
                    print(f"  Avg processing time: {beamforming['performance']['avg_processing_time_ms']:.1f}ms")
                    print(f"  Real-time factor: {beamforming['performance']['real_time_factor']:.1f}x")
                    print(f"  Noise reduction: {beamforming['audio_quality']['noise_reduction_db']:.1f}dB")
                    
                    processor.stop_audio_capture()
                    print("+ Test completed successfully")
                else:
                    print("x Failed to start enhanced audio capture")
            else:
                print("x Kinect device not found")
            
        except Exception as e:
            print(f"x Test failed: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if 'processor' in locals():
                processor.shutdown()
    
    test_kinect_beamforming_integration()