
import numpy as np
import sounddevice as sd
from typing import List, Tuple

class SimpleKinectBeamformer:
    """
    Simple delay-and-sum beamformer for Kinect microphone array
    Filters audio to focus on user direction and reduce TV interference
    """
    
    def __init__(self, sample_rate: int = 16000, num_mics: int = 4):
        self.sample_rate = sample_rate
        self.num_mics = num_mics
        
        # Kinect microphone positions (approximate, in meters)
        self.mic_positions = np.array([
            [-0.11, 0.0, 0.0],  # Left
            [-0.037, 0.0, 0.0], # Center-left  
            [0.037, 0.0, 0.0],  # Center-right
            [0.11, 0.0, 0.0]    # Right
        ])
        
        # Target direction (user in front of Kinect)
        self.target_direction = np.array([0.0, 1.0, 0.0])  # Forward
        
        # TV direction (assume TV is to the side/behind)
        self.tv_direction = np.array([1.0, 0.5, 0.0])  # Side
        
        # Speed of sound
        self.sound_speed = 343.0  # m/s
        
        # Calculate delays for beamforming
        self.target_delays = self._calculate_delays(self.target_direction)
        self.tv_delays = self._calculate_delays(self.tv_direction)
        
    def _calculate_delays(self, direction: np.ndarray) -> np.ndarray:
        """Calculate time delays for each microphone for given direction"""
        direction_norm = direction / np.linalg.norm(direction)
        
        # Calculate distances from each mic to wavefront
        distances = np.dot(self.mic_positions, direction_norm)
        
        # Convert to time delays (samples)
        time_delays = distances / self.sound_speed
        sample_delays = time_delays * self.sample_rate
        
        # Relative to first microphone
        sample_delays = sample_delays - sample_delays[0]
        
        return sample_delays.astype(int)
    
    def apply_beamforming(self, multi_channel_audio: np.ndarray) -> np.ndarray:
        """
        Apply beamforming to multi-channel audio
        
        Args:
            multi_channel_audio: Shape (samples, channels)
            
        Returns:
            Single channel beamformed audio
        """
        if multi_channel_audio.shape[1] != self.num_mics:
            raise ValueError(f"Expected {self.num_mics} channels, got {multi_channel_audio.shape[1]}")
        
        samples = multi_channel_audio.shape[0]
        
        # Apply delays for target direction (enhance user speech)
        delayed_channels = []
        for i, delay in enumerate(self.target_delays):
            if delay >= 0:
                # Positive delay - pad beginning
                padded = np.pad(multi_channel_audio[:, i], (delay, 0), mode='constant')[:samples]
            else:
                # Negative delay - pad end
                padded = np.pad(multi_channel_audio[:, i], (0, -delay), mode='constant')[-delay:samples-delay]
            
            delayed_channels.append(padded)
        
        # Sum delayed channels
        beamformed = np.sum(delayed_channels, axis=0) / self.num_mics
        
        # Optional: Apply null steering for TV direction
        # This would require more complex processing
        
        return beamformed
    
    def process_audio_stream(self, audio_callback):
        """Process real-time audio stream with beamforming"""
        
        def beamforming_callback(indata, frames, time, status):
            if status:
                print(f"Audio status: {status}")
            
            if indata.shape[1] >= self.num_mics:
                # Apply beamforming
                beamformed = self.apply_beamforming(indata[:, :self.num_mics])
                
                # Convert back to bytes format for compatibility
                beamformed_bytes = (beamformed * 32767).astype(np.int16).tobytes()
                
                # Call original callback with beamformed audio
                audio_callback(beamformed_bytes)
        
        return beamforming_callback


# Integration example:
def integrate_with_voice_system():
    """Example of integrating beamformer with existing voice system"""
    
    beamformer = SimpleKinectBeamformer()
    
    # In your voice system initialization:
    # 1. Check if Kinect supports multi-channel
    # 2. Create beamforming callback
    # 3. Use beamformed audio for wake word and STT
    
    def original_audio_callback(audio_data):
        # Your existing wake word/STT processing
        pass
    
    # Create beamforming wrapper
    beamforming_callback = beamformer.process_audio_stream(original_audio_callback)
    
    # Use in sounddevice stream
    # stream = sd.RawInputStream(
    #     channels=4,  # Multi-channel for beamforming
    #     callback=beamforming_callback,
    #     ...
    # )
