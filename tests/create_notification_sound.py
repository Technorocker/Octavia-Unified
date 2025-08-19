#!/usr/bin/env python3
"""
Create a simple notification sound for wake word acknowledgment
"""

import numpy as np
import wave
import os

def create_notification_sound():
    """Create a simple, pleasant notification sound"""
    
    # Create sounds directory
    os.makedirs("sounds", exist_ok=True)
    
    # Audio parameters
    sample_rate = 16000
    duration = 0.3  # 300ms
    
    # Create a pleasant two-tone chime
    t = np.linspace(0, duration, int(sample_rate * duration))
    
    # First tone (higher pitch)
    tone1 = 0.3 * np.sin(2 * np.pi * 1000 * t) * np.exp(-3 * t)  # 1000Hz, fading
    
    # Second tone (lower pitch) - slight delay
    t2 = np.linspace(0, duration * 0.7, int(sample_rate * duration * 0.7))
    tone2 = 0.2 * np.sin(2 * np.pi * 600 * t2) * np.exp(-2 * t2)  # 600Hz, fading
    
    # Combine tones
    combined = np.zeros_like(t)
    combined[:len(tone1)] += tone1
    combined[int(len(t) * 0.3):int(len(t) * 0.3) + len(tone2)] += tone2
    
    # Normalize
    combined = combined / np.max(np.abs(combined)) * 0.8
    
    # Convert to 16-bit
    audio_data = (combined * 32767).astype(np.int16)
    
    # Save as WAV
    filename = "sounds/wake_acknowledged.wav"
    with wave.open(filename, 'w') as wav_file:
        wav_file.setnchannels(1)  # Mono
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio_data.tobytes())
    
    print(f"Created notification sound: {filename}")
    print("This will play when wake word is detected")

if __name__ == "__main__":
    create_notification_sound()