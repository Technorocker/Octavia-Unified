#!/usr/bin/env python3
"""
Simple TTS Test - Just test TTS generation and playback
"""

import sys
import os
import io
import wave
import numpy as np
import sounddevice as sd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.services.voice.styletts2_integration import OptimizedStyleTTS2Engine

def test_tts():
    print("Testing TTS generation and playback...")
    
    try:
        # Initialize TTS
        print("Initializing TTS engine...")
        tts_engine = OptimizedStyleTTS2Engine()
        
        if not tts_engine.initialize():
            print("TTS initialization failed")
            return
        
        print("TTS engine ready")
        
        # Test different phrases
        test_phrases = [
            "Hello, this is a test",
            "Where is Paris",
            "I heard you say: testing one two three"
        ]
        
        for i, phrase in enumerate(test_phrases):
            print(f"\\nTest {i+1}: '{phrase}'")
            
            # Generate audio
            audio_bytes = tts_engine.synthesize_speech(phrase)
            
            if audio_bytes:
                print(f"Generated {len(audio_bytes)} bytes of audio")
                
                # Play audio
                try:
                    audio_io = io.BytesIO(audio_bytes)
                    with wave.open(audio_io, 'rb') as wav_file:
                        audio_data = wav_file.readframes(wav_file.getnframes())
                        audio_array = np.frombuffer(audio_data, dtype=np.int16)
                        
                        print(f"Playing audio: {len(audio_array)} samples at {wav_file.getframerate()}Hz")
                        sd.play(audio_array, samplerate=wav_file.getframerate())
                        sd.wait()
                        print("Playback complete")
                        
                except Exception as e:
                    print(f"Playback error: {e}")
            else:
                print("No audio generated")
            
            input("Press Enter for next test...")
        
        print("\\nTTS test complete")
        
    except Exception as e:
        print(f"TTS test error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_tts()