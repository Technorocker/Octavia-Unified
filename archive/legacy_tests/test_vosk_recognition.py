#!/usr/bin/env python3
"""
Complete Wake Word + STT Handoff Test
Proves the wake word detection → STT recording → processing workflow works
"""

import json
import queue
import sounddevice as sd
from vosk import Model, KaldiRecognizer
import threading
import time
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

class WakeWordSTTTest:
    def __init__(self):
        self.wake_words = ['octavia', 'hey octavia', 'computer']
        self.state = "LISTENING_FOR_WAKE_WORD"  # LISTENING_FOR_WAKE_WORD, RECORDING_COMMAND, PROCESSING_STT
        self.last_detection_time = 0
        self.detection_cooldown = 3.0
        self.command_timeout = 5.0
        self.command_start_time = 0
        self.recorded_audio = []
        self.stt_recognizer = None
        
        # Load VOSK model
        self.wake_word_model = None
        self.wake_word_recognizer = None
        self.stt_model = None
        self._load_vosk_models()
        
    def _load_vosk_models(self):
        """Load VOSK models for wake word and STT"""
        model_path = "models/vosk/vosk-model-en-us-0.22"
        try:
            print(f"Loading VOSK model from: {model_path}")
            # Use same model for both wake word and STT (simpler)
            self.wake_word_model = Model(model_path)
            self.wake_word_recognizer = KaldiRecognizer(self.wake_word_model, 16000)
            self.stt_model = Model(model_path)
            print("VOSK models loaded successfully")
        except Exception as e:
            print(f"Failed to load VOSK models: {e}")
            sys.exit(1)
    
    def check_for_wake_words(self, text, confidence):
        """Check if text contains wake words"""
        text_lower = text.lower().strip()
        current_time = time.time()
        
        for wake_word in self.wake_words:
            if wake_word in text_lower:
                # Only trigger if enough time has passed since last detection
                if current_time - self.last_detection_time > self.detection_cooldown:
                    print(f"\n*** WAKE WORD DETECTED: '{wake_word}' ***")
                    print(f"    Full text: '{text}'")
                    print(f"    Confidence: {confidence:.2f}")
                    print(f"    Switching to command recording mode...")
                    self.last_detection_time = current_time
                    self._start_command_recording()
                    return True
                else:
                    print(f"WAKE WORD (suppressed duplicate): '{wake_word}'")
        return False
    
    def _start_command_recording(self):
        """Start recording user command after wake word"""
        self.state = "RECORDING_COMMAND"
        self.command_start_time = time.time()
        self.recorded_audio = []
        
        # Create new STT recognizer for command
        self.stt_recognizer = KaldiRecognizer(self.stt_model, 16000)
        
        print(f"*** READY FOR COMMAND - Speak now! ***")
        print(f"    Timeout: {self.command_timeout} seconds")
    
    def _process_command_audio(self, audio_data):
        """Process audio during command recording"""
        current_time = time.time()
        
        # Check timeout
        if current_time - self.command_start_time > self.command_timeout:
            print(f"\n*** COMMAND TIMEOUT - No speech detected ***")
            self._return_to_wake_word_mode()
            return
        
        # Accumulate audio for STT
        self.recorded_audio.append(audio_data)
        
        # Process with STT recognizer
        if self.stt_recognizer.AcceptWaveform(audio_data):
            result = json.loads(self.stt_recognizer.Result())
            text = result.get('text', '').strip()
            confidence = result.get('confidence', 0.0)
            
            if text:
                print(f"\n*** COMMAND RECOGNIZED: '{text}' ***")
                print(f"    Confidence: {confidence:.2f}")
                print(f"    Recording duration: {current_time - self.command_start_time:.1f}s")
                print(f"    Audio chunks collected: {len(self.recorded_audio)}")
                print(f"    -> This would now go to AI processing...")
                self._return_to_wake_word_mode()
        else:
            # Show partial progress
            partial = json.loads(self.stt_recognizer.PartialResult())
            partial_text = partial.get('partial', '').strip()
            if partial_text:
                print(f"Command partial: '{partial_text}'")
    
    def _return_to_wake_word_mode(self):
        """Return to listening for wake word"""
        self.state = "LISTENING_FOR_WAKE_WORD"
        self.recorded_audio = []
        self.stt_recognizer = None
        print(f"\n*** Returning to wake word listening mode ***\n")

def test_wake_word_stt_handoff():
    """Test complete wake word -> STT handoff workflow"""
    
    # Create test instance
    test = WakeWordSTTTest()
    
    # Audio setup
    q = queue.Queue()
    
    def audio_callback(indata, frames, time_info, status):
        if status:
            print(f"Audio status: {status}")
        q.put(bytes(indata))
    
    # Find Kinect microphone
    devices = sd.query_devices()
    kinect_device = None
    for i, device in enumerate(devices):
        if device['max_input_channels'] > 0 and 'xbox nui sensor' in device['name'].lower():
            kinect_device = i
            print(f"Found Kinect: {device['name']} (index {i})")
            break
    
    if kinect_device is None:
        print("Kinect not found, using default input")
        kinect_device = None
    
    print("\n" + "="*60)
    print("WAKE WORD -> STT HANDOFF WORKFLOW TEST")
    print("="*60)
    print("1. Say wake word: 'octavia', 'hey octavia', or 'computer'")
    print("2. Wait for 'READY FOR COMMAND' message")
    print("3. Say a command like 'what time is it' or 'turn on the lights'")
    print("4. System will transcribe and return to wake word mode")
    print("="*60)
    print("Press Ctrl+C to stop\n")
    
    try:
        with sd.RawInputStream(
            samplerate=16000, 
            blocksize=8000,  # Larger blocks work better for Kinect in noisy environment
            device=kinect_device, 
            dtype='int16',
            channels=1, 
            callback=audio_callback
        ):
            
            while True:
                data = q.get()
                
                if test.state == "LISTENING_FOR_WAKE_WORD":
                    # Wake word detection mode
                    if test.wake_word_recognizer.AcceptWaveform(data):
                        result = json.loads(test.wake_word_recognizer.Result())
                        text = result.get('text', '').strip()
                        confidence = result.get('confidence', 0.0)
                        
                        if text:
                            print(f"Wake word check: '{text}' (conf: {confidence:.2f})")
                            test.check_for_wake_words(text, confidence)
                    else:
                        # Check partials for faster detection
                        partial = json.loads(test.wake_word_recognizer.PartialResult())
                        partial_text = partial.get('partial', '').strip()
                        if partial_text:
                            # Only show partials that might contain wake words
                            if any(word in partial_text.lower() for word in test.wake_words):
                                print(f"Wake word partial: '{partial_text}'")
                
                elif test.state == "RECORDING_COMMAND":
                    # Command recording mode
                    test._process_command_audio(data)
    
    except KeyboardInterrupt:
        print("\nStopping...")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_wake_word_stt_handoff()