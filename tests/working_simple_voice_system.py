#!/usr/bin/env python3
"""
Simplified Voice System for OCTAVIA
Focus: Get voice commands to AI quickly and reliably
- Simple wake word detection with VOSK
- WAV notification sound
- Whisper STT for commands  
- Direct to AI processing
"""

import json
import queue
import sounddevice as sd
from vosk import Model, KaldiRecognizer
import threading
import time
import os
import sys
import wave
import numpy as np
import io
from typing import Optional, Callable

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.services.voice.enhanced_stt_engine import EnhancedSTTEngine, EnhancedSTTConfig
from src.services.voice.styletts2_integration import OptimizedStyleTTS2Engine

class SimpleVoiceSystem:
    """Simplified voice system focused on reliability over complexity"""
    
    def __init__(self, 
                 wake_words: list = None,
                 notification_sound: str = None):
        
        self.wake_words = wake_words or ["octavia"]
        self.notification_sound = notification_sound or "sounds/wake_acknowledged.wav"
        
        # State management
        self.state = "LISTENING"  # LISTENING, RECORDING, PROCESSING
        self.running = False
        self.last_detection = 0
        self.detection_cooldown = 1.5  # Even faster detection
        self.last_tts_end = 0  # Track when TTS finished
        self.tts_cooldown = 3.0  # Prevent wake word detection for 3s after TTS
        
        # Audio
        self.audio_queue = queue.Queue()
        self.kinect_device = self._find_kinect()
        
        # Wake word detection (small, fast)
        self.wake_word_model = None
        self.wake_word_recognizer = None
        self._load_wake_word_model()
        
        # STT for commands (your existing enhanced engine)
        self.stt_engine = None
        self._init_stt_engine()
        
        # TTS for responses
        self.tts_engine = None
        self._init_tts_engine()
        
        # Real-time transcription for debugging
        self.live_transcription = True
        self.live_stt_recognizer = None
        
    def _find_kinect(self) -> Optional[int]:
        """Find Kinect microphone"""
        devices = sd.query_devices()
        for i, device in enumerate(devices):
            if device['max_input_channels'] > 0 and 'xbox nui sensor' in device['name'].lower():
                print(f"Found Kinect: {device['name']} (index {i})")
                return i
        print("Kinect not found, using default input")
        return None
    
    def _load_wake_word_model(self):
        """Load smaller VOSK model just for wake words"""
        # TODO: Use smaller model if available
        model_path = "models/vosk/vosk-model-en-us-0.22"
        try:
            print(f"Loading wake word model: {model_path}")
            self.wake_word_model = Model(model_path)
            self.wake_word_recognizer = KaldiRecognizer(self.wake_word_model, 16000)
            print("Wake word model loaded")
        except Exception as e:
            print(f"Failed to load wake word model: {e}")
            sys.exit(1)
    
    def _init_stt_engine(self):
        """Initialize your existing enhanced STT engine"""
        try:
            print("Initializing enhanced STT engine...")
            config = EnhancedSTTConfig(
                MODEL_NAME="large-v3-turbo",  # Fast, accurate
                CACHE_ENABLED=True,
                VAD_ENABLED=True
            )
            self.stt_engine = EnhancedSTTEngine(config)
            if self.stt_engine.initialize():
                print("STT engine ready")
                
                # Initialize live transcription recognizer for debugging
                self.live_stt_recognizer = KaldiRecognizer(self.wake_word_model, 16000)
                print("Live transcription enabled")
            else:
                print("STT engine failed to initialize")
                sys.exit(1)
        except Exception as e:
            print(f"STT engine error: {e}")
            sys.exit(1)
    
    def _init_tts_engine(self):
        """Initialize TTS engine"""
        try:
            print("Initializing TTS engine...")
            self.tts_engine = OptimizedStyleTTS2Engine()
            if self.tts_engine.initialize():
                print("TTS engine ready")
            else:
                print("TTS engine failed to initialize")
                sys.exit(1)
        except Exception as e:
            print(f"TTS engine error: {e}")
            sys.exit(1)
    
    def _play_notification(self):
        """Play simple notification sound"""
        try:
            if os.path.exists(self.notification_sound):
                # Simple WAV playback using sounddevice
                data, fs = sf.read(self.notification_sound)
                sd.play(data, fs)
            else:
                # Fallback: simple beep using numpy
                duration = 0.2  # 200ms
                sample_rate = 16000
                t = np.linspace(0, duration, int(sample_rate * duration))
                beep = 0.3 * np.sin(2 * np.pi * 800 * t)  # 800Hz beep
                sd.play(beep, sample_rate)
                print("*BEEP* (Ready for command)")
        except Exception as e:
            print(f"Notification sound error: {e}")
            print("*** READY FOR COMMAND ***")  # Fallback to text
    
    def _audio_callback(self, indata, frames, time_info, status):
        """Audio callback - just queue the data"""
        if status:
            print(f"Audio status: {status}")
        if self.running:
            self.audio_queue.put(bytes(indata))
    
    def _check_wake_word(self, text: str) -> bool:
        """Simple wake word detection"""
        text_lower = text.lower().strip()
        current_time = time.time()
        
        # Prevent wake word detection too soon after TTS
        if current_time - self.last_tts_end < self.tts_cooldown:
            return False
        
        for wake_word in self.wake_words:
            if wake_word in text_lower:
                if current_time - self.last_detection > self.detection_cooldown:
                    print(f"\n*** WAKE WORD: '{wake_word}' ***")
                    self.last_detection = current_time
                    return True
                else:
                    print(f"Wake word cooldown: '{wake_word}'")
        return False
    
    def _record_command_with_live_transcription(self, timeout: float = 6.0) -> Optional[bytes]:
        """Record audio for command with live transcription feedback"""
        print("*** RECORDING COMMAND - Speak now! ***")
        start_time = time.time()
        audio_chunks = []
        last_partial = ""
        
        while time.time() - start_time < timeout:
            try:
                chunk = self.audio_queue.get(timeout=0.1)
                audio_chunks.append(chunk)
                
                # Live transcription for debugging
                if self.live_stt_recognizer and self.live_transcription:
                    try:
                        if self.live_stt_recognizer.AcceptWaveform(chunk):
                            result = json.loads(self.live_stt_recognizer.Result())
                            text = result.get('text', '').strip()
                            if text and text != last_partial:
                                print(f"LIVE: '{text}'")
                                last_partial = text
                        else:
                            partial = json.loads(self.live_stt_recognizer.PartialResult())
                            partial_text = partial.get('partial', '').strip()
                            if partial_text and partial_text != last_partial and len(partial_text) > 3:
                                print(f"Live partial: '{partial_text}'")
                                last_partial = partial_text
                    except:
                        pass  # Ignore live transcription errors
                        
                # Show progress
                elapsed = time.time() - start_time
                if int(elapsed) != int(elapsed - 0.1):  # Every second
                    remaining = timeout - elapsed
                    print(f"Recording... {remaining:.1f}s remaining")
                
            except queue.Empty:
                continue
        
        if audio_chunks:
            # Combine all chunks
            audio_data = b''.join(audio_chunks)
            print(f"\\nRecorded {len(audio_chunks)} chunks ({len(audio_data)} bytes)")
            
            # Check audio levels to see if speech was detected
            audio_array = np.frombuffer(audio_data, dtype=np.int16)
            rms = np.sqrt(np.mean(audio_array.astype(np.float64) ** 2))
            max_level = np.max(np.abs(audio_array))
            print(f"Audio levels - RMS: {rms:.0f}, Max: {max_level}")
            
            if rms < 500:  # Raised threshold for noisy environment
                print("WARNING: Low audio levels - try speaking louder")
            elif rms > 5000:
                print("Good audio levels detected")
            
            return audio_data
        
        print("No audio recorded")
        return None
    
    def _process_command(self, audio_data: bytes) -> Optional[str]:
        """Convert audio to text using enhanced STT"""
        try:
            # Convert bytes to numpy array for STT engine
            audio_array = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
            
            print("Processing with STT...")
            result = self.stt_engine.transcribe_audio(audio_array, "voice_command")
            
            # Debug: Show what we got from STT
            print(f"STT result keys: {list(result.keys())}")
            if "transcription" in result:
                print(f"Raw transcription: '{result['transcription']}'")
            
            if result["success"]:
                transcription = result["transcription"].strip()
                # Handle different confidence field names
                confidence = 0.0
                if "quality_metrics" in result:
                    metrics = result["quality_metrics"]
                    if "avg_confidence" in metrics:
                        confidence = metrics["avg_confidence"]
                    elif "confidence" in metrics:
                        confidence = metrics["confidence"]
                
                print(f"\\n*** COMMAND RECOGNIZED: '{transcription}' ***")
                print(f"Confidence: {confidence:.2f}")
                return transcription if transcription else None
            else:
                print(f"STT failed: {result.get('error', 'Unknown error')}")
                return None
                
        except Exception as e:
            print(f"Command processing error: {e}")
            return None
    
    def _generate_tts_response(self, command_text: str):
        """Generate TTS response based on command"""
        try:
            # Direct transcription response - no "I heard you say"
            response_text = command_text.strip()
            print(f"\\n*** GENERATING TTS: '{response_text}' ***")
            print(f"*** DEBUG: Direct transcription TTS ***")
            
            # synthesize_speech returns audio bytes, not a dictionary
            audio_bytes = self.tts_engine.synthesize_speech(response_text)
            
            if audio_bytes:
                print(f"TTS generation successful - {len(audio_bytes)} bytes of audio")
                print("Playing TTS audio...")
                
                # Play the audio using sounddevice
                try:
                    # Pause audio input during TTS to prevent echo
                    print("Pausing microphone for TTS playback...")
                    was_running = self.running
                    self.running = False  # Temporarily stop audio processing
                    
                    # Clear any queued audio to prevent old audio from bleeding through
                    while not self.audio_queue.empty():
                        try:
                            self.audio_queue.get_nowait()
                        except:
                            break
                    
                    # Convert bytes to audio array for playback
                    audio_io = io.BytesIO(audio_bytes)
                    with wave.open(audio_io, 'rb') as wav_file:
                        audio_data = wav_file.readframes(wav_file.getnframes())
                        audio_array = np.frombuffer(audio_data, dtype=np.int16)
                        
                        # Play audio
                        sd.play(audio_array, samplerate=wav_file.getframerate())
                        sd.wait()  # Wait for playback to complete
                        print("TTS playback complete")
                    
                    # Add extra delay to ensure audio finishes and prevent echo
                    time.sleep(1.0)  # Longer delay to prevent audio bleeding
                    
                    # Clear any residual audio that might contain TTS echo
                    while not self.audio_queue.empty():
                        try:
                            self.audio_queue.get_nowait()
                        except:
                            break
                    
                    # Reset wake word recognizer to clear any TTS audio from buffer
                    self.wake_word_recognizer = KaldiRecognizer(self.wake_word_model, 16000)
                    if self.live_stt_recognizer:
                        self.live_stt_recognizer = KaldiRecognizer(self.wake_word_model, 16000)
                    
                    # Resume audio processing
                    self.running = was_running
                    self.last_tts_end = time.time()  # Mark TTS completion time
                    print("Microphone resumed, recognizers reset")
                        
                except Exception as play_error:
                    print(f"Audio playback error: {play_error}")
                    print(f"[TTS FALLBACK] {response_text}")
            else:
                print("TTS failed - no audio generated")
                # Fallback to text
                print(f"[TTS FALLBACK] {response_text}")
                
        except Exception as e:
            print(f"TTS error: {e}")
            print(f"[TTS FALLBACK] I heard you say: {command_text}")
    
    def _process_audio_loop(self):
        """Main audio processing loop"""
        print("Audio processing started")
        
        while self.running:
            try:
                if self.state == "LISTENING":
                    # Wake word detection mode
                    try:
                        audio_data = self.audio_queue.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    
                    wake_word_detected = False
                    
                    if self.wake_word_recognizer.AcceptWaveform(audio_data):
                        result = json.loads(self.wake_word_recognizer.Result())
                        text = result.get('text', '').strip()
                        
                        if text and self._check_wake_word(text):
                            wake_word_detected = True
                    else:
                        # Check partials for faster wake word detection
                        partial = json.loads(self.wake_word_recognizer.PartialResult())
                        partial_text = partial.get('partial', '').strip()
                        if partial_text:
                            for wake_word in self.wake_words:
                                if wake_word in partial_text.lower():
                                    print(f"Wake word partial detected: '{partial_text}'")
                                    if self._check_wake_word(partial_text):
                                        wake_word_detected = True
                                        break
                    
                    # Process wake word detection
                    if wake_word_detected:
                        self.state = "RECORDING"
                        self._play_notification()
                        
                        # Record command with live transcription
                        command_audio = self._record_command_with_live_transcription()
                        if command_audio:
                            self.state = "PROCESSING"
                            command_text = self._process_command(command_audio)
                            
                            if command_text:
                                # Generate TTS response
                                self._generate_tts_response(command_text)
                            else:
                                print("Failed to understand command")
                                self._generate_tts_response("Sorry, I didn't understand that")
                        else:
                            print("No audio recorded")
                            self._generate_tts_response("I didn't hear anything")
                        
                        # Add delay before returning to listening to prevent immediate re-trigger
                        time.sleep(0.5)
                        
                        # Clear audio queue again to ensure no TTS residue
                        while not self.audio_queue.empty():
                            try:
                                self.audio_queue.get_nowait()
                            except:
                                break
                        
                        # Return to listening
                        self.state = "LISTENING"
                        print("\\n" + "="*50)
                        print("READY FOR NEXT WAKE WORD - Waiting for clean audio")
                        print("="*50 + "\\n")
                            
                elif self.state in ["RECORDING", "PROCESSING"]:
                    # Clear queue during recording/processing
                    try:
                        self.audio_queue.get_nowait()
                    except queue.Empty:
                        time.sleep(0.1)
                        
            except Exception as e:
                print(f"Audio processing error: {e}")
                self.state = "LISTENING"
    
    def start(self):
        """Start the simplified voice system"""
        if self.running:
            return
            
        print("\\n" + "="*50)
        print("SIMPLIFIED OCTAVIA VOICE SYSTEM")
        print("="*50)
        print(f"Wake words: {self.wake_words}")
        print("Say wake word, wait for beep, then give command")
        print("="*50)
        
        try:
            # Start audio stream
            self.stream = sd.RawInputStream(
                samplerate=16000,
                blocksize=4000,  # Smaller blocks for faster detection (250ms)
                device=self.kinect_device,
                dtype='int16',
                channels=1,
                callback=self._audio_callback
            )
            
            self.stream.start()
            self.running = True
            
            # Start processing thread
            self.processing_thread = threading.Thread(target=self._process_audio_loop, daemon=True)
            self.processing_thread.start()
            
            print("Voice system ready. Say 'octavia' to begin.")
            
        except Exception as e:
            print(f"Failed to start voice system: {e}")
            self.stop()
    
    def stop(self):
        """Stop the voice system"""
        self.running = False
        if hasattr(self, 'stream'):
            self.stream.stop()
            self.stream.close()
        print("Voice system stopped")

if __name__ == "__main__":
    try:
        # Import soundfile for WAV playback
        try:
            import soundfile as sf
        except ImportError:
            print("Warning: soundfile not available, using fallback beep")
            sf = None
        
        voice_system = SimpleVoiceSystem(
            wake_words=["octavia", "computer"]
        )
        
        voice_system.start()
        
        # Keep running
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\\nStopping...")
            
    except Exception as e:
        print(f"Error: {e}")
    finally:
        if 'voice_system' in locals():
            voice_system.stop()