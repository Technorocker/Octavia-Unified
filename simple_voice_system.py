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
from vosk import KaldiRecognizer
import threading
import time
import os
import sys
import wave
import numpy as np
import io
from typing import Optional

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.services.voice.stt_integration import SimpleSTTIntegration
from src.services.voice.tts_integration import SimpleStyleTTS2Integration
from src.services.voice.wakeword_integration import SimpleWakeWordIntegration
from src.core.config_utils import get_confidence_threshold


class SimpleVoiceSystem:
    """Simplified voice system focused on reliability over complexity"""

    def __init__(self, wake_words: list = None, notification_sound: str = None):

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

        # Enhanced wake word detection
        self.wake_word_engine = None
        self._init_wake_word_engine()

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
            if (
                device["max_input_channels"] > 0
                and "xbox nui sensor" in device["name"].lower()
            ):
                print(f"Found Kinect: {device['name']} (index {i})")
                return i
        print("Kinect not found, using default input")
        return None

    def _init_wake_word_engine(self):
        """Initialize enhanced wake word detection engine"""
        try:
            print("Initializing enhanced wake word engine...")

            def on_wake_word_detected(word: str):
                print(f"Enhanced wake word detected: {word}")

            self.wake_word_engine = SimpleWakeWordIntegration(
                wake_words=self.wake_words,
                confidence_threshold=get_confidence_threshold(),  # Use centralized config
                on_wake_word_detected=on_wake_word_detected,
            )

            # Don't start the wake word engine yet - we'll handle audio ourselves
            print("Enhanced wake word engine initialized")
            sys.stdout.flush()

        except Exception as e:
            print(f"Wake word engine error: {e}")
            sys.exit(1)

    def _init_stt_engine(self):
        """Initialize enhanced STT engine optimized for voice commands"""
        try:
            print("Initializing enhanced STT engine for voice commands...")

            self.stt_engine = SimpleSTTIntegration(
                model_name="large-v3-turbo",  # Fast, accurate
                cache_enabled=True,
                vad_enabled=True,
            )

            if self.stt_engine.initialize():
                print("Enhanced STT engine ready for voice commands")

                # Initialize live transcription recognizer for debugging
                # Use the wake word engine's model for consistency
                if hasattr(self.wake_word_engine.engine, "model"):
                    self.live_stt_recognizer = KaldiRecognizer(
                        self.wake_word_engine.engine.model, 16000
                    )
                    print("Live transcription enabled")
            else:
                print("STT engine failed to initialize")
                sys.exit(1)
        except Exception as e:
            print(f"STT engine error: {e}")
            sys.exit(1)

    def _init_tts_engine(self):
        """Initialize TTS engine using new modular architecture"""
        try:
            print("Initializing TTS engine...")
            speaker_file = "models/StyleTTS2/speakers/jarvis_speaker.wav"
            self.tts_engine = SimpleStyleTTS2Integration(
                styletts2_path="models/styletts2", speaker_file=speaker_file
            )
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

    def _check_wake_word(self, text: str, confidence: float = 0.0) -> bool:
        """Enhanced wake word detection using the wake word engine"""
        return self.wake_word_engine.check_for_wake_word(text, confidence)

    def _record_command_with_live_transcription(
        self, timeout: float = 6.0
    ) -> Optional[bytes]:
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
                            text = result.get("text", "").strip()
                            if text and text != last_partial:
                                print(f"LIVE: '{text}'")
                                last_partial = text
                        else:
                            partial = json.loads(
                                self.live_stt_recognizer.PartialResult()
                            )
                            partial_text = partial.get("partial", "").strip()
                            if (
                                partial_text
                                and partial_text != last_partial
                                and len(partial_text) > 3
                            ):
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
            audio_data = b"".join(audio_chunks)
            print(f"\\nRecorded {len(audio_chunks)} chunks ({len(audio_data)} bytes)")

            # Check audio levels to see if speech was detected
            audio_array = np.frombuffer(audio_data, dtype=np.int16)
            rms = np.sqrt(np.mean(audio_array.astype(np.float64) ** 2))
            max_level = np.max(np.abs(audio_array))
            print(f"Audio levels - RMS: {rms:.0f}, Max: {max_level}")

            if rms < 100:  # Much lower threshold for realistic environments
                print("WARNING: Very low audio levels - try speaking louder")
            elif rms < 300:
                print("Low audio levels - consider speaking closer to microphone")
            elif rms > 1500:
                print("Good audio levels detected")
            else:
                print(f"Audio levels adequate (RMS: {rms:.0f})")

            return audio_data

        print("No audio recorded")
        return None

    def _process_command(self, audio_data: bytes) -> Optional[str]:
        """Convert audio to text using enhanced STT"""
        try:
            # Convert bytes to numpy array for STT engine
            audio_array = (
                np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
            )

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
                    # Pause audio input and wake word detection during TTS
                    print(
                        "Pausing microphone and wake word detection for TTS playback..."
                    )
                    was_running = self.running
                    self.running = False  # Temporarily stop audio processing
                    self.wake_word_engine.pause_for_tts()  # Pause wake word detection

                    # Clear any queued audio to prevent old audio from bleeding through
                    while not self.audio_queue.empty():
                        try:
                            self.audio_queue.get_nowait()
                        except:
                            break

                    # Convert bytes to audio array for playback
                    audio_io = io.BytesIO(audio_bytes)
                    with wave.open(audio_io, "rb") as wav_file:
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

                    # Resume wake word detection after TTS
                    self.wake_word_engine.resume_after_tts()

                    # Reset live transcription recognizer if available
                    if self.live_stt_recognizer and hasattr(
                        self.wake_word_engine.engine, "model"
                    ):
                        self.live_stt_recognizer = KaldiRecognizer(
                            self.wake_word_engine.engine.model, 16000
                        )

                    # Resume audio processing
                    self.running = was_running
                    self.last_tts_end = time.time()  # Mark TTS completion time
                    print("Microphone and wake word detection resumed")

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

        try:
            while self.running:
                try:
                    if self.state == "LISTENING":
                        # Wake word detection mode
                        try:
                            audio_data = self.audio_queue.get(timeout=0.5)
                        except queue.Empty:
                            continue

                        # Process the audio with the enhanced engine's recognizer for text analysis
                        wake_word_detected = False

                        try:
                            # Get text from the enhanced engine's recognizer
                            if hasattr(self.wake_word_engine.engine, "recognizer"):
                                recognizer = self.wake_word_engine.engine.recognizer

                                if recognizer.AcceptWaveform(audio_data):
                                    result = json.loads(recognizer.Result())
                                    text = result.get("text", "").strip()
                                    confidence = result.get("confidence", 0.0)

                                    if text and self._check_wake_word(text, confidence):
                                        wake_word_detected = True
                                else:
                                    # Check partials for faster detection
                                    partial_result = json.loads(
                                        recognizer.PartialResult()
                                    )
                                    partial_text = partial_result.get(
                                        "partial", ""
                                    ).strip()

                                    if partial_text and self._check_wake_word(
                                        partial_text, 0.0
                                    ):
                                        wake_word_detected = True
                        except Exception as wake_error:
                            print(f"Wake word processing error: {wake_error}")
                            # Fall back to simple processing
                            continue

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
                                self._generate_tts_response(
                                    "Sorry, I didn't understand that"
                                )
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
                        print("\\n" + "=" * 50)
                        print("READY FOR NEXT WAKE WORD - Waiting for clean audio")
                        print("=" * 50 + "\\n")

                    elif self.state in ["RECORDING", "PROCESSING"]:
                        # Clear queue during recording/processing
                        try:
                            self.audio_queue.get_nowait()
                        except queue.Empty:
                            time.sleep(0.1)

                except Exception as e:
                    print(f"Audio processing error: {e}")
                    self.state = "LISTENING"

        except Exception as e:
            print(f"CRITICAL: Audio processing loop crashed: {e}")
            import traceback

            traceback.print_exc()
            self.running = False

    def start(self):
        """Start the simplified voice system"""
        if self.running:
            return

        print("\\n" + "=" * 50)
        print("SIMPLIFIED OCTAVIA VOICE SYSTEM")
        print("=" * 50)
        print(f"Wake words: {self.wake_words}")
        print("Say wake word, wait for beep, then give command")
        print("=" * 50)

        try:
            # Start audio stream
            self.stream = sd.RawInputStream(
                samplerate=16000,
                blocksize=4000,  # Smaller blocks for faster detection (250ms)
                device=self.kinect_device,
                dtype="int16",
                channels=1,
                callback=self._audio_callback,
            )

            self.stream.start()
            self.running = True

            # Start processing thread
            self.processing_thread = threading.Thread(
                target=self._process_audio_loop, daemon=True
            )
            self.processing_thread.start()

            print("Voice system ready. Say 'octavia' to begin.")
            print("Noise adaptation will complete after ~100 audio samples...")
            sys.stdout.flush()

            # Give the processing thread a moment to start
            time.sleep(0.1)
            if not self.processing_thread.is_alive():
                print("ERROR: Processing thread failed to start!")
                self.stop()
                return

        except Exception as e:
            print(f"Failed to start voice system: {e}")
            self.stop()

    def stop(self):
        """Stop the voice system"""
        self.running = False
        if hasattr(self, "stream"):
            self.stream.stop()
            self.stream.close()
        # Stop wake word engine
        if self.wake_word_engine:
            self.wake_word_engine.stop()

        # Stop STT engine
        if self.stt_engine:
            self.stt_engine.shutdown()

        print("Voice system stopped")

    def get_wake_word_statistics(self) -> dict:
        """Get comprehensive wake word detection statistics"""
        if self.wake_word_engine:
            return self.wake_word_engine.get_statistics()
        return {"status": "not_available"}

    def get_stt_statistics(self) -> dict:
        """Get comprehensive STT statistics"""
        if self.stt_engine:
            return self.stt_engine.get_statistics()
        return {"status": "not_available"}

    def get_comprehensive_statistics(self) -> dict:
        """Get statistics from all voice system components"""
        return {
            "wake_word": self.get_wake_word_statistics(),
            "stt": self.get_stt_statistics(),
            "system": {
                "state": self.state,
                "running": self.running,
                "last_detection": self.last_detection,
                "last_tts_end": self.last_tts_end,
            },
        }


if __name__ == "__main__":
    try:
        # Import soundfile for WAV playback
        try:
            import soundfile as sf
        except ImportError:
            print("Warning: soundfile not available, using fallback beep")
            sf = None

        voice_system = SimpleVoiceSystem(wake_words=["octavia", "computer"])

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
        if "voice_system" in locals():
            voice_system.stop()
