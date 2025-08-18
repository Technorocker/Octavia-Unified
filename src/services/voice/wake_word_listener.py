"""
OCTAVIA Wake Word Listener Service
Based on proven standalone wake word detection system
Enhanced for integration with unified audio infrastructure
"""

import os
import queue
import threading
import logging
import json
import time
from typing import Callable, Optional, List
from vosk import Model, KaldiRecognizer
from enum import Enum
from dataclasses import dataclass
import sounddevice as sd


class WakeWordState(Enum):
    """Wake word detection states"""

    STOPPED = "stopped"
    LISTENING = "listening"
    WAKE_WORD_DETECTED = "wake_word_detected"
    WAITING_FOR_COMMAND = "waiting_for_command"
    PAUSED_FOR_STT = "paused_for_stt"
    ERROR = "error"


@dataclass
class WakeWordDetection:
    """Wake word detection result"""

    word: str
    confidence: float
    timestamp: float
    is_partial: bool = False


class SimpleWakeWordListener:
    """
    Fast, reliable wake word detection for triggering STT server
    Enhanced version of proven standalone implementation
    """

    def __init__(
        self,
        wake_words: List[str],
        on_wake_word: Callable[[str], None],
        on_command_ready: Callable[[], None],
        on_timeout: Callable[[], None],
        on_transcription: Callable[[str, str], None] = None,
        interrupt_words: Optional[List[str]] = None,
        timeout_seconds: float = 5.0,
        confidence_threshold: float = 0.8,
    ):
        """
        Initialize wake word listener with enhanced integration capabilities

        Args:
            wake_words: List of wake words to detect (e.g., ["octavia", "computer"])
            on_wake_word: Called when wake word detected
            on_command_ready: Called when ready for actual STT command
            on_timeout: Called when no command follows wake word
            on_transcription: Called with (text, type) for live transcriptions
            interrupt_words: Words that cancel listening
            timeout_seconds: How long to wait for command after wake word
            confidence_threshold: Minimum confidence for wake word detection
        """
        self.logger = logging.getLogger(__name__)

        # Configuration
        self.wake_words = [word.lower().strip() for word in wake_words]
        self.on_wake_word = on_wake_word
        self.on_command_ready = on_command_ready
        self.on_timeout = on_timeout
        self.on_transcription = on_transcription
        self.interrupt_words = set((interrupt_words or ["stop", "cancel", "nevermind"]))
        self.timeout_seconds = timeout_seconds
        self.confidence_threshold = confidence_threshold

        # State management
        self.state = WakeWordState.STOPPED
        self.running = False
        self.listening_for_command = False
        self.paused_for_stt = False

        # Audio processing (for audio infrastructure integration)
        self.audio_callback_id = None
        self.process_queue = queue.Queue(maxsize=100)
        self.processing_thread = None
        self.timeout_timer = None

        # Statistics
        self.stats = {
            "detections": 0,
            "false_positives": 0,
            "timeouts": 0,
            "start_time": 0,
        }
        
        # Deduplication tracking
        self.last_detection_text = ""
        self.last_detection_time = 0
        self.detection_cooldown = 2.0  # Seconds between same detections

        # Load VOSK model
        self._load_vosk_model()

        self.logger.info(f"Wake word listener initialized for unified system")
        self.logger.info(f"Wake words: {self.wake_words}")
        self.logger.info(f"Interrupt words: {self.interrupt_words}")
        self.logger.info(f"Confidence threshold: {self.confidence_threshold}")
        self.logger.info(f"Active wake word detection logic: adaptive thresholds with exact word matching")

    def _load_vosk_model(self):
        """Load the VOSK model with fallback paths"""
        possible_paths = [
            "models/vosk/vosk-model-en-us-0.22",
            "models/vosk/vosk-model-en-us-0.22-lgraph",
            "models/vosk/vosk-model-small-en-us-0.15",
            # Add fallback paths for different installations
            "O:/VoiceSystem/WakeWord/models/vosk-model-en-us-0.22-lgraph",
        ]

        model_path = None
        for path in possible_paths:
            if os.path.exists(path):
                model_path = path
                break

        if not model_path:
            error_msg = f"""
            VOSK model not found! Tried paths:
            {chr(10).join(f'  - {p}' for p in possible_paths)}
            
            Download the fast model:
            wget https://alphacephei.com/vosk/models/vosk-model-en-us-0.22-lgraph.zip
            unzip to models/vosk/vosk-model-en-us-0.22-lgraph/
            """
            raise FileNotFoundError(error_msg)

        try:
            self.logger.info(f"Loading VOSK model from: {model_path}")
            self.model = Model(model_path)
            self.recognizer = KaldiRecognizer(self.model, 16000)
            self.recognizer.SetWords(True)
            self.logger.info(f"VOSK model loaded successfully")
        except Exception as e:
            raise Exception(f"Failed to load VOSK model: {e}")

    def register_with_audio_infrastructure(self, audio_infra) -> str:
        """Register with unified audio infrastructure for audio callbacks"""
        if self.audio_callback_id:
            self.logger.warning("Already registered with audio infrastructure")
            return self.audio_callback_id

        # Register for raw audio chunks
        self.audio_callback_id = audio_infra.register_audio_callback(
            self._audio_chunk_callback, f"wake_word_listener_{id(self)}"
        )

        self.logger.info(
            f"Registered with audio infrastructure: {self.audio_callback_id}"
        )
        return self.audio_callback_id

    def unregister_from_audio_infrastructure(self, audio_infra) -> bool:
        """Unregister from audio infrastructure"""
        if not self.audio_callback_id:
            return True

        success = audio_infra.unregister_callback(self.audio_callback_id)
        if success:
            self.audio_callback_id = None
            self.logger.info("Unregistered from audio infrastructure")

        return success

    def _audio_chunk_callback(self, audio_data: bytes):
        """Callback for audio chunks from unified infrastructure"""
        # DEBUG: Log every 50th callback to verify receipt
        if hasattr(self, '_debug_callback_count'):
            self._debug_callback_count += 1
        else:
            self._debug_callback_count = 1
            
        if self._debug_callback_count % 50 == 0:
            self.logger.info(f"DEBUG: Wake word callback received audio chunk #{self._debug_callback_count}, size: {len(audio_data)} bytes")
        
        if not self.running or self.paused_for_stt:
            if self._debug_callback_count % 50 == 0:
                self.logger.info(f"DEBUG: Wake word callback skipping - running: {self.running}, paused: {self.paused_for_stt}")
            return

        try:
            # Add to processing queue (non-blocking)
            if not self.process_queue.full():
                self.process_queue.put_nowait(audio_data)
            else:
                # Drop oldest if queue full
                try:
                    self.process_queue.get_nowait()
                    self.process_queue.put_nowait(audio_data)
                except queue.Empty:
                    pass
        except Exception as e:
            self.logger.warning(f"Audio callback error: {e}")

    def pause_for_stt(self):
        """Pause wake word detection while STT is active"""
        self.paused_for_stt = True
        self.listening_for_command = False
        self._cancel_timeout()
        self._set_state(WakeWordState.PAUSED_FOR_STT)
        self.logger.info("Wake word detection paused for STT processing")

        if self.on_transcription:
            self.on_transcription("Wake word detection paused for STT", "system")

    def resume_after_stt(self):
        """Resume wake word detection after STT completes"""
        self.paused_for_stt = False
        self.listening_for_command = False
        self._reset_recognizer()
        self._set_state(WakeWordState.LISTENING)
        self.logger.info("Wake word detection resumed after STT")

        if self.on_transcription:
            self.on_transcription(
                "Wake word detection resumed - listening for wake words", "system"
            )

    def _reset_recognizer(self):
        """Reset recognizer state"""
        try:
            self.recognizer.Reset()
        except Exception as e:
            self.logger.warning(f"Error resetting recognizer: {e}")

    def _send_transcription(self, text: str, transcription_type: str):
        """Send transcription via callback"""
        if self.on_transcription:
            try:
                self.on_transcription(text, transcription_type)
            except Exception as e:
                self.logger.error(f"Transcription callback error: {e}")

    def start(self) -> bool:
        """Start the wake word detection"""
        if self.running:
            self.logger.warning("Wake word listener already running")
            return True

        try:
            self.running = True
            self.paused_for_stt = False
            self._reset_state()
            self._set_state(WakeWordState.LISTENING)

            # No need to start audio stream - using audio infrastructure

            # Start processing thread
            self.processing_thread = threading.Thread(
                target=self._processing_loop, daemon=True, name="wake_word_processor"
            )
            self.processing_thread.start()

            # Initialize stats
            self.stats["start_time"] = time.time()

            self.logger.info("Wake word detection started")
            return True

        except Exception as e:
            self.logger.error(f"Failed to start wake word listener: {e}")
            self.running = False
            self._set_state(WakeWordState.ERROR)
            return False

    def stop(self):
        """Stop the wake word detection"""
        if not self.running:
            return

        self.logger.info("Stopping wake word detection...")
        self.running = False
        self._set_state(WakeWordState.STOPPED)

        # No audio stream to stop - handled by audio infrastructure

        # Cancel timeout timer
        self._cancel_timeout()

        # Wait for processing thread
        if self.processing_thread and self.processing_thread.is_alive():
            self.processing_thread.join(timeout=2.0)

        self.logger.info("Wake word detection stopped")

    def _cancel_timeout(self):
        """Cancel timeout timer"""
        if self.timeout_timer:
            self.timeout_timer.cancel()
            self.timeout_timer = None

    def _reset_state(self):
        """Reset to initial state"""
        self.listening_for_command = False
        self.paused_for_stt = False
        self._cancel_timeout()

        # Clear processing queue
        while not self.process_queue.empty():
            try:
                self.process_queue.get_nowait()
            except queue.Empty:
                break

        # Reset recognizer
        self._reset_recognizer()

    def _set_state(self, new_state: WakeWordState):
        """Set wake word state"""
        if self.state != new_state:
            old_state = self.state
            self.state = new_state
            self.logger.debug(f"Wake word state: {old_state.value} → {new_state.value}")

    def _processing_loop(self):
        """
        Main processing loop - enhanced version of original listen loop
        Processes audio chunks from unified infrastructure
        """
        self.logger.info("Wake word processing loop started")
        audio_chunks_processed = 0

        while self.running:
            try:
                # Skip processing if paused for STT
                if self.paused_for_stt:
                    time.sleep(0.1)
                    continue

                # Get audio data with timeout
                try:
                    data = self.process_queue.get(timeout=0.5)
                    audio_chunks_processed += 1
                    
                    # DEBUG: Log every 10th chunk processed
                    if audio_chunks_processed % 10 == 0:
                        self.logger.info(f"DEBUG: Processing loop processed {audio_chunks_processed} chunks")

                    # Simple noise gate - check if audio has enough energy
                    import numpy as np

                    audio_array = np.frombuffer(data, dtype=np.int16)

                    # Calculate RMS (Root Mean Square) for audio level
                    rms = np.sqrt(np.mean(audio_array.astype(np.float64) ** 2))

                    # DEBUG: Log audio levels every 50 chunks to monitor input
                    if audio_chunks_processed % 50 == 0:
                        self.logger.info(f"DEBUG: Audio RMS level: {rms:.0f} (processing all audio)")
                    
                    # Skip only if audio is completely silent (NaN check for safety)
                    if np.isnan(rms):
                        continue

                    # Log every 100 chunks (about every 3 seconds) to verify audio is flowing
                    if audio_chunks_processed % 100 == 1:
                        self.logger.info(
                            f"Wake word listener: processed {audio_chunks_processed} audio chunks, level: {rms:.0f}"
                        )

                except queue.Empty:
                    continue

                # Process with VOSK
                if self.recognizer.AcceptWaveform(data):
                    # Complete result
                    result = json.loads(self.recognizer.Result())
                    text = result.get("text", "").strip().lower()
                    confidence = result.get("confidence", 0.0)

                    # LOG EVERY FINAL RESULT FOR DEBUGGING
                    self.logger.info(f"VOSK Final result: '{text}' (confidence: {confidence:.2f})")
                    
                    if text:
                        self._send_transcription(
                            f"Final: '{text}' (conf: {confidence:.2f})", "final_result"
                        )
                        # Check for wake words in final results
                        if any(wake_word in text.lower() for wake_word in self.wake_words):
                            self.logger.info(f"WAKE WORD CANDIDATE in final: '{text}' (conf: {confidence:.2f})")
                        self._process_text(text, confidence)
                    else:
                        self.logger.info("VOSK Final result was empty text")

                else:
                    # Check partial for immediate wake word detection
                    partial_result = json.loads(self.recognizer.PartialResult())
                    partial = partial_result.get("partial", "").strip().lower()

                    if partial:
                        # Only log meaningful partials (not repetitive noise)
                        if len(partial.split()) >= 1 and partial != "the":
                            self.logger.info(f"VOSK Partial: '{partial}'")

                        # Send partials to frontend (filtered)
                        if len(partial.split()) >= 2:
                            self._send_transcription(
                                f"Partial: '{partial}'", "partial_result"
                            )

                        # Check partials for wake word detection
                        if len(partial.split()) >= 1:
                            # Check for wake words in partials
                            partial_lower = partial.lower()
                            for wake_word in self.wake_words:
                                if wake_word in partial_lower:
                                    self.logger.info(f"WAKE WORD CANDIDATE in partial: '{partial}' (found: {wake_word})")
                            self._check_for_wake_words(partial_lower, confidence=0.0, is_partial=True)

            except Exception as e:
                self.logger.error(f"Processing loop error: {e}")
                self._send_transcription(f"Error: {e}", "error")
                if not self.running:
                    break
                time.sleep(0.1)

        self.logger.info("Wake word processing loop stopped")

    def _process_text(self, text: str, confidence: float = 0.8):
        """Process recognized text"""
        try:
            # Skip processing if paused for STT
            if self.paused_for_stt:
                return

            self._send_transcription(f"Processing: '{text}'", "processing")
            # Debug: Log all VOSK transcriptions
            self.logger.info(f"VOSK recognized: '{text}' (confidence: {confidence:.2f})")

            # Normalize text to lowercase for matching
            text_lower = text.lower()

            # Check for interrupt first
            if any(word in text_lower for word in self.interrupt_words):
                self.logger.info(f"Interrupt: '{text}'")
                self._send_transcription(f"Interrupt: '{text}'", "interrupt")
                self._handle_interrupt()
                return

            # If we're waiting for a command after wake word
            if self.listening_for_command:
                self.logger.info(f"Command received: '{text}'")
                self._send_transcription(f"Command: '{text}'", "command")
                self._handle_command_received()
                return

            # Check for wake words - use normalized lowercase text
            self._check_for_wake_words(text_lower, confidence, is_partial=False)

        except Exception as e:
            self.logger.error(f"Error processing text: {e}")
            self._send_transcription(f"Error: {e}", "error")

    def _check_for_wake_words(
        self, text: str, confidence: float = 0.8, is_partial: bool = False
    ):
        """Check text for wake words with confidence filtering"""
        if self.paused_for_stt:
            return False

        # Debug: Log wake word checking
        self.logger.info(f"Checking text '{text}' for wake words: {self.wake_words}")

        for wake_word in self.wake_words:
            if wake_word in text:
                # Special handling for exact wake word matches
                words_in_text = text.split()
                exact_match = wake_word in words_in_text
                
                # Adaptive confidence threshold based on result type and match quality
                if is_partial:
                    # For partials, use lower threshold since VOSK confidence is unreliable
                    min_confidence = 0.0 if exact_match else max(0.3, self.confidence_threshold - 0.4)
                else:
                    # For final results, be more lenient with exact matches
                    min_confidence = 0.0 if exact_match else max(0.2, self.confidence_threshold - 0.5)
                
                # Special case: if VOSK gives 0.00 confidence but we have an exact word match, trust it
                if confidence == 0.0 and exact_match:
                    confidence = 0.5  # Assign reasonable confidence for exact matches
                
                if confidence >= min_confidence:
                    self.logger.info(
                        f"WAKE WORD DETECTED: '{wake_word}' in '{text}' "
                        f"({'partial' if is_partial else 'final'}, conf: {confidence:.2f}, exact: {exact_match}, threshold: {min_confidence:.2f})"
                    )

                    self._send_transcription(
                        f"WAKE WORD: '{wake_word}' in '{text}' "
                        f"({'partial' if is_partial else 'final'}, conf: {confidence:.2f})",
                        "wake_word",
                    )

                    detection = WakeWordDetection(
                        word=wake_word,
                        confidence=confidence,
                        timestamp=time.time(),
                        is_partial=is_partial,
                    )

                    # Check for duplicate detection
                    current_time = time.time()
                    if (text == self.last_detection_text and 
                        current_time - self.last_detection_time < self.detection_cooldown):
                        self.logger.debug(f"Ignoring duplicate detection of '{text}' (within {self.detection_cooldown}s)")
                        return True
                    
                    # Record this detection
                    self.last_detection_text = text
                    self.last_detection_time = current_time
                    
                    self._handle_wake_word_detected(detection)
                    return True
                else:
                    self.logger.debug(
                        f"Wake word '{wake_word}' below threshold: {confidence:.2f} < {min_confidence:.2f}, exact: {exact_match}"
                    )
                    self.stats["false_positives"] += 1
        return False

    def _handle_wake_word_detected(self, detection: WakeWordDetection):
        """Handle wake word detection"""
        try:
            # Update stats
            self.stats["detections"] += 1

            # Enter listening mode
            self.listening_for_command = True
            self._set_state(WakeWordState.WAKE_WORD_DETECTED)

            # Start timeout timer
            self._start_timeout()

            # Reset recognizer for clean command detection
            self._reset_recognizer()

            # Notify that wake word was detected
            self.logger.info(
                f"Wake word '{detection.word}' detected - ready for command"
            )
            self.on_wake_word(detection.word)

            # Transition to waiting state
            self._set_state(WakeWordState.WAITING_FOR_COMMAND)

        except Exception as e:
            self.logger.error(f"Error handling wake word: {e}")

    def _handle_command_received(self):
        """Handle when a command is received after wake word"""
        try:
            self._cancel_timeout()
            self.listening_for_command = False

            self.logger.info("Command received - activating STT server")
            self.on_command_ready()

        except Exception as e:
            self.logger.error(f"Error handling command: {e}")

    def _handle_interrupt(self):
        """Handle interrupt command"""
        try:
            self._cancel_timeout()
            self.listening_for_command = False
            self._set_state(WakeWordState.LISTENING)
            self.logger.info("Wake word detection interrupted")

        except Exception as e:
            self.logger.error(f"Error handling interrupt: {e}")

    def _start_timeout(self):
        """Start timeout timer"""
        self._cancel_timeout()
        self.timeout_timer = threading.Timer(self.timeout_seconds, self._handle_timeout)
        self.timeout_timer.start()
        self.logger.debug(f"Started {self.timeout_seconds}s timeout timer")

    def _handle_timeout(self):
        """Handle timeout - no command received"""
        self.logger.warning("Timeout - no command received after wake word")
        self.stats["timeouts"] += 1
        self.listening_for_command = False
        self._set_state(WakeWordState.LISTENING)
        self.on_timeout()

    # Public API methods
    def is_listening_for_command(self) -> bool:
        """Check if waiting for command after wake word"""
        return self.listening_for_command

    def is_paused_for_stt(self) -> bool:
        """Check if paused for STT processing"""
        return self.paused_for_stt

    def get_state(self) -> WakeWordState:
        """Get current wake word state"""
        return self.state

    def get_wake_words(self) -> List[str]:
        """Get current wake words"""
        return self.wake_words.copy()

    def add_wake_word(self, word: str):
        """Add a wake word"""
        word = word.lower().strip()
        if word not in self.wake_words:
            self.wake_words.append(word)
            self.logger.info(f"Added wake word: '{word}'")

    def remove_wake_word(self, word: str):
        """Remove a wake word"""
        word = word.lower().strip()
        if word in self.wake_words:
            self.wake_words.remove(word)
            self.logger.info(f"Removed wake word: '{word}'")

    def get_statistics(self) -> dict:
        """Get wake word detection statistics"""
        uptime = (
            time.time() - self.stats["start_time"] if self.stats["start_time"] else 0
        )

        return {
            "state": self.state.value,
            "uptime_seconds": uptime,
            "detections": self.stats["detections"],
            "false_positives": self.stats["false_positives"],
            "timeouts": self.stats["timeouts"],
            "success_rate": (
                self.stats["detections"]
                / max(self.stats["detections"] + self.stats["false_positives"], 1)
            ),
            "configuration": {
                "wake_words": self.wake_words,
                "confidence_threshold": self.confidence_threshold,
                "timeout_seconds": self.timeout_seconds,
                "is_paused": self.paused_for_stt,
                "listening_for_command": self.listening_for_command,
            },
        }


class WakeWordIntegration:
    """
    Integration class for AI voice system with proper STT workflow
    Enhanced version of proven standalone implementation
    """

    def __init__(
        self,
        on_stt_activate: Callable[[], None],
        on_wake_word_acknowledged: Callable[[str], None] = None,
        tts_callback: Callable[[str], None] = None,
        audio_infrastructure=None,
    ):
        """
        Initialize wake word integration for AI voice system

        Args:
            on_stt_activate: Called when STT should be activated
            on_wake_word_acknowledged: Called to play "Yes?" or acknowledgment
            tts_callback: Optional TTS callback for system messages
            audio_infrastructure: UnifiedAudioInfrastructure instance
        """
        self.logger = logging.getLogger(__name__)
        self.on_stt_activate = on_stt_activate
        self.on_wake_word_acknowledged = on_wake_word_acknowledged
        self.tts_callback = tts_callback
        self.audio_infrastructure = audio_infrastructure
        self.listener = None

        self.logger.info("Wake Word Integration initialized for unified system")

    def setup_listener(
        self,
        wake_words: List[str],
        confidence_threshold: float = 0.75,
        timeout_seconds: float = 5.0,
    ) -> SimpleWakeWordListener:
        """Setup the wake word listener with AI integration callbacks"""

        def on_wake_word(word: str):
            """Called when wake word detected - play acknowledgment"""
            self.logger.info(f"Wake word '{word}' - sending acknowledgment")

            if self.on_wake_word_acknowledged:
                self.on_wake_word_acknowledged(word)
            elif self.tts_callback:
                self.tts_callback("Yes?")

        def on_command_ready():
            """Called when ready for STT command - activate STT and pause wake word"""
            self.logger.info(
                "Ready for STT command - activating STT and pausing wake word"
            )

            # Pause wake word detection
            if self.listener:
                self.listener.pause_for_stt()

            # Activate STT
            self.on_stt_activate()

        def on_timeout():
            """Called when timeout occurs"""
            self.logger.warning("No command received - staying in wake word mode")
            if self.tts_callback:
                self.tts_callback("I didn't hear anything. Still listening.")

        def on_transcription(text: str, transcription_type: str):
            """Handle transcription for debugging/logging"""
            # Can be extended for frontend integration
            self.logger.debug(f"Transcription ({transcription_type}): {text}")

        self.listener = SimpleWakeWordListener(
            wake_words=wake_words,
            on_wake_word=on_wake_word,
            on_command_ready=on_command_ready,
            on_timeout=on_timeout,
            on_transcription=on_transcription,
            timeout_seconds=timeout_seconds,
            confidence_threshold=confidence_threshold,
        )

        # Register with audio infrastructure if available
        if self.audio_infrastructure:
            self.listener.register_with_audio_infrastructure(self.audio_infrastructure)
            self.logger.info("Wake word listener registered with audio infrastructure")

        return self.listener

    def start(self) -> bool:
        """Start wake word detection"""
        if self.listener:
            success = self.listener.start()
            if success:
                self.logger.info("Wake word detection started for unified system")
            return success
        return False

    def stop(self):
        """Stop wake word detection"""
        if self.listener:
            # Unregister from audio infrastructure
            if self.audio_infrastructure:
                self.listener.unregister_from_audio_infrastructure(
                    self.audio_infrastructure
                )

            self.listener.stop()
            self.logger.info("Wake word detection stopped")

    def resume_wake_word_after_stt(self):
        """Resume wake word detection after STT processing completes"""
        if self.listener:
            self.listener.resume_after_stt()
            self.logger.info("Wake word detection resumed after STT completion")

    def pause_wake_word_for_stt(self):
        """Manually pause wake word detection for STT"""
        if self.listener:
            self.listener.pause_for_stt()
            self.logger.info("Wake word detection manually paused for STT")

    def get_status(self) -> dict:
        """Get current status of the wake word system"""
        if not self.listener:
            return {"status": "not_configured"}

        stats = self.listener.get_statistics()
        return {
            "status": "running" if self.listener.running else "stopped",
            "state": self.listener.get_state().value,
            "listening_for_command": self.listener.is_listening_for_command(),
            "paused_for_stt": self.listener.is_paused_for_stt(),
            "wake_words": self.listener.get_wake_words(),
            "statistics": stats,
        }


# Example usage and testing
if __name__ == "__main__":

    def activate_stt_server():
        """Example STT activation function"""
        print("  Activating STT server for full command recognition!")

        # Simulate STT processing
        import time

        time.sleep(3)

        # After STT completes, resume wake word detection
        print("  STT processing complete - resuming wake word detection")
        integration.resume_wake_word_after_stt()

    def handle_wake_word_acknowledgment(word):
        """Example TTS acknowledgment function"""
        print(f"🔔 Playing acknowledgment for wake word: {word}")

    def tts_speak(text):
        """Example TTS function"""
        print(f"🗣️ TTS: {text}")

    # Test with audio infrastructure integration
    try:
        from .audio_infrastructure import get_kinect_audio_infrastructure

        # Create audio infrastructure
        print("Creating audio infrastructure...")
        audio_infra = get_kinect_audio_infrastructure()

        # Create integration for unified system
        integration = WakeWordIntegration(
            on_stt_activate=activate_stt_server,
            on_wake_word_acknowledged=handle_wake_word_acknowledgment,
            tts_callback=tts_speak,
            audio_infrastructure=audio_infra,
        )

        # Setup listener
        listener = integration.setup_listener(
            wake_words=["octavia", "computer", "assistant"], confidence_threshold=0.75
        )

        # Start audio capture
        if audio_infra.start_capture():
            print("Audio infrastructure started")

            # Start wake word detection
            if integration.start():
                print("Wake word detection started with audio infrastructure")
                print("Say 'octavia' then speak a command...")

                while True:
                    status = integration.get_status()
                    print(f"Status: {status['status']} | State: {status['state']}")
                    time.sleep(5)

    except KeyboardInterrupt:
        print("\n Stopping...")
    except Exception as e:
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()
    finally:
        if "integration" in locals():
            integration.stop()
        if "audio_infra" in locals():
            audio_infra.shutdown()
        print("Done.")
