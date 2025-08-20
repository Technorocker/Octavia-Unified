#!/usr/bin/env python3
"""
Test CLI Interaction using SimpleWakeWordListener
Based on working wakeword server code
"""
import os
import queue
import threading
import logging
import json
import time
from typing import Callable, Optional, List
from vosk import Model, KaldiRecognizer
import sounddevice as sd

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("WakeWordTest")


class SimpleWakeWordListener:
    """Fast, reliable wake word detection for triggering STT server"""

    def __init__(
        self,
        wake_words: List[str],
        on_wake_word: Callable[[str], None],
        on_command_ready: Callable[[], None],
        on_timeout: Callable[[], None],
        on_transcription: Callable[[str, str], None] = None,
        interrupt_words: Optional[List[str]] = None,
        timeout_seconds: float = 5.0,
    ):
        self.wake_words = [word.lower().strip() for word in wake_words]
        self.on_wake_word = on_wake_word
        self.on_command_ready = on_command_ready
        self.on_timeout = on_timeout
        self.on_transcription = on_transcription
        self.interrupt_words = set((interrupt_words or ["stop", "cancel", "nevermind"]))
        self.timeout_seconds = timeout_seconds

        # State management for AI integration
        self.running = False
        self.listening_for_command = False
        self.paused_for_stt = False
        self.audio_queue = queue.Queue(maxsize=50)
        self.listen_thread = None
        self.timeout_timer = None

        # Load VOSK model
        self._load_vosk_model()

        logger.info(f"Wake word listener initialized")
        logger.info(f"Wake words: {self.wake_words}")
        logger.info(f"Interrupt words: {self.interrupt_words}")

    def _load_vosk_model(self):
        """Load the VOSK model"""
        possible_paths = [
            "models/vosk/vosk-model-en-us-0.22",
            "models/vosk/vosk-model-en-us-0.22-lgraph",
            "models/vosk/vosk-model-small-en-us-0.15",
        ]

        model_path = None
        for path in possible_paths:
            if os.path.exists(path):
                model_path = path
                break

        if not model_path:
            raise FileNotFoundError("No VOSK model found")

        try:
            logger.info(f"Loading VOSK model from: {model_path}")
            self.model = Model(model_path)
            self.recognizer = KaldiRecognizer(self.model, 16000)
            logger.info(f"VOSK model loaded successfully")
        except Exception as e:
            raise Exception(f"Failed to load VOSK model: {e}")

    def pause_for_stt(self):
        """Pause wake word detection while STT is active"""
        self.paused_for_stt = True
        self.listening_for_command = False
        self._cancel_timeout()
        logger.info("Wake word detection paused for STT processing")

    def resume_after_stt(self):
        """Resume wake word detection after STT completes"""
        self.paused_for_stt = False
        self.listening_for_command = False
        self._reset_recognizer()
        logger.info("Wake word detection resumed after STT")

    def _reset_recognizer(self):
        """Reset recognizer state"""
        try:
            self.recognizer.Reset()
        except Exception as e:
            logger.warning(f"Error resetting recognizer: {e}")

    def start(self) -> bool:
        """Start the wake word detection"""
        if self.running:
            logger.warning("Wake word listener already running")
            return True

        try:
            self.running = True
            self.paused_for_stt = False
            self._reset_state()

            # Start audio stream using sounddevice
            self.stream = sd.RawInputStream(
                samplerate=16000,
                blocksize=2048,
                dtype="int16",
                channels=1,
                callback=self._audio_callback,
                device=None,
            )
            self.stream.start()
            logger.info("Audio stream started")

            # Start listen thread
            self.listen_thread = threading.Thread(target=self._listen_loop, daemon=True)
            self.listen_thread.start()
            logger.info("Wake word detection active")

            return True

        except Exception as e:
            logger.error(f"Failed to start wake word listener: {e}")
            self.running = False
            return False

    def stop(self):
        """Stop the wake word detection"""
        if not self.running:
            return

        logger.info("Stopping wake word detection...")
        self.running = False

        # Stop audio stream
        if hasattr(self, "stream") and self.stream:
            try:
                self.stream.stop()
                self.stream.close()
                logger.info("Audio stream stopped")
            except Exception as e:
                logger.error(f"Error stopping stream: {e}")

        # Cancel timeout timer
        self._cancel_timeout()

        # Wait for thread
        if self.listen_thread and self.listen_thread.is_alive():
            self.listen_thread.join(timeout=2.0)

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

        # Clear audio queue
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break

        # Reset recognizer
        self._reset_recognizer()

    def _audio_callback(self, indata, frames, time_info, status):
        """Audio callback - queue data only if not paused"""
        if not self.running or self.paused_for_stt:
            return

        try:
            if not self.audio_queue.full():
                self.audio_queue.put(bytes(indata))
        except Exception as e:
            logger.error(f"Audio callback error: {e}")

    def _listen_loop(self):
        """Listen loop with STT pause support"""
        logger.info("Wake word listen loop started")

        while self.running:
            try:
                # Skip processing if paused for STT
                if self.paused_for_stt:
                    time.sleep(0.1)
                    continue

                # Get audio data with timeout
                try:
                    data = self.audio_queue.get(timeout=0.5)
                except queue.Empty:
                    continue

                # Process with VOSK
                if self.recognizer.AcceptWaveform(data):
                    # Complete result
                    result = json.loads(self.recognizer.Result())
                    text = result.get("text", "").strip().lower()
                    confidence = result.get("confidence", 0.0)

                    if text:
                        timestamp = time.strftime("%H:%M:%S")
                        logger.info(
                            f"[{timestamp}] SPEECH: '{text}' (confidence: {confidence:.2f})"
                        )
                        self._process_text(text)

            except Exception as e:
                logger.error(f"Listen loop error: {e}")
                time.sleep(0.1)

        logger.info("Wake word listen loop stopped")

    def _process_text(self, text: str):
        """Process recognized text"""
        try:
            # Skip processing if paused for STT
            if self.paused_for_stt:
                return

            # Check for interrupt first
            if any(word in text for word in self.interrupt_words):
                logger.info(f"Interrupt detected: '{text}'")
                self._handle_interrupt()
                return

            # If we're waiting for a command after wake word
            if self.listening_for_command:
                logger.info(f"Command received: '{text}'")
                self._handle_command_received()
                return

            # Check for wake words
            self._check_for_wake_words(text)

        except Exception as e:
            logger.error(f"Error processing text: {e}")

    def _check_for_wake_words(self, text: str):
        """Check text for wake words"""
        if self.paused_for_stt:
            return False

        for wake_word in self.wake_words:
            if wake_word in text:
                logger.info(f"*** WAKE WORD DETECTED: '{wake_word}' in '{text}' ***")
                self._handle_wake_word_detected(wake_word)
                return True
        return False

    def _handle_wake_word_detected(self, wake_word: str):
        """Handle wake word detection"""
        try:
            # Enter listening mode
            self.listening_for_command = True

            # Start timeout timer
            self._start_timeout()

            # Reset recognizer for clean command detection
            self._reset_recognizer()

            # Notify that wake word was detected
            logger.info(f"Wake word '{wake_word}' detected - ready for command")
            self.on_wake_word(wake_word)

        except Exception as e:
            logger.error(f"Error handling wake word: {e}")

    def _handle_command_received(self):
        """Handle when a command is received after wake word"""
        try:
            self._cancel_timeout()
            self.listening_for_command = False

            logger.info("Command received - activating STT server")
            self.on_command_ready()

        except Exception as e:
            logger.error(f"Error handling command: {e}")

    def _handle_interrupt(self):
        """Handle interrupt command"""
        try:
            self._cancel_timeout()
            self.listening_for_command = False
            logger.info("Wake word detection interrupted")

        except Exception as e:
            logger.error(f"Error handling interrupt: {e}")

    def _start_timeout(self):
        """Start timeout timer"""
        self._cancel_timeout()
        self.timeout_timer = threading.Timer(self.timeout_seconds, self._handle_timeout)
        self.timeout_timer.start()
        logger.info(f"Started {self.timeout_seconds}s timeout timer")

    def _handle_timeout(self):
        """Handle timeout - no command received"""
        logger.warning("Timeout - no command received after wake word")
        self.listening_for_command = False
        self.on_timeout()

    # Status methods
    def is_listening_for_command(self) -> bool:
        return self.listening_for_command

    def is_paused_for_stt(self) -> bool:
        return self.paused_for_stt

    def get_wake_words(self) -> List[str]:
        return self.wake_words.copy()


class WakeWordTester:
    def __init__(self):
        self.detection_count = 0
        self.listener = None

    def handle_wake_word(self, word: str):
        """Called when wake word detected"""
        self.detection_count += 1
        timestamp = time.strftime("%H:%M:%S")
        print(f"[{timestamp}] *** WAKE WORD #{self.detection_count}: '{word}' ***")

    def handle_command_ready(self):
        """Called when ready for command"""
        print("*** STT SHOULD ACTIVATE NOW ***")
        # Simulate STT processing
        time.sleep(2)
        print("*** STT COMPLETE - RESUMING WAKE WORD ***")
        self.listener.resume_after_stt()

    def handle_timeout(self):
        """Called on timeout"""
        print("*** TIMEOUT - NO COMMAND RECEIVED ***")

    def run_test(self):
        """Run the wake word test"""
        try:
            print("=" * 60)
            print("OCTAVIA Wake Word Test - Using SimpleWakeWordListener")
            print("=" * 60)

            # Create listener
            self.listener = SimpleWakeWordListener(
                wake_words=["octavia"],
                on_wake_word=self.handle_wake_word,
                on_command_ready=self.handle_command_ready,
                on_timeout=self.handle_timeout,
                interrupt_words=["stop", "cancel"],
                timeout_seconds=5.0,
            )

            print("Starting wake word detection...")
            if self.listener.start():
                print("Wake word detection started successfully!")
                print("Say 'octavia' to test...")
                print("Press Ctrl+C to stop")
                print("-" * 60)

                start_time = time.time()
                last_status = start_time

                while True:
                    time.sleep(1)

                    current_time = time.time()
                    if current_time - last_status >= 30:
                        elapsed = current_time - start_time
                        print(f"\nStatus after {elapsed:.0f}s:")
                        print(f"  Wake word detections: {self.detection_count}")
                        print(
                            f"  Listening for command: {self.listener.is_listening_for_command()}"
                        )
                        print(f"  Paused for STT: {self.listener.is_paused_for_stt()}")
                        print("  Listening...")
                        last_status = current_time

            else:
                print("Failed to start wake word detection")
                return False

        except KeyboardInterrupt:
            print(f"\n\nTest stopped by user")
            print(f"Total wake word detections: {self.detection_count}")

        except Exception as e:
            print(f"Test failed: {e}")
            import traceback

            traceback.print_exc()
            return False

        finally:
            if self.listener:
                self.listener.stop()
                print("Wake word detection stopped")

        return True


def main():
    """Run the test"""
    tester = WakeWordTester()
    success = tester.run_test()

    if success:
        print("Wake word test completed successfully")
    else:
        print("Wake word test failed")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
