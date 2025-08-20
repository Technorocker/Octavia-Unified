"""
OpenWakeWord Integration for OCTAVIA
Modern wake word detection replacing VOSK with better streaming performance
Designed for Windows with ONNX runtime and built-in VAD support
"""

import asyncio
import os
import time
import queue
import threading
import logging
import numpy as np
from typing import Callable, Optional, List, Dict, Any, TYPE_CHECKING
from enum import Enum
from dataclasses import dataclass
import openwakeword
from openwakeword.model import Model as OpenWakeWordModel
from src.core.config_utils import get_confidence_threshold

if TYPE_CHECKING:
    from .audio_infrastructure import UnifiedAudioInfrastructure


class WakeWordState(Enum):
    """Wake word detection states for proper workflow management"""
    
    STOPPED = "stopped"
    LISTENING = "listening"
    WAKE_WORD_DETECTED = "wake_word_detected"
    WAITING_FOR_COMMAND = "waiting_for_command"
    PAUSED_FOR_STT = "paused_for_stt"
    PAUSED_FOR_TTS = "paused_for_tts"
    ERROR = "error"


@dataclass
class WakeWordDetection:
    """Wake word detection result with metadata"""
    
    word: str
    confidence: float
    timestamp: float
    is_partial: bool = False
    exact_match: bool = True  # OpenWakeWord always provides exact matches
    audio_level: float = 0.0


class OpenWakeWordEngine:
    """
    Modern wake word detection engine using OpenWakeWord
    Features: built-in VAD, streaming optimization, no buffer issues
    """

    def __init__(
        self,
        wake_words: List[str] = None,
        confidence_threshold: float = None,
        model_path: str = None,
        detection_callback: Callable[[WakeWordDetection], None] = None,
        enable_vad: bool = True,
        vad_threshold: float = 0.5,
    ):
        self.logger = logging.getLogger(__name__)

        # Configuration
        self.wake_words = [
            word.lower().strip() for word in (wake_words or ["hey jarvis"])
        ]
        self.confidence_threshold = confidence_threshold if confidence_threshold is not None else get_confidence_threshold()
        self.detection_callback = detection_callback
        self.enable_vad = enable_vad
        self.vad_threshold = vad_threshold

        # State management
        self.state = WakeWordState.STOPPED
        self.running = False
        self.paused_for_stt = False
        self.paused_for_tts = False

        # Audio processing
        self.audio_queue = queue.Queue(maxsize=200)
        self.processing_thread = None

        # Deduplication system
        self.last_detection_text = ""
        self.last_detection_time = 0
        self.detection_cooldown = 1.5
        self.last_tts_end = 0
        self.tts_cooldown = 3.0

        # Statistics and monitoring
        self.stats = {
            "detections": 0,
            "false_positives": 0,
            "true_positives": 0,
            "start_time": 0,
            "audio_chunks_processed": 0,
            "avg_audio_level": 0,
            "last_detection_time": 0,
        }

        # OpenWakeWord model
        self.oww_model = None
        self.model_path = model_path
        self._load_openwakeword_model()

        # Audio processing parameters
        self.sample_rate = 16000
        self.chunk_size = 1280  # 80ms chunks (optimal for OpenWakeWord)
        
        # Audio buffering for chunk size conversion
        self.audio_buffer = np.array([], dtype=np.int16)
        self.buffer_lock = threading.Lock()

        self.logger.info(f"OpenWakeWord Engine initialized")
        self.logger.info(f"Wake words: {self.wake_words}")
        self.logger.info(f"Confidence threshold: {self.confidence_threshold}")
        self.logger.info(f"VAD enabled: {self.enable_vad} (threshold: {self.vad_threshold})")
        self.logger.info(f"Expected chunk size: {self.chunk_size} samples (80ms at 16kHz)")
        self.logger.info(f"Audio buffering enabled for chunk size conversion")

    def _load_openwakeword_model(self):
        """Load OpenWakeWord model with local model path"""
        try:
            models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'models', 'openwakeword')
            models_dir = os.path.abspath(models_dir)
            
            if self.model_path:
                # Use specific model path
                model_files = [self.model_path]
            else:
                # Auto-detect available models based on wake words
                model_files = []
                for wake_word in self.wake_words:
                    if "jarvis" in wake_word:
                        model_file = os.path.join(models_dir, "hey_jarvis_v0.1.onnx")
                        if os.path.exists(model_file):
                            model_files.append(model_file)
                    elif "alexa" in wake_word:
                        model_file = os.path.join(models_dir, "alexa_v0.1.onnx")
                        if os.path.exists(model_file):
                            model_files.append(model_file)
                    elif "mycroft" in wake_word:
                        model_file = os.path.join(models_dir, "hey_mycroft_v0.1.onnx")
                        if os.path.exists(model_file):
                            model_files.append(model_file)
                    elif "rhasspy" in wake_word:
                        model_file = os.path.join(models_dir, "hey_rhasspy_v0.1.onnx")
                        if os.path.exists(model_file):
                            model_files.append(model_file)

                # Default to hey_jarvis if no specific models found
                if not model_files:
                    default_model = os.path.join(models_dir, "hey_jarvis_v0.1.onnx")
                    if os.path.exists(default_model):
                        model_files.append(default_model)

            # Prepare model arguments
            model_kwargs = {}
            if self.enable_vad:
                model_kwargs['vad_threshold'] = self.vad_threshold

            if not model_files:
                # Fall back to default OpenWakeWord models
                self.logger.warning(f"No local models found in {models_dir}, using default OpenWakeWord models")
                self.oww_model = OpenWakeWordModel(**model_kwargs)
            else:
                self.logger.info(f"Loading OpenWakeWord models: {model_files}")
                model_kwargs['wakeword_models'] = model_files
                self.oww_model = OpenWakeWordModel(**model_kwargs)

            # Get available wake word labels
            self.available_labels = list(self.oww_model.models.keys())
            self.logger.info(f"Available wake word labels: {self.available_labels}")

        except Exception as e:
            raise Exception(f"Failed to load OpenWakeWord model: {e}")

    def add_audio_chunk(self, audio_data: bytes) -> bool:
        """Add audio chunk for processing (thread-safe)"""
        if not self.running or self.paused_for_stt or self.paused_for_tts:
            return False

        try:
            if not self.audio_queue.full():
                self.audio_queue.put_nowait(audio_data)
                return True
            else:
                # Drop oldest chunk if queue full
                try:
                    self.audio_queue.get_nowait()
                    self.audio_queue.put_nowait(audio_data)
                    return True
                except queue.Empty:
                    return False
        except Exception as e:
            self.logger.warning(f"Error adding audio chunk: {e}")
            return False

    def _check_wake_word_detection(
        self,
        predictions: Dict[str, float],
        audio_level: float = 0.0,
    ) -> Optional[WakeWordDetection]:
        """Check OpenWakeWord predictions for wake word matches"""
        current_time = time.time()

        # TTS cooldown check
        if current_time - self.last_tts_end < self.tts_cooldown:
            return None

        # Check each prediction against our configured wake words
        for label, confidence in predictions.items():
            if confidence >= self.confidence_threshold:
                # Map OpenWakeWord labels to our wake words
                detected_word = self._map_label_to_wake_word(label)
                if detected_word:
                    # Deduplication check
                    if (
                        detected_word == self.last_detection_text
                        and current_time - self.last_detection_time < self.detection_cooldown
                    ):
                        continue

                    detection = WakeWordDetection(
                        word=detected_word,
                        confidence=confidence,
                        timestamp=current_time,
                        is_partial=False,  # OpenWakeWord provides final results
                        exact_match=True,
                        audio_level=audio_level,
                    )

                    # Update deduplication tracking
                    self.last_detection_text = detected_word
                    self.last_detection_time = current_time
                    self.stats["detections"] += 1
                    self.stats["last_detection_time"] = current_time

                    self.logger.info(
                        f"WAKE WORD DETECTED: '{detected_word}' "
                        f"(confidence: {confidence:.3f}, threshold: {self.confidence_threshold:.3f}, "
                        f"audio: {audio_level:.0f})"
                    )

                    return detection

        return None

    def _map_label_to_wake_word(self, label: str) -> Optional[str]:
        """Map OpenWakeWord model labels to our configured wake words"""
        label_lower = label.lower()
        
        for wake_word in self.wake_words:
            wake_word_lower = wake_word.lower()
            
            # Direct matches
            if label_lower == wake_word_lower:
                return wake_word
            
            # Partial matches for common patterns
            if "jarvis" in wake_word_lower and "jarvis" in label_lower:
                return wake_word
            elif "alexa" in wake_word_lower and "alexa" in label_lower:
                return wake_word
            elif "mycroft" in wake_word_lower and "mycroft" in label_lower:
                return wake_word
            elif "rhasspy" in wake_word_lower and "rhasspy" in label_lower:
                return wake_word
            elif "computer" in wake_word_lower and "jarvis" in label_lower:
                # Map "computer" to jarvis model
                return wake_word
            elif ("octavia" in wake_word_lower or "computer" in wake_word_lower) and "jarvis" in label_lower:
                # Map "octavia" or "computer" to jarvis model
                return wake_word

        return None

    def _process_audio_loop(self):
        """Main audio processing loop using OpenWakeWord"""
        self.logger.info("OpenWakeWord processing loop started")

        while self.running:
            try:
                if self.paused_for_stt or self.paused_for_tts:
                    time.sleep(0.1)
                    continue

                try:
                    audio_data = self.audio_queue.get(timeout=0.5)
                    self.stats["audio_chunks_processed"] += 1
                except queue.Empty:
                    continue

                # Convert audio data to numpy array
                audio_array = np.frombuffer(audio_data, dtype=np.int16)
                
                # Debug: Log incoming chunk size (only for first few chunks)
                if self.stats["audio_chunks_processed"] < 3:
                    self.logger.debug(f"Incoming audio chunk: {len(audio_array)} samples")
                
                # Calculate audio level for the incoming chunk
                rms = np.sqrt(np.mean(audio_array.astype(np.float64) ** 2))

                # Update average audio level
                if self.stats["avg_audio_level"] == 0:
                    self.stats["avg_audio_level"] = rms
                else:
                    self.stats["avg_audio_level"] = (
                        self.stats["avg_audio_level"] * 0.9 + rms * 0.1
                    )

                # Skip very quiet audio
                if np.isnan(rms) or rms < 30:
                    continue

                # Add to buffer and process in OpenWakeWord-sized chunks
                with self.buffer_lock:
                    self.audio_buffer = np.concatenate([self.audio_buffer, audio_array])
                    
                    # Process all complete chunks
                    while len(self.audio_buffer) >= self.chunk_size:
                        # Extract one chunk
                        chunk = self.audio_buffer[:self.chunk_size]
                        self.audio_buffer = self.audio_buffer[self.chunk_size:]
                        
                        # Process with OpenWakeWord
                        try:
                            predictions = self.oww_model.predict(chunk)
                            
                            # Check for wake word detection
                            detection = self._check_wake_word_detection(predictions, rms)
                            if detection and self.detection_callback:
                                self.detection_callback(detection)

                        except Exception as e:
                            self.logger.warning(f"OpenWakeWord prediction error: {e}")
                            # Clear buffer on persistent errors to prevent buildup
                            if "Invalid input shape" in str(e):
                                self.logger.warning("Clearing audio buffer due to shape error")
                                self.audio_buffer = np.array([], dtype=np.int16)
                            break

            except Exception as e:
                self.logger.error(f"Audio processing error: {e}")
                if not self.running:
                    break
                time.sleep(0.1)

        self.logger.info("OpenWakeWord processing loop stopped")

    def start(self) -> bool:
        """Start wake word detection"""
        if self.running:
            return True

        try:
            self.running = True
            self.paused_for_stt = False
            self.paused_for_tts = False
            self.state = WakeWordState.LISTENING

            # Clear audio queue and buffer
            while not self.audio_queue.empty():
                try:
                    self.audio_queue.get_nowait()
                except queue.Empty:
                    break
            
            # Clear audio buffer
            with self.buffer_lock:
                self.audio_buffer = np.array([], dtype=np.int16)

            # Initialize statistics
            self.stats["start_time"] = time.time()
            self.stats["audio_chunks_processed"] = 0

            # Start processing thread
            self.processing_thread = threading.Thread(
                target=self._process_audio_loop, daemon=True, name="openwakeword_processor"
            )
            self.processing_thread.start()

            self.logger.info("OpenWakeWord detection started")
            return True

        except Exception as e:
            self.logger.error(f"Failed to start OpenWakeWord detection: {e}")
            self.running = False
            self.state = WakeWordState.ERROR
            return False

    def stop(self):
        """Stop wake word detection"""
        if not self.running:
            return

        self.logger.info("Stopping OpenWakeWord detection...")
        self.running = False
        self.state = WakeWordState.STOPPED

        # Wait for processing thread
        if self.processing_thread and self.processing_thread.is_alive():
            self.processing_thread.join(timeout=2.0)

        self.logger.info("OpenWakeWord detection stopped")

    def pause_for_stt(self):
        """Pause wake word detection during STT processing"""
        self.paused_for_stt = True
        self.state = WakeWordState.PAUSED_FOR_STT
        self.logger.info("OpenWakeWord detection paused for STT")

    def resume_after_stt(self):
        """Resume wake word detection after STT completes"""
        self.paused_for_stt = False
        self.state = WakeWordState.LISTENING
        self.logger.info("OpenWakeWord detection resumed after STT")

    def pause_for_tts(self):
        """Pause wake word detection during TTS playback"""
        self.paused_for_tts = True
        self.state = WakeWordState.PAUSED_FOR_TTS
        self.logger.info("OpenWakeWord detection paused for TTS")

    def resume_after_tts(self):
        """Resume wake word detection after TTS completes"""
        self.paused_for_tts = False
        self.last_tts_end = time.time()
        self.state = WakeWordState.LISTENING

        # Clear audio queue to remove any TTS echo
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break

        # Clear audio buffer to remove any TTS audio
        with self.buffer_lock:
            self.audio_buffer = np.array([], dtype=np.int16)

        self.logger.info("OpenWakeWord detection resumed after TTS")

    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive wake word detection statistics"""
        uptime = (
            time.time() - self.stats["start_time"] if self.stats["start_time"] else 0
        )

        detection_rate = (
            self.stats["detections"]
            / max(self.stats["audio_chunks_processed"], 1)
            * 1000
        )

        return {
            "state": self.state.value,
            "running": self.running,
            "paused_for_stt": self.paused_for_stt,
            "paused_for_tts": self.paused_for_tts,
            "uptime_seconds": uptime,
            "performance": {
                "total_detections": self.stats["detections"],
                "detection_rate_per_1k_chunks": detection_rate,
                "audio_chunks_processed": self.stats["audio_chunks_processed"],
                "avg_audio_level": self.stats["avg_audio_level"],
            },
            "configuration": {
                "wake_words": self.wake_words,
                "confidence_threshold": self.confidence_threshold,
                "detection_cooldown": self.detection_cooldown,
                "tts_cooldown": self.tts_cooldown,
                "vad_enabled": self.enable_vad,
                "vad_threshold": self.vad_threshold,
                "available_labels": self.available_labels,
            },
            "timing": {
                "last_detection": self.stats["last_detection_time"],
                "last_tts_end": self.last_tts_end,
                "time_since_last_detection": (
                    time.time() - self.stats["last_detection_time"]
                    if self.stats["last_detection_time"]
                    else 0
                ),
            },
        }

    def set_confidence_threshold(self, threshold: float):
        """Update confidence threshold during runtime"""
        self.confidence_threshold = threshold
        self.logger.info(f"Updated confidence threshold: {threshold}")


# Integration class for drop-in replacement of VOSK-based system
class OpenWakeWordIntegration:
    """
    Integration wrapper for OpenWakeWord engine
    Drop-in replacement for the VOSK-based wake word detection
    """

    def __init__(
        self,
        wake_words: List[str] = None,
        confidence_threshold: float = None,
        on_wake_word_detected: Callable[[str], None] = None,
        enable_vad: bool = True,
        vad_threshold: float = 0.5,
    ):
        self.logger = logging.getLogger(__name__)
        self.event_loop = asyncio.get_event_loop()
        self.on_wake_word_detected = on_wake_word_detected

        # Create OpenWakeWord engine with callback
        self.engine = OpenWakeWordEngine(
            wake_words=wake_words or ["hey jarvis"],
            confidence_threshold=confidence_threshold if confidence_threshold is not None else get_confidence_threshold(),
            detection_callback=self._on_engine_detection,
            enable_vad=enable_vad,
            vad_threshold=vad_threshold,
        )

        # Audio infrastructure integration
        self.audio_infrastructure = None
        self.audio_callback_id = None
        self.using_audio_infrastructure = False

        # Simple state tracking
        self.last_detection = None

        self.logger.info("OpenWakeWord Integration initialized")

    def _on_engine_detection(self, detection: WakeWordDetection):
        """Handle detection from the OpenWakeWord engine (thread-safe)"""
        self.last_detection = detection
        if not self.on_wake_word_detected:
            return

        cb = self.on_wake_word_detected

        # If callback is async, run it safely
        if asyncio.iscoroutinefunction(cb):
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            if loop and loop.is_running():
                asyncio.run_coroutine_threadsafe(cb(detection.word), loop)
            else:
                # No running loop in this thread; run in a new thread with its own loop
                threading.Thread(
                    target=lambda: asyncio.run(cb(detection.word)),
                    daemon=True,
                    name="openwakeword_cb_runner",
                ).start()
            return

        # Sync callback
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            loop.call_soon_threadsafe(cb, detection.word)
        else:
            cb(detection.word)

    def add_audio_chunk(self, audio_data: bytes) -> bool:
        """Add audio chunk and check for wake word detection"""
        return self.engine.add_audio_chunk(audio_data)

    def check_for_wake_word(self, text: str, confidence: float = 0.0) -> bool:
        """Check text for wake word (compatibility method - not used with OpenWakeWord)"""
        # This method is kept for compatibility but not used with OpenWakeWord
        # OpenWakeWord works directly with audio, not transcribed text
        return False

    def start(self) -> bool:
        """Start wake word detection"""
        return self.engine.start()

    def stop(self):
        """Stop wake word detection"""
        self.engine.stop()

    def pause_for_stt(self):
        """Pause for STT processing"""
        self.engine.pause_for_stt()

    def resume_after_stt(self):
        """Resume after STT processing"""
        self.engine.resume_after_stt()

    def pause_for_tts(self):
        """Pause for TTS playback"""
        self.engine.pause_for_tts()

    def resume_after_tts(self):
        """Resume after TTS playback"""
        self.engine.resume_after_tts()

    def get_statistics(self) -> Dict[str, Any]:
        """Get wake word statistics"""
        return self.engine.get_statistics()

    def get_last_detection(self) -> Optional[WakeWordDetection]:
        """Get the last wake word detection"""
        return self.last_detection

    def register_with_audio_infrastructure(
        self, audio_infra: "UnifiedAudioInfrastructure"
    ) -> bool:
        """
        Register with audio infrastructure for coordinated audio handling
        """
        try:
            self.audio_infrastructure = audio_infra

            # Register callback for real-time audio processing
            self.audio_callback_id = audio_infra.register_audio_callback(
                self._audio_infrastructure_callback, "openwakeword_service"
            )

            self.using_audio_infrastructure = True
            self.logger.info(
                "Registered with audio infrastructure for OpenWakeWord detection"
            )
            return True

        except Exception as e:
            self.logger.error(f"Failed to register with audio infrastructure: {e}")
            return False

    def unregister_from_audio_infrastructure(self) -> bool:
        """Unregister from audio infrastructure"""
        try:
            if self.audio_infrastructure and self.audio_callback_id:
                success = self.audio_infrastructure.unregister_callback(
                    self.audio_callback_id
                )

                if success:
                    self.audio_infrastructure = None
                    self.audio_callback_id = None
                    self.using_audio_infrastructure = False
                    self.logger.info("Unregistered from audio infrastructure")
                    return True
                else:
                    self.logger.warning(
                        "Failed to unregister callback from audio infrastructure"
                    )
                    return False

            return True  # Already unregistered

        except Exception as e:
            self.logger.error(f"Error unregistering from audio infrastructure: {e}")
            return False

    def _audio_infrastructure_callback(self, audio_data: bytes):
        """
        Callback for receiving audio data from audio infrastructure
        """
        try:
            # Process audio through OpenWakeWord engine
            self.add_audio_chunk(audio_data)

        except Exception as e:
            self.logger.error(f"Error processing audio from infrastructure: {e}")

    def is_using_audio_infrastructure(self) -> bool:
        """Check if currently using audio infrastructure"""
        return self.using_audio_infrastructure


if __name__ == "__main__":
    # Test the OpenWakeWord engine
    import sounddevice as sd

    def test_wake_word_callback(word: str):
        print(f"Wake word detected: {word}")

    # Create integration
    wake_word = OpenWakeWordIntegration(
        wake_words=["hey jarvis", "octavia"],
        confidence_threshold=None,  # Use centralized config
        on_wake_word_detected=test_wake_word_callback,
        enable_vad=True,
        vad_threshold=0.5,
    )

    print("Starting OpenWakeWord detection test...")
    if wake_word.start():
        print("OpenWakeWord detection started. Say 'hey jarvis' or 'octavia'...")

        try:
            # Simple audio capture for testing
            def audio_callback(indata, frames, time, status):
                if status:
                    print(f"Audio status: {status}")
                wake_word.add_audio_chunk(bytes(indata))

            with sd.RawInputStream(
                samplerate=16000,
                blocksize=1280,  # 80ms chunks
                dtype="int16",
                channels=1,
                callback=audio_callback,
            ):
                input("Press Enter to stop...")

        except KeyboardInterrupt:
            pass
        finally:
            wake_word.stop()
            print("OpenWakeWord detection stopped")
    else:
        print("Failed to start OpenWakeWord detection")