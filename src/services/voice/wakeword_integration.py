"""
Enhanced Wake Word Detection Integration for OCTAVIA
Enterprise-grade wake word detection with adaptive confidence, deduplication, and statistics
Based on proven standalone implementation, enhanced for production use
Supports audio infrastructure integration for coordinated audio handling
"""

import asyncio
import os
import json
import time
import queue
import threading
import logging
import numpy as np
from typing import Callable, Optional, List, Dict, Any, TYPE_CHECKING
from enum import Enum
from dataclasses import dataclass
from src.core.config_utils import get_confidence_threshold

# Try to import OpenWakeWord (preferred)
try:
    from .openwakeword_integration import OpenWakeWordIntegration as OpenWakeWordEngine
    OPENWAKEWORD_AVAILABLE = True
except ImportError:
    OPENWAKEWORD_AVAILABLE = False

# Try to import VOSK (fallback)
try:
    from vosk import Model, KaldiRecognizer
    VOSK_AVAILABLE = True
except ImportError:
    VOSK_AVAILABLE = False

# Try to import enhanced confidence scoring
try:
    from src.services.ai.confidence.enhanced_confidence_scoring import (
        EnhancedConfidenceScorer,
        ConfidenceMetrics,
    )

    ENHANCED_CONFIDENCE_AVAILABLE = True
except ImportError:
    ENHANCED_CONFIDENCE_AVAILABLE = False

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
    exact_match: bool = False
    audio_level: float = 0.0


class EnhancedWakeWordEngine:
    """
    Enterprise-grade wake word detection engine
    Features: adaptive confidence, deduplication, statistics, state management
    """

    def __init__(
        self,
        wake_words: List[str] = None,
        confidence_threshold: float = None,
        model_path: str = None,
        interrupt_words: List[str] = None,
        detection_callback: Callable[[WakeWordDetection], None] = None,
    ):
        self.logger = logging.getLogger(__name__)

        # Configuration
        self.wake_words = [
            word.lower().strip() for word in (wake_words or ["octavia", "computer"])
        ]
        self.base_confidence_threshold = confidence_threshold if confidence_threshold is not None else get_confidence_threshold()
        self.interrupt_words = set(
            word.lower().strip()
            for word in (interrupt_words or ["stop", "cancel", "nevermind"])
        )
        self.detection_callback = detection_callback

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

        # Partial result tracking to detect stuck recognition
        self.last_partial_text = ""
        self.partial_repeat_count = 0
        self.max_partial_repeats = 5  # Reset after 5 identical partials
        self.last_partial_time = 0
        self.last_audio_activity_time = 0  # Track when we last processed audio
        self.silence_reset_threshold = 5.0  # Reset after 5 seconds of no updates

        # Noise adaptation system
        self.noise_floor = 0  # Background noise level
        self.noise_adaptation_samples = 100  # Samples to establish noise floor
        self.noise_sample_count = 0

        # Wake word confirmation system for noisy environments
        self.recent_wake_word_candidates = []  # Store recent potential detections
        self.confirmation_window = 2.0  # Seconds to look for confirmation

        # Statistics and monitoring
        self.stats = {
            "detections": 0,
            "false_positives": 0,
            "true_positives": 0,
            "partial_detections": 0,
            "final_detections": 0,
            "start_time": 0,
            "audio_chunks_processed": 0,
            "avg_audio_level": 0,
            "last_detection_time": 0,
        }

        # VOSK model
        self.model = None
        self.recognizer = None
        self._load_vosk_model(model_path)

        # Enhanced confidence scoring
        self.enhanced_confidence_scorer = None
        if ENHANCED_CONFIDENCE_AVAILABLE:
            try:
                self.enhanced_confidence_scorer = EnhancedConfidenceScorer(
                    self.wake_words
                )
                self.logger.info("Enhanced confidence scoring enabled")
            except Exception as e:
                self.logger.warning(
                    f"Enhanced confidence scoring failed to initialize: {e}"
                )

        self.logger.info(f"Enhanced Wake Word Engine initialized")
        self.logger.info(f"Wake words: {self.wake_words}")
        self.logger.info(f"Interrupt words: {self.interrupt_words}")
        self.logger.info(f"Base confidence threshold: {self.base_confidence_threshold}")

    def _load_vosk_model(self, model_path: str = None):
        """Load VOSK model with fallback paths"""
        possible_paths = [
            model_path,
            "models/vosk/vosk-model-en-us-0.22",
            "models/vosk/vosk-model-en-us-0.22-lgraph",
            "models/vosk/vosk-model-small-en-us-0.15",
        ]

        # Filter out None values
        possible_paths = [p for p in possible_paths if p is not None]

        model_path = None
        for path in possible_paths:
            if os.path.exists(path):
                model_path = path
                break

        if not model_path:
            raise FileNotFoundError(f"VOSK model not found in paths: {possible_paths}")

        try:
            self.logger.info(f"Loading VOSK model: {model_path}")
            self.model = Model(model_path)
            self.recognizer = KaldiRecognizer(self.model, 16000)
            self.recognizer.SetWords(True)
            self.logger.info("VOSK model loaded successfully")
        except Exception as e:
            raise Exception(f"Failed to load VOSK model: {e}")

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

    def _check_wake_word_with_adaptive_confidence(
        self,
        text: str,
        confidence: float,
        is_partial: bool = False,
        audio_level: float = 0.0,
    ) -> Optional[WakeWordDetection]:
        """Enhanced wake word detection with TV dialogue filtering and adaptive confidence"""
        current_time = time.time()

        # TTS cooldown check
        if current_time - self.last_tts_end < self.tts_cooldown:
            return None

        # Deduplication check
        if (
            text == self.last_detection_text
            and current_time - self.last_detection_time < self.detection_cooldown
        ):
            return None

        text_lower = text.lower().strip()

        # TV dialogue filtering - reject if text contains TV/movie indicators
        tv_indicators = [
            "the",
            "that",
            "this",
            "there",
            "then",
            "they",
            "them",
            "these",
            "those",
            "said",
            "says",
            "tell",
            "told",
            "ask",
            "asked",
            "come",
            "came",
            "going",
            "went",
            "like",
            "just",
            "really",
            "actually",
            "probably",
            "maybe",
            "perhaps",
            "because",
            "should",
            "would",
            "could",
            "might",
            "will",
            "shall",
            "every",
            "never",
            "always",
            "sometimes",
            "often",
            "usually",
            "through",
            "around",
            "about",
            "between",
            "during",
            "before",
            "after",
        ]

        # Check for TV dialogue patterns
        words_in_text = text_lower.split()
        tv_word_count = sum(1 for word in words_in_text if word in tv_indicators)
        tv_ratio = tv_word_count / max(len(words_in_text), 1)

        # If more than 40% of words are TV indicators, likely TV dialogue
        if tv_ratio > 0.4 and len(words_in_text) > 3:
            return None

        # Check for conversational patterns that suggest TV dialogue
        conversational_patterns = [
            "you know",
            "i think",
            "i mean",
            "you see",
            "look at",
            "listen to",
            "what do you",
            "how do you",
            "why don't you",
            "can you",
            "will you",
            "i don't",
            "you don't",
            "he doesn't",
            "she doesn't",
            "we don't",
            "they don't",
        ]

        for pattern in conversational_patterns:
            if pattern in text_lower and len(words_in_text) > 4:
                return None

        for wake_word in self.wake_words:
            # Check if wake word appears as complete word(s) in the text
            wake_word_words = wake_word.split()

            # For single word wake words, check if it exists as a complete word
            exact_match = False
            span_start = None
            if len(wake_word_words) == 1:
                if wake_word in words_in_text:
                    exact_match = True
                    span_start = words_in_text.index(wake_word)
            else:
                # For multi-word wake words, check if the sequence exists
                for i in range(len(words_in_text) - len(wake_word_words) + 1):
                    if words_in_text[i : i + len(wake_word_words)] == wake_word_words:
                        exact_match = True
                        span_start = i
                        break

            # Only proceed if we have an exact word match or reasonable substring match
            substring_match = (not exact_match) and (wake_word in text_lower)
            if not exact_match and not substring_match:
                continue

            # If it's only a substring match, be very strict about confidence
            if not exact_match and substring_match:
                # Only allow substring matches if they're reasonable (avoid "he" matching "the")
                if len(wake_word) < 4 or len(text_lower) < len(wake_word) + 2:
                    continue

            # Proximity check - wake word should be isolated or at start/end
            if exact_match and span_start is not None:
                context_start = max(0, span_start - 2)
                context_end = min(
                    len(words_in_text), span_start + len(wake_word_words) + 2
                )
                context_words = words_in_text[context_start:context_end]
                context_tv_count = sum(1 for w in context_words if w in tv_indicators)
                if context_tv_count > 3:
                    self.logger.debug(
                        f"Wake word '{wake_word}' rejected due to TV context (count: {context_tv_count})"
                    )
                    continue

            # Enhanced adaptive confidence for living room environment
            if is_partial:
                # Partials: stricter for non-exact matches to reduce TV false positives
                min_confidence = (
                    0.0
                    if exact_match
                    else max(0.4, self.base_confidence_threshold - 0.3)
                )
            else:
                # Finals: more lenient for exact matches but stricter for partial matches
                min_confidence = (
                    0.0
                    if exact_match
                    else max(0.3, self.base_confidence_threshold - 0.4)
                )

            # TV environment adaptations
            if self.noise_floor > 300:  # Very noisy (TV + room noise)
                if exact_match:
                    min_confidence *= 0.5  # Very lenient for exact matches
                else:
                    min_confidence *= 1.2  # Stricter for non-exact to avoid TV pickup
            elif self.noise_floor > 150:  # Moderately noisy
                if exact_match:
                    min_confidence *= 0.7
                else:
                    min_confidence *= 1.1

            # Signal quality analysis
            if self.noise_floor > 0:
                snr = audio_level / max(self.noise_floor, 50)
                if snr > 3.0:  # Very clear signal - likely user, not TV
                    confidence += 0.3
                elif snr > 2.0:  # Good signal
                    confidence += 0.2
                elif snr > 1.5:  # Decent signal
                    confidence += 0.1
                elif snr < 0.8:  # Poor signal - likely background/TV
                    confidence -= 0.2

            # Audio level boost for clear speech vs background
            if audio_level > 800:  # Very clear speech
                confidence += 0.4
            elif audio_level > 500:  # Clear speech
                confidence += 0.3
            elif audio_level > 300:  # Moderate speech
                confidence += 0.1
            elif audio_level < 150:  # Likely background/TV
                confidence -= 0.3

            # Exact match boost for wake words in clean context
            if exact_match and tv_ratio < 0.2:  # Low TV indicator ratio
                confidence = max(confidence, 0.6)

            # Handle VOSK 0.0 confidence with context analysis
            if confidence == 0.0 and exact_match and tv_ratio < 0.3:
                confidence = 0.5

            # Use enhanced confidence scoring if available
            final_confidence = confidence
            confidence_explanation = None

            if self.enhanced_confidence_scorer:
                try:
                    enhanced_metrics = (
                        self.enhanced_confidence_scorer.calculate_enhanced_confidence(
                            text=text,
                            detected_wake_word=wake_word,
                            vosk_confidence=confidence,
                            audio_rms=audio_level,
                            is_partial=is_partial,
                            system_state="idle",
                        )
                    )

                    final_confidence = enhanced_metrics.combined_confidence
                    confidence_explanation = (
                        self.enhanced_confidence_scorer.get_confidence_explanation(
                            enhanced_metrics
                        )
                    )

                    # Use enhanced confidence for threshold check
                    if final_confidence >= (min_confidence * 0.8):
                        pass  # Continue to create detection
                    else:
                        if confidence < min_confidence:
                            continue  # Skip this detection

                except Exception as e:
                    self.logger.warning(f"Enhanced confidence scoring error: {e}")
                    final_confidence = confidence  # Fall back to original

            detection = WakeWordDetection(
                word=wake_word,
                confidence=final_confidence,
                timestamp=current_time,
                is_partial=is_partial,
                exact_match=exact_match,
                audio_level=audio_level,
            )

            # Update deduplication tracking
            self.last_detection_text = text
            self.last_detection_time = current_time
            self.stats["detections"] += 1

            if is_partial:
                self.stats["partial_detections"] += 1
            else:
                self.stats["final_detections"] += 1
            self.stats["last_detection_time"] = current_time

            # Enhanced logging with confidence explanation
            confidence_details = ""
            if confidence_explanation:
                confidence_details = (
                    f", enhanced: {confidence_explanation['confidence_grade']}"
                )

            self.logger.info(
                f"WAKE WORD DETECTED: '{wake_word}' in '{text}' "
                f"({'partial' if is_partial else 'final'}, conf: {final_confidence:.2f}{confidence_details}, "
                f"exact: {exact_match}, threshold: {min_confidence:.2f}, audio: {audio_level:.0f})"
            )

            return detection

        return None

    def _process_audio_loop(self):
        """Main audio processing loop with enhanced analysis"""
        self.logger.info("Wake word processing loop started")

        while self.running:
            try:
                if self.paused_for_stt or self.paused_for_tts:
                    time.sleep(0.1)
                    continue

                try:
                    audio_data = self.audio_queue.get(timeout=0.5)
                    self.stats["audio_chunks_processed"] += 1
                    self.last_audio_activity_time = time.time()
                except queue.Empty:
                    # Check if we've been silent too long and need a reset
                    current_time = time.time()
                    if (self.last_audio_activity_time > 0 and 
                        current_time - self.last_audio_activity_time > self.silence_reset_threshold and
                        self.last_partial_text):
                        self.logger.debug(f"No audio activity for {current_time - self.last_audio_activity_time:.1f}s, resetting VOSK")
                        try:
                            self.recognizer = KaldiRecognizer(self.model, 16000)
                            self.recognizer.SetWords(True)
                            self.last_partial_text = ""
                            self.partial_repeat_count = 0
                            self.last_partial_time = 0
                        except Exception as e:
                            self.logger.warning(f"Failed to reset VOSK after silence: {e}")
                    continue

                # Audio level analysis
                audio_array = np.frombuffer(audio_data, dtype=np.int16)
                rms = np.sqrt(np.mean(audio_array.astype(np.float64) ** 2))

                # Update average audio level (rolling average)
                if self.stats["avg_audio_level"] == 0:
                    self.stats["avg_audio_level"] = rms
                else:
                    self.stats["avg_audio_level"] = (
                        self.stats["avg_audio_level"] * 0.9 + rms * 0.1
                    )

                # Establish noise floor for first 100 samples
                if self.noise_sample_count < self.noise_adaptation_samples:
                    if self.noise_floor == 0:
                        self.noise_floor = rms
                    else:
                        self.noise_floor = self.noise_floor * 0.95 + rms * 0.05
                    self.noise_sample_count += 1
                    if self.noise_sample_count == self.noise_adaptation_samples:
                        self.logger.info(
                            f"Noise floor established: {self.noise_floor:.0f} RMS"
                        )

                # Skip completely silent audio but be more lenient for noisy environments
                if np.isnan(rms) or rms < 30:  # Lower threshold for noisy environments
                    continue

                # Process with VOSK
                if self.recognizer.AcceptWaveform(audio_data):
                    # Final result
                    result = json.loads(self.recognizer.Result())
                    text = result.get("text", "").strip()
                    confidence = result.get("confidence", 0.0)

                    # Debug: Log all recognized text
                    if text:
                        self.logger.debug(
                            f"VOSK recognized: '{text}' (conf: {confidence:.2f})"
                        )

                    if text:
                        detection = self._check_wake_word_with_adaptive_confidence(
                            text, confidence, is_partial=False, audio_level=rms
                        )
                        if detection:
                            # Call detection callback if available
                            if self.detection_callback:
                                self.detection_callback(detection)

                            # Reset VOSK recognizer to clear the buffer and prevent long accumulations
                            try:
                                self.recognizer = KaldiRecognizer(self.model, 16000)
                                self.recognizer.SetWords(True)
                                self.logger.debug(
                                    "VOSK recognizer reset after wake word detection"
                                )
                            except Exception as e:
                                self.logger.warning(
                                    f"Failed to reset VOSK recognizer: {e}"
                                )

                            # Clear the audio queue to remove any buffered audio
                            while not self.audio_queue.empty():
                                try:
                                    self.audio_queue.get_nowait()
                                except queue.Empty:
                                    break

                            continue  # Continue processing
                        else:
                            # No wake word found - reset recognizer to prevent buffer buildup
                            if len(text.split()) > 5:  # If sentence is getting long, reset
                                try:
                                    self.recognizer = KaldiRecognizer(self.model, 16000)
                                    self.recognizer.SetWords(True)
                                    self.logger.debug(f"VOSK recognizer reset - long sentence without wake word: '{text}'")
                                except Exception as e:
                                    self.logger.warning(f"Failed to reset VOSK recognizer: {e}")

                else:
                    # Partial result for faster detection
                    partial_result = json.loads(self.recognizer.PartialResult())
                    partial_text = partial_result.get("partial", "").strip()
                    current_time = time.time()

                    # Track partial result repetition to detect stuck recognition
                    if partial_text == self.last_partial_text and partial_text:
                        self.partial_repeat_count += 1
                        
                        # Check if the stuck partial might contain a wake word
                        contains_wake_word = any(wake_word in partial_text.lower() for wake_word in self.wake_words)
                        
                        # More aggressive reset if:
                        # 1. Same partial repeated too many times
                        # 2. Been stuck for too long 
                        # 3. Contains wake word but stuck (force finalization)
                        should_reset = False
                        reset_reason = ""
                        
                        if self.partial_repeat_count >= self.max_partial_repeats:
                            should_reset = True
                            reset_reason = f"repeated {self.partial_repeat_count} times"
                        elif current_time - self.last_partial_time > 3.0 and partial_text:
                            should_reset = True  
                            reset_reason = f"stuck for {current_time - self.last_partial_time:.1f}s"
                        elif contains_wake_word and self.partial_repeat_count >= 2:
                            # More aggressive for wake words - reset after just 2 repeats
                            should_reset = True
                            reset_reason = f"contains wake word, repeated {self.partial_repeat_count} times"
                        
                        if should_reset:
                            self.logger.debug(f"VOSK stuck on partial '{partial_text}' ({reset_reason}) - forcing reset")
                            
                            # If it contains a wake word, try to process it first before reset
                            if contains_wake_word:
                                self.logger.info(f"Attempting wake word detection on stuck partial: '{partial_text}'")
                                detection = self._check_wake_word_with_adaptive_confidence(
                                    partial_text, 0.0, is_partial=True, audio_level=rms
                                )
                                if detection:
                                    self.logger.info(f"WAKE WORD DETECTED from stuck partial: '{detection.word}'")
                                    if self.detection_callback:
                                        self.detection_callback(detection)
                            
                            try:
                                # Try to force a final result first by calling FinalResult
                                try:
                                    final_result = json.loads(self.recognizer.FinalResult())
                                    final_text = final_result.get("text", "").strip()
                                    if final_text:
                                        self.logger.debug(f"Forced final result: '{final_text}'")
                                        # Process the final result for wake word detection
                                        final_detection = self._check_wake_word_with_adaptive_confidence(
                                            final_text, final_result.get("confidence", 0.0), is_partial=False, audio_level=rms
                                        )
                                        if final_detection:
                                            self.logger.info(f"WAKE WORD DETECTED from forced final: '{final_detection.word}'")
                                            if self.detection_callback:
                                                self.detection_callback(final_detection)
                                except Exception as e:
                                    self.logger.debug(f"Could not force final result: {e}")
                                
                                # Now reset the recognizer
                                self.recognizer = KaldiRecognizer(self.model, 16000)
                                self.recognizer.SetWords(True)
                                self.partial_repeat_count = 0
                                self.last_partial_text = ""
                                self.last_partial_time = current_time
                                
                                # Clear audio queue to ensure fresh start
                                while not self.audio_queue.empty():
                                    try:
                                        self.audio_queue.get_nowait()
                                    except queue.Empty:
                                        break
                                        
                                continue
                            except Exception as e:
                                self.logger.warning(f"Failed to reset stuck VOSK recognizer: {e}")
                    else:
                        # Different partial text - reset counter
                        self.partial_repeat_count = 0
                        if partial_text != self.last_partial_text:
                            self.last_partial_time = current_time
                        self.last_partial_text = partial_text

                    # Debug: Log partial results occasionally
                    if partial_text and len(partial_text) > 3:
                        self.logger.debug(f"VOSK partial: '{partial_text}' (repeat: {self.partial_repeat_count})")

                    if partial_text and len(partial_text.split()) >= 1:
                        detection = self._check_wake_word_with_adaptive_confidence(
                            partial_text, 0.0, is_partial=True, audio_level=rms
                        )
                        if detection:
                            # Call detection callback if available
                            if self.detection_callback:
                                self.detection_callback(detection)

                            # Reset VOSK recognizer to clear the buffer
                            try:
                                self.recognizer = KaldiRecognizer(self.model, 16000)
                                self.recognizer.SetWords(True)
                                self.logger.debug(
                                    "VOSK recognizer reset after partial wake word detection"
                                )
                            except Exception as e:
                                self.logger.warning(
                                    f"Failed to reset VOSK recognizer: {e}"
                                )

                            # Clear the audio queue to remove any buffered audio
                            while not self.audio_queue.empty():
                                try:
                                    self.audio_queue.get_nowait()
                                except queue.Empty:
                                    break

                            continue  # Continue processing
                        else:
                            # No wake word in partial - reset if getting too long to prevent buffer buildup
                            # BUT only if it doesn't contain the wake word at all (to prevent the issue you found)
                            contains_wake_word = any(wake_word in partial_text.lower() for wake_word in self.wake_words)
                            if len(partial_text.split()) > 8 and not contains_wake_word:  # Reset only if no wake word present
                                try:
                                    self.recognizer = KaldiRecognizer(self.model, 16000)
                                    self.recognizer.SetWords(True)
                                    self.logger.debug(f"VOSK recognizer reset - long partial without wake word: '{partial_text}'")
                                except Exception as e:
                                    self.logger.warning(f"Failed to reset VOSK recognizer: {e}")

            except Exception as e:
                self.logger.error(f"Audio processing error: {e}")
                if not self.running:
                    break
                time.sleep(0.1)

        self.logger.info("Wake word processing loop stopped")

    def start(self) -> bool:
        """Start wake word detection"""
        if self.running:
            return True

        try:
            self.running = True
            self.paused_for_stt = False
            self.paused_for_tts = False
            self.state = WakeWordState.LISTENING

            # Clear audio queue
            while not self.audio_queue.empty():
                try:
                    self.audio_queue.get_nowait()
                except queue.Empty:
                    break

            # Reset recognizer
            self.recognizer.Reset()

            # Reset partial tracking 
            self.last_partial_text = ""
            self.partial_repeat_count = 0
            self.last_partial_time = 0
            self.last_audio_activity_time = 0

            # Initialize statistics
            self.stats["start_time"] = time.time()
            self.stats["audio_chunks_processed"] = 0

            # Start processing thread
            self.processing_thread = threading.Thread(
                target=self._process_audio_loop, daemon=True, name="wake_word_processor"
            )
            self.processing_thread.start()

            self.logger.info("Wake word detection started")
            return True

        except Exception as e:
            self.logger.error(f"Failed to start wake word detection: {e}")
            self.running = False
            self.state = WakeWordState.ERROR
            return False

    def stop(self):
        """Stop wake word detection"""
        if not self.running:
            return

        self.logger.info("Stopping wake word detection...")
        self.running = False
        self.state = WakeWordState.STOPPED

        # Wait for processing thread
        if self.processing_thread and self.processing_thread.is_alive():
            self.processing_thread.join(timeout=2.0)

        self.logger.info("Wake word detection stopped")

    def pause_for_stt(self):
        """Pause wake word detection during STT processing"""
        self.paused_for_stt = True
        self.state = WakeWordState.PAUSED_FOR_STT
        self.logger.info("Wake word detection paused for STT")

    def resume_after_stt(self):
        """Resume wake word detection after STT completes"""
        self.paused_for_stt = False
        self.state = WakeWordState.LISTENING
        # Reset recognizer to clear any residual audio
        self.recognizer.Reset()
        self.logger.info("Wake word detection resumed after STT")

    def pause_for_tts(self):
        """Pause wake word detection during TTS playback"""
        self.paused_for_tts = True
        self.state = WakeWordState.PAUSED_FOR_TTS
        self.logger.info("Wake word detection paused for TTS")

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

        # Reset recognizer
        self.recognizer.Reset()
        self.logger.info("Wake word detection resumed after TTS")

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

        success_rate = (
            (self.stats["true_positives"] / max(self.stats["detections"], 1))
            if self.stats["detections"] > 0
            else 0
        )

        return {
            "state": self.state.value,
            "running": self.running,
            "paused_for_stt": self.paused_for_stt,
            "paused_for_tts": self.paused_for_tts,
            "uptime_seconds": uptime,
            "performance": {
                "total_detections": self.stats["detections"],
                "partial_detections": self.stats["partial_detections"],
                "final_detections": self.stats["final_detections"],
                "false_positives": self.stats["false_positives"],
                "true_positives": self.stats["true_positives"],
                "detection_rate_per_1k_chunks": detection_rate,
                "success_rate": success_rate,
                "audio_chunks_processed": self.stats["audio_chunks_processed"],
                "avg_audio_level": self.stats["avg_audio_level"],
                "noise_floor": self.noise_floor,
                "noise_adaptation_complete": self.noise_sample_count
                >= self.noise_adaptation_samples,
            },
            "configuration": {
                "wake_words": self.wake_words,
                "interrupt_words": list(self.interrupt_words),
                "base_confidence_threshold": self.base_confidence_threshold,
                "detection_cooldown": self.detection_cooldown,
                "tts_cooldown": self.tts_cooldown,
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

    def update_wake_words(self, wake_words: List[str]):
        """Update wake words during runtime"""
        self.wake_words = [word.lower().strip() for word in wake_words]
        self.logger.info(f"Updated wake words: {self.wake_words}")

    def set_confidence_threshold(self, threshold: float):
        """Update confidence threshold during runtime"""
        self.base_confidence_threshold = threshold
        self.logger.info(f"Updated confidence threshold: {threshold}")


# Integration class for simple voice system
class SimpleWakeWordIntegration:
    """
    Simple integration wrapper for wake word engines
    Automatically chooses OpenWakeWord (preferred) or VOSK (fallback)
    Designed to replace the basic wake word detection in simple_voice_system.py
    Supports audio infrastructure integration for coordinated audio handling
    """

    def __init__(
        self,
        wake_words: List[str] = None,
        confidence_threshold: float = None,
        on_wake_word_detected: Callable[[str], None] = None,
        engine_type: str = "auto",  # "auto", "openwakeword", "vosk"
    ):
        self.logger = logging.getLogger(__name__)
        self.event_loop = asyncio.get_event_loop()
        self.on_wake_word_detected = on_wake_word_detected
        self.engine_type = None

        # Determine which engine to use
        if engine_type == "auto":
            if OPENWAKEWORD_AVAILABLE:
                self.engine_type = "openwakeword"
            elif VOSK_AVAILABLE:
                self.engine_type = "vosk"
            else:
                raise ImportError("Neither OpenWakeWord nor VOSK is available")
        elif engine_type == "openwakeword":
            if not OPENWAKEWORD_AVAILABLE:
                raise ImportError("OpenWakeWord is not available")
            self.engine_type = "openwakeword"
        elif engine_type == "vosk":
            if not VOSK_AVAILABLE:
                raise ImportError("VOSK is not available")
            self.engine_type = "vosk"
        else:
            raise ValueError(f"Unknown engine type: {engine_type}")

        # Create the appropriate engine
        if self.engine_type == "openwakeword":
            self.logger.info("Using OpenWakeWord engine (modern, no buffer issues)")
            # Store original wake words for callback mapping
            self.original_wake_words = wake_words or ["octavia"]
            
            # Convert "octavia" to "hey jarvis" for OpenWakeWord compatibility
            oww_wake_words = []
            for word in self.original_wake_words:
                if word.lower() in ["octavia", "computer"]:
                    oww_wake_words.append("hey jarvis")  # Map to available model
                else:
                    oww_wake_words.append(word)
            
            self.engine = OpenWakeWordEngine(
                wake_words=oww_wake_words,
                confidence_threshold=confidence_threshold if confidence_threshold is not None else get_confidence_threshold(),
                on_wake_word_detected=self._on_engine_detection_simple,
                enable_vad=True,
                vad_threshold=0.3,  # Lower VAD threshold for better speech detection
            )
        else:  # vosk
            self.original_wake_words = wake_words or ["octavia"]
            self.logger.info("Using VOSK engine (legacy, may have buffer issues)")
            self.engine = EnhancedWakeWordEngine(
                wake_words=wake_words or ["octavia"],
                confidence_threshold=confidence_threshold if confidence_threshold is not None else get_confidence_threshold(),
                detection_callback=self._on_engine_detection,
            )

        # Audio infrastructure integration
        self.audio_infrastructure = None
        self.audio_callback_id = None
        self.using_audio_infrastructure = False

        # Simple state tracking
        self.last_detection = None

        self.logger.info(f"Wake Word Integration initialized with {self.engine_type} engine")

    def _on_engine_detection_simple(self, word: str):
        """Handle detection from OpenWakeWord engine (simple callback)"""
        if self.on_wake_word_detected:
            # Map back to original wake word if needed
            mapped_word = word
            if self.engine_type == "openwakeword" and ("jarvis" in word.lower()):
                # Check if user originally requested "octavia" or "computer"
                for orig_word in self.original_wake_words:
                    if orig_word.lower() in ["octavia", "computer"]:
                        mapped_word = orig_word
                        break
            self.on_wake_word_detected(mapped_word)

    def _on_engine_detection(self, detection: WakeWordDetection):
        """Handle detection from the enhanced engine (thread-safe, works with sync or async callbacks)."""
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
                    name="wakeword_cb_runner",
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
        if not self.engine.add_audio_chunk(audio_data):
            return False

        # Check if processing thread found a detection
        # In practice, this would be handled by the processing thread
        # For now, we'll process synchronously for simplicity
        return True

    def check_for_wake_word(self, text: str, confidence: float = 0.0) -> bool:
        """Check text for wake word (for compatibility with simple system)"""
        detection = self.engine._check_wake_word_with_adaptive_confidence(
            text, confidence, is_partial=False
        )

        if detection:
            self.last_detection = detection
            if self.on_wake_word_detected:
                self.on_wake_word_detected(detection.word)
            return True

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

        Args:
            audio_infra: UnifiedAudioInfrastructure instance

        Returns:
            bool: True if registration successful
        """
        try:
            self.audio_infrastructure = audio_infra

            # Register callback for real-time audio processing
            self.audio_callback_id = audio_infra.register_audio_callback(
                self._audio_infrastructure_callback, "wake_word_service"
            )

            self.using_audio_infrastructure = True
            self.logger.info(
                "Registered with audio infrastructure for wake word detection"
            )
            return True

        except Exception as e:
            self.logger.error(f"Failed to register with audio infrastructure: {e}")
            return False

    def unregister_from_audio_infrastructure(self) -> bool:
        """
        Unregister from audio infrastructure

        Returns:
            bool: True if unregistration successful
        """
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

        Args:
            audio_data: Raw audio bytes from audio infrastructure
        """
        try:
            # Process audio through wake word engine
            self.add_audio_chunk(audio_data)

        except Exception as e:
            self.logger.error(f"Error processing audio from infrastructure: {e}")

    def is_using_audio_infrastructure(self) -> bool:
        """Check if currently using audio infrastructure"""
        return self.using_audio_infrastructure


if __name__ == "__main__":
    # Test the enhanced wake word engine
    import sounddevice as sd

    def test_wake_word_callback(word: str):
        print(f"Wake word detected: {word}")

    # Create integration
    wake_word = SimpleWakeWordIntegration(
        wake_words=["octavia"],
        confidence_threshold=None,  # Use centralized config
        on_wake_word_detected=test_wake_word_callback,
    )

    print("Starting wake word detection test...")
    if wake_word.start():
        print("Wake word detection started. Say 'octavia' or 'computer'...")

        try:
            # Simple audio capture for testing
            def audio_callback(indata, frames, time, status):
                if status:
                    print(f"Audio status: {status}")
                wake_word.add_audio_chunk(bytes(indata))

            with sd.RawInputStream(
                samplerate=16000,
                blocksize=4000,
                dtype="int16",
                channels=1,
                callback=audio_callback,
            ):
                input("Press Enter to stop...")

        except KeyboardInterrupt:
            pass
        finally:
            wake_word.stop()
            print("Wake word detection stopped")
    else:
        print("Failed to start wake word detection")
