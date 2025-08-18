"""
OCTAVIA Wake Word + STT Integration Service
Unified service combining wake word detection and speech-to-text processing
Similar architecture to StyleTTS2 integration for consistency
"""

import asyncio
import logging
import time
import threading
import numpy as np
from typing import Optional, Dict, Any, List, Callable
from dataclasses import dataclass
from enum import Enum
import torch

from .wake_word_listener import WakeWordIntegration
from .audio_infrastructure import UnifiedAudioInfrastructure
from .enhanced_stt_engine import EnhancedSTTEngine, EnhancedSTTConfig


class STTState(Enum):
    """STT processing states"""

    IDLE = "idle"
    RECORDING = "recording"
    PROCESSING = "processing"
    COMPLETED = "completed"
    ERROR = "error"


class VoiceCommandState(Enum):
    """Overall voice command processing states"""

    LISTENING_FOR_WAKE_WORD = "listening_for_wake_word"
    WAKE_WORD_DETECTED = "wake_word_detected"
    RECORDING_COMMAND = "recording_command"
    PROCESSING_STT = "processing_stt"
    COMMAND_READY = "command_ready"
    ERROR = "error"


@dataclass
class VoiceCommandResult:
    """Voice command processing result"""

    success: bool
    transcription: str
    confidence: float
    processing_time: float
    wake_word: str
    error_message: Optional[str] = None
    audio_duration: float = 0.0


@dataclass
class WakeWordSTTConfig:
    """Enhanced configuration for Wake Word + STT service"""

    # Wake word settings
    wake_words: List[str] = None
    wake_word_confidence: float = (
        0.3  # Lower threshold to handle VOSK 0.0 confidence bug
    )
    wake_word_timeout: float = 5.0

    # STT settings (using Enhanced STT Engine)
    stt_config: EnhancedSTTConfig = None

    # Recording settings
    max_recording_duration: float = 15.0
    silence_timeout: float = 2.0
    recording_chunk_size: int = 480  # 30ms chunks

    # Performance settings
    real_time_transcription: bool = True
    vad_enabled: bool = True
    cache_enabled: bool = True

    def __post_init__(self):
        if self.wake_words is None:
            self.wake_words = ["octavia", "hey octavia", "computer"]

        if self.stt_config is None:
            self.stt_config = EnhancedSTTConfig(
                MODEL_NAME="large-v3-turbo",
                CACHE_ENABLED=self.cache_enabled,
                VAD_ENABLED=self.vad_enabled,
            )


class WakeWordSTTService:
    """
    Enhanced Wake Word + STT Service - Phase 3 Implementation
    Unified Wake Word + STT service with Kinect integration
    Your proven pause/resume + callback architecture

    Features:
    - SimpleWakeWordListener (your proven code)
    - WakeWordIntegration (your proven code)
    - KinectAudioManager callbacks
    - Enhanced STT Engine coordination
    - Real-time transcription streaming
    """

    def __init__(
        self,
        audio_infrastructure: UnifiedAudioInfrastructure,
        config: WakeWordSTTConfig = None,
        on_command_ready: Callable[[VoiceCommandResult], None] = None,
        on_state_change: Callable[[VoiceCommandState, VoiceCommandState], None] = None,
        on_transcription_update: Callable[[str, str], None] = None,
    ):
        """
        Initialize Enhanced Wake Word + STT service - Phase 3

        Args:
            audio_infrastructure: Unified audio infrastructure instance
            config: Enhanced configuration settings
            on_command_ready: Callback when voice command is ready
            on_state_change: Callback for state changes
            on_transcription_update: Callback for real-time transcription updates
        """
        self.logger = logging.getLogger(__name__)

        # Enhanced configuration
        self.config = config or WakeWordSTTConfig()
        self.audio_infrastructure = audio_infrastructure
        self.on_command_ready = on_command_ready
        self.on_state_change = on_state_change
        self.on_transcription_update = on_transcription_update

        # State management
        self.state = VoiceCommandState.LISTENING_FOR_WAKE_WORD
        self.stt_state = STTState.IDLE
        self.is_initialized = False
        self.is_active = False

        # Enhanced service components (Phase 3)
        self.wake_word_integration = None  # Your proven WakeWordIntegration
        self.enhanced_stt_engine = None  # Enhanced STT Engine with caching
        self.vad_model = None  # VAD for silence detection

        # Enhanced audio recording for STT (your proven patterns)
        self.recording_active = False
        self.recorded_audio = []
        self.audio_callback_id = None
        self.recording_start_time = 0
        self.vad_silence_count = 0
        self.vad_speech_detected = False

        # Real-time transcription for frontend updates
        self.real_time_transcription = ""
        self.transcription_confidence = 0.0
        self.transcription_lock = threading.Lock()

        # Enhanced performance tracking (your proven metrics)
        self.stats = {
            "wake_word_detections": 0,
            "successful_transcriptions": 0,
            "failed_transcriptions": 0,
            "average_stt_time": 0.0,
            "total_commands_processed": 0,
            "service_start_time": 0,
            "cache_hits": 0,
            "real_time_updates": 0,
            "audio_quality_stats": [],
        }

        self.logger.info("WakeWordSTTService initialized")

    def initialize(self) -> bool:
        """
        Initialize the Enhanced Wake Word + STT service - Phase 3
        Uses your proven initialization patterns with enhanced components
        """
        try:
            self.logger.info(
                "Initializing Enhanced Wake Word + STT service (Phase 3)..."
            )

            # Initialize Enhanced STT engine with caching
            if not self._initialize_enhanced_stt_engine():
                self.logger.error("Failed to initialize Enhanced STT engine")
                return False

            # Initialize VAD for silence detection
            if not self._initialize_vad():
                self.logger.warning(
                    "VAD initialization failed, using simple volume detection"
                )

            # Initialize wake word integration (your proven code)
            if not self._initialize_wake_word_integration():
                self.logger.error("Failed to initialize wake word integration")
                return False

            # Skip audio flow verification during initialization - will be verified when service starts
            self.logger.info("Audio flow verification will be performed when service starts")

            self.is_initialized = True
            self.stats["service_start_time"] = time.time()

            self.logger.info(
                "Enhanced Wake Word + STT service initialized successfully"
            )
            self.logger.info(f"Configuration: Wake words={self.config.wake_words}")
            self.logger.info(f"STT Model: {self.config.stt_config.MODEL_NAME}")
            self.logger.info(
                f"Real-time transcription: {self.config.real_time_transcription}"
            )

            return True

        except Exception as e:
            self.logger.error(
                f"Enhanced Wake Word + STT service initialization failed: {e}"
            )
            return False

    def _initialize_enhanced_stt_engine(self) -> bool:
        """Initialize Enhanced STT engine with comprehensive caching"""
        try:
            self.logger.info(f"Initializing Enhanced STT Engine...")
            self.logger.info(f"Model: {self.config.stt_config.MODEL_NAME}")
            self.logger.info(f"Device: {self.config.stt_config.DEVICE}")
            self.logger.info(f"Cache enabled: {self.config.stt_config.CACHE_ENABLED}")

            # Create Enhanced STT Engine with your proven patterns
            self.enhanced_stt_engine = EnhancedSTTEngine(self.config.stt_config)

            if not self.enhanced_stt_engine.initialize():
                self.logger.error("Enhanced STT Engine initialization failed")
                return False

            # Get initialization statistics
            stats = self.enhanced_stt_engine.get_statistics()
            self.logger.info(f"Enhanced STT Engine ready:")
            self.logger.info(f"  Model loaded: {stats['model_loaded']}")
            self.logger.info(
                f"  Initialization time: {stats['initialization_time']:.2f}s"
            )
            self.logger.info(
                f"  Cache enabled: {stats['cache']['size']}/{stats['cache']['max_size']}"
            )

            # Test with warmup
            test_audio = np.random.random(8000).astype(np.float32)  # 0.5s of noise
            test_result = self.enhanced_stt_engine.transcribe_audio(
                test_audio, "warmup_test"
            )

            if test_result["success"]:
                self.logger.info(
                    f"STT warmup successful (RTF: {test_result['quality_metrics']['real_time_factor']:.3f})"
                )
            else:
                self.logger.warning("STT warmup failed, but engine is ready")

            return True

        except Exception as e:
            self.logger.error(f"Enhanced STT engine initialization failed: {e}")
            return False

    def _initialize_vad(self) -> bool:
        """Initialize Silero VAD for recording"""
        try:

            # Try package import first
            try:
                from silero_vad import (
                    load_silero_vad,
                    get_speech_timestamps,
                    VADIterator,
                    collect_chunks,
                )

                model = load_silero_vad(onnx=False)
                model.eval()

                self.vad_model = model
                self.vad_utils = {
                    "get_speech_timestamps": get_speech_timestamps,
                    "VADIterator": VADIterator,
                    "collect_chunks": collect_chunks,
                }

                self.logger.debug("Silero VAD initialized via package")
                return True

            except ImportError:
                # Fallback to torch.hub
                model, utils = torch.hub.load(
                    repo_or_dir="snakers4/silero-vad",
                    model="silero_vad",
                    force_reload=False,
                    trust_repo=True,
                )

                get_speech_timestamps, _, _, VADIterator, collect_chunks = utils

                self.vad_model = model
                self.vad_utils = {
                    "get_speech_timestamps": get_speech_timestamps,
                    "VADIterator": VADIterator,
                    "collect_chunks": collect_chunks,
                }

                model.eval()
                self.logger.info("Silero VAD initialized via torch.hub")
                return True

        except Exception as e:
            self.logger.warning(f"VAD initialization failed: {e}")
            return False

    def _initialize_wake_word_integration(self) -> bool:
        """Initialize wake word integration with enhanced callbacks"""
        try:
            self.logger.info("Initializing Wake Word Integration (your proven code)...")

            self.wake_word_integration = WakeWordIntegration(
                on_stt_activate=lambda: None,  # Don't use this callback
                on_wake_word_acknowledged=self._on_wake_word_acknowledged,
                audio_infrastructure=self.audio_infrastructure,
            )

            # Setup listener with enhanced configuration
            self.wake_word_integration.setup_listener(
                wake_words=self.config.wake_words,
                confidence_threshold=self.config.wake_word_confidence,
                timeout_seconds=self.config.wake_word_timeout,
            )

            self.logger.info(f"Wake word integration initialized:")
            self.logger.info(f"  Wake words: {self.config.wake_words}")
            self.logger.info(
                f"  Confidence threshold: {self.config.wake_word_confidence}"
            )
            self.logger.info(f"  Timeout: {self.config.wake_word_timeout}s")

            return True

        except Exception as e:
            self.logger.error(f"Wake word integration initialization failed: {e}")
            return False

    def _check_cuda_available(self) -> bool:
        """Check if CUDA is available"""
        try:
            return torch.cuda.is_available()
        except ImportError:
            return False

    def start_service(self) -> bool:
        """
        Start the Wake Word + STT service
        Similar to StyleTTS2 service lifecycle
        """
        if not self.is_initialized:
            self.logger.error("Service not initialized")
            return False

        if self.is_active:
            self.logger.warning("Service already active")
            return True

        try:
            # Verify audio flow now that audio infrastructure should be running
            if not self.verify_audio_flow():
                self.logger.error("Audio flow verification failed")
                return False

            # Start wake word detection
            if not self.wake_word_integration.start():
                self.logger.error("Failed to start wake word detection")
                return False

            self.is_active = True
            self._set_state(VoiceCommandState.LISTENING_FOR_WAKE_WORD)

            self.logger.info("Wake Word + STT service started")
            return True

        except Exception as e:
            self.logger.error(f"Failed to start service: {e}")
            return False

    def stop_service(self):
        """Stop the Wake Word + STT service"""
        if not self.is_active:
            return

        try:
            # Stop recording if active
            if self.recording_active:
                self._stop_recording()

            # Stop wake word detection
            if self.wake_word_integration:
                self.wake_word_integration.stop()

            self.is_active = False
            self._set_state(VoiceCommandState.LISTENING_FOR_WAKE_WORD)

            self.logger.info("Wake Word + STT service stopped")

        except Exception as e:
            self.logger.error(f"Error stopping service: {e}")

    def _set_state(self, new_state: VoiceCommandState):
        """Set service state and notify callbacks"""
        if self.state != new_state:
            old_state = self.state
            self.state = new_state

            self.logger.debug(
                f"Voice command state: {old_state.value} → {new_state.value}"
            )

            if self.on_state_change:
                try:
                    self.on_state_change(old_state, new_state)
                except Exception as e:
                    self.logger.error(f"State change callback error: {e}")

    def _on_wake_word_acknowledged(self, wake_word: str):
        """Callback for wake word acknowledgment - immediately start STT"""
        self.logger.info(f"Wake word acknowledged: {wake_word}")
        self.stats["wake_word_detections"] += 1
        self._set_state(VoiceCommandState.WAKE_WORD_DETECTED)

        # Start STT immediately after acknowledgment (don't wait for more speech)
        self.logger.info("Starting STT immediately after wake word acknowledgment")
        self._on_wake_word_detected()

    def _on_wake_word_detected(self):
        """Enhanced wake word detection handler with better state management"""
        self.logger.info("=== WAKE WORD DETECTED - STARTING STT ===")

        try:
            # Immediate visual feedback
            print("\n[WAKE WORD DETECTED] Ready to listen...")
            print("Speak your command now...")

            # Clear any previous audio data
            self.recorded_audio = []
            self.recording_start_time = time.time()

            # Small delay to prevent wake word from being included in command
            def delayed_start():
                try:
                    time.sleep(0.3)  # 300ms pause

                    # Verify we're still in the correct state
                    if self.state != VoiceCommandState.WAKE_WORD_DETECTED:
                        self.logger.warning("State changed during wake word delay")
                        return

                    self.logger.info("Starting STT recording...")

                    # Start recording with verification
                    if not self._start_command_recording():
                        raise RuntimeError("Failed to start command recording")

                    # State transition with verification
                    if not self.recording_active:
                        raise RuntimeError("Recording failed to activate")

                    self._set_state(VoiceCommandState.RECORDING_COMMAND)
                    print("[LISTENING] Recording your command...")
                    self.logger.info("STT recording started successfully")

                except Exception as e:
                    self.logger.error(f"Error in delayed start: {e}")
                    self._set_state(VoiceCommandState.ERROR)
                    # Attempt to recover
                    self.wake_word_integration.resume_wake_word_after_stt()
                    print("[ERROR] Failed to start listening - try again")

            # Start in a thread with error handling
            start_thread = threading.Thread(target=delayed_start, daemon=True)
            start_thread.start()

        except Exception as e:
            self.logger.error(f"Wake word detection handler error: {e}")
            self._set_state(VoiceCommandState.ERROR)
            self.wake_word_integration.resume_wake_word_after_stt()

    def _start_command_recording(self) -> bool:
        """Enhanced recording start with audio verification"""
        try:
            if self.recording_active:
                self.logger.warning("Recording already active")
                return False

            # Verify audio infrastructure is running
            if (
                not self.audio_infrastructure
                or not self.audio_infrastructure.is_capturing
            ):
                self.logger.error("Audio infrastructure not capturing")
                return False

            # Register callback if not already registered
            if not self.audio_callback_id:
                self.audio_callback_id = (
                    self.audio_infrastructure.register_audio_callback(
                        self._recording_audio_callback, f"stt_recording_{id(self)}"
                    )
                )
                self.logger.info(f"Registered audio callback: {self.audio_callback_id}")

            # Verify callback registration
            if not self.audio_callback_id:
                self.logger.error("Failed to register audio callback")
                return False

            self.recording_active = True
            self.stt_state = STTState.RECORDING
            self.recorded_audio = []  # Clear previous recording
            self.recording_start_time = time.time()

            # Debug: Force a small audio capture to verify flow
            test_start = time.time()
            while time.time() - test_start < 0.5:  # 500ms test window
                if len(self.recorded_audio) > 0:
                    self.logger.info("Audio verification successful - receiving chunks")
                    return True
                time.sleep(0.01)

            self.logger.error("Audio verification failed - no chunks received")
            self.recording_active = False
            return False

        except Exception as e:
            self.logger.error(f"Error starting recording: {e}")
            self.recording_active = False
            return False

    def _recording_audio_callback(self, audio_data: bytes):
        """Enhanced audio callback with better state verification"""
        if not self.recording_active:
            return

        try:
            # Verify audio data
            if not audio_data or len(audio_data) == 0:
                self.logger.warning("Received empty audio chunk")
                return

            # Add to recording buffer
            self.recorded_audio.append(audio_data)

            # Debug logging
            if len(self.recorded_audio) % 20 == 0:  # Log every 20 chunks (~600ms)
                elapsed = time.time() - self.recording_start_time
                self.logger.info(
                    f"Recording: {len(self.recorded_audio)} chunks "
                    f"({elapsed:.1f}s, ~{len(b''.join(self.recorded_audio))/32000:.1f}s audio)"
                )

            # Check recording duration
            current_time = time.time()
            recording_duration = current_time - self.recording_start_time

            if recording_duration > self.config.max_recording_duration:
                self.logger.info(f"Max duration reached: {recording_duration:.1f}s")
                print("[TIMEOUT] Maximum recording time reached")
                asyncio.create_task(self._process_recorded_audio())
                return

            # VAD/silence detection
            if len(self.recorded_audio) >= 10:  # Only check after some audio collected
                self._check_recording_silence()

        except Exception as e:
            self.logger.error(f"Recording callback error: {e}")

    def verify_audio_flow(self) -> bool:
        """Verify audio is flowing through the system"""
        try:
            # Check audio infrastructure
            if (
                not self.audio_infrastructure
                or not self.audio_infrastructure.is_capturing
            ):
                self.logger.error("Audio infrastructure not running")
                return False

            # Check wake word callback
            if not self.wake_word_integration.listener.audio_callback_id:
                self.logger.error("Wake word callback not registered")
                return False

            # Force a test recording
            test_result = self._test_recording()
            if not test_result:
                self.logger.error("Test recording failed")
                return False

            return True

        except Exception as e:
            self.logger.error(f"Audio flow verification failed: {e}")
            return False

    def _test_recording(self) -> bool:
        """Perform a brief test recording"""
        try:
            self.logger.info("Starting test recording...")
            self.recorded_audio = []

            if not self._start_command_recording():
                return False

            # Wait for audio
            start_time = time.time()
            while time.time() - start_time < 1.0:  # 1 second timeout
                if len(self.recorded_audio) > 5:  # Received at least 5 chunks
                    self._stop_recording()
                    self.logger.info(
                        f"Test successful - received {len(self.recorded_audio)} chunks"
                    )
                    return True
                time.sleep(0.05)

            self._stop_recording()
            self.logger.error("Test recording timeout - no audio received")
            return False

        except Exception as e:
            self.logger.error(f"Test recording error: {e}")
            return False

    def _check_recording_silence(self):
        """Check for silence using VAD to stop recording"""
        try:
            if not self.vad_model or len(self.recorded_audio) < 5:
                return

            # Get recent audio for VAD analysis
            recent_chunks = self.recorded_audio[-5:]  # Last 5 chunks
            recent_audio = b"".join(recent_chunks)

            # Convert to float32 for VAD
            audio_np = np.frombuffer(recent_audio, dtype=np.int16)
            audio_float = audio_np.astype(np.float32) / 32768.0

            # Use VAD to detect speech
            audio_tensor = torch.from_numpy(audio_float)

            speech_timestamps = self.vad_utils["get_speech_timestamps"](
                audio_tensor, self.vad_model, threshold=0.5
            )

            has_speech = len(speech_timestamps) > 0

            if has_speech:
                self.vad_speech_detected = True
                self.vad_silence_count = 0
            else:
                if self.vad_speech_detected:  # Only count silence after speech detected
                    self.vad_silence_count += 1

            # Stop recording after silence threshold
            silence_threshold = int(
                self.config.silence_timeout * 16000 / 480 / 5
            )  # Convert to chunk count
            if self.vad_speech_detected and self.vad_silence_count >= silence_threshold:
                self.logger.info("Silence detected after speech - stopping recording")
                print("[SILENCE] Detected silence - processing your command...")
                asyncio.create_task(self._process_recorded_audio())

        except Exception as e:
            self.logger.debug(f"VAD silence check error: {e}")

    def _stop_recording(self):
        """Stop audio recording"""
        if not self.recording_active:
            return

        self.recording_active = False

        # Unregister audio callback
        if self.audio_callback_id:
            self.audio_infrastructure.unregister_callback(self.audio_callback_id)
            self.audio_callback_id = None

        self.logger.info("Recording stopped")

    async def _process_recorded_audio(self):
        """Process recorded audio with Enhanced STT Engine"""
        try:
            self._stop_recording()
            self._set_state(VoiceCommandState.PROCESSING_STT)
            self.stt_state = STTState.PROCESSING

            if not self.recorded_audio:
                self.logger.warning("No audio recorded")
                await self._handle_stt_completion(None, "No audio recorded")
                return

            # Combine recorded audio
            audio_data = b"".join(self.recorded_audio)
            recording_duration = len(audio_data) / (16000 * 2)  # 16kHz, 16-bit

            self.logger.info(
                f"Processing {recording_duration:.1f}s of recorded audio with Enhanced STT"
            )

            # Convert to format for Enhanced STT Engine
            audio_np = np.frombuffer(audio_data, dtype=np.int16)
            audio_float = audio_np.astype(np.float32) / 32768.0

            # Generate request ID for tracking
            request_id = f"voice_cmd_{int(time.time() * 1000)}"

            # Real-time transcription update for frontend
            if self.config.real_time_transcription and self.on_transcription_update:
                self.on_transcription_update("Processing...", "processing")

            # Transcribe with Enhanced STT Engine (includes caching and optimization)
            stt_start = time.time()
            stt_result = self.enhanced_stt_engine.transcribe_audio(
                audio_float, request_id
            )
            processing_time = time.time() - stt_start

            if stt_result["success"]:
                transcript = stt_result["transcription"]
                confidence = stt_result["confidence_score"]

                # Update statistics
                if stt_result.get("cached", False):
                    self.stats["cache_hits"] += 1

                # Real-time transcription update
                if self.config.real_time_transcription and self.on_transcription_update:
                    self.on_transcription_update(transcript, "final")
                    self.stats["real_time_updates"] += 1

                # Log enhanced metrics
                quality_metrics = stt_result["quality_metrics"]
                self.logger.info(
                    f"Enhanced STT completed in {processing_time:.2f}s: '{transcript}'"
                )
                self.logger.debug(
                    f"STT metrics: RTF={quality_metrics['real_time_factor']:.3f}, "
                    f"confidence={confidence:.3f}, cached={stt_result.get('cached', False)}"
                )

                # Store quality stats for analysis
                self.stats["audio_quality_stats"].append(
                    {
                        "duration": recording_duration,
                        "rtf": quality_metrics["real_time_factor"],
                        "confidence": confidence,
                        "processing_time": processing_time,
                        "cached": stt_result.get("cached", False),
                    }
                )

                await self._handle_stt_completion(
                    transcript, None, confidence, processing_time, recording_duration
                )
            else:
                error_msg = stt_result.get("error", "Unknown STT error")
                self.logger.error(f"Enhanced STT failed: {error_msg}")
                await self._handle_stt_completion(None, error_msg)

        except Exception as e:
            self.logger.error(f"Enhanced STT processing error: {e}")
            await self._handle_stt_completion(None, str(e))

    async def _handle_stt_completion(
        self,
        transcript: Optional[str],
        error: Optional[str],
        confidence: float = 0.0,
        processing_time: float = 0.0,
        audio_duration: float = 0.0,
    ):
        """Handle STT completion"""
        try:
            self.stt_state = STTState.COMPLETED if transcript else STTState.ERROR

            # Update statistics
            if transcript:
                self.stats["successful_transcriptions"] += 1
                self.stats["total_commands_processed"] += 1
                self.stats["average_stt_time"] = (
                    self.stats["average_stt_time"]
                    * (self.stats["successful_transcriptions"] - 1)
                    + processing_time
                ) / self.stats["successful_transcriptions"]
            else:
                self.stats["failed_transcriptions"] += 1

            # Create result
            result = VoiceCommandResult(
                success=transcript is not None,
                transcription=transcript or "",
                confidence=confidence,
                processing_time=processing_time,
                wake_word=self.config.wake_words[0],  # Assume first wake word for now
                error_message=error,
                audio_duration=audio_duration,
            )

            if result.success:
                self._set_state(VoiceCommandState.COMMAND_READY)
                self.logger.info(f"Voice command ready: '{result.transcription}'")
                print(
                    f"[SUCCESS] Command recognized: '{result.transcription}' (confidence: {confidence:.2f})"
                )
            else:
                self._set_state(VoiceCommandState.ERROR)
                self.logger.error(f"Voice command failed: {result.error_message}")
                print(
                    f"[ERROR] Sorry, I didn't hear you clearly. {result.error_message}"
                )

            # Notify callback
            if self.on_command_ready:
                try:
                    self.on_command_ready(result)
                except Exception as e:
                    self.logger.error(f"Command ready callback error: {e}")

            # Resume wake word detection
            print("[READY] Listening for wake word again...")
            self.wake_word_integration.resume_wake_word_after_stt()
            self._set_state(VoiceCommandState.LISTENING_FOR_WAKE_WORD)

        except Exception as e:
            self.logger.error(f"Error handling STT completion: {e}")
            print(f"[ERROR] Error processing command: {e}")
            # Ensure wake word detection resumes
            self.wake_word_integration.resume_wake_word_after_stt()
            self._set_state(VoiceCommandState.LISTENING_FOR_WAKE_WORD)

    def get_status(self) -> Dict[str, Any]:
        """Get comprehensive service status with Enhanced STT Engine metrics"""
        wake_word_status = (
            self.wake_word_integration.get_status()
            if self.wake_word_integration
            else {}
        )

        # Get Enhanced STT Engine status
        stt_engine_status = {}
        if self.enhanced_stt_engine:
            stt_stats = self.enhanced_stt_engine.get_statistics()
            stt_health = self.enhanced_stt_engine.get_health_status()
            stt_cache_stats = self.enhanced_stt_engine.get_cache_statistics()

            stt_engine_status = {
                "model_loaded": stt_stats["model_loaded"],
                "health_status": stt_health["status"],
                "total_processed": stt_stats["total_processed"],
                "success_rate": stt_stats["success_rate"],
                "average_rtf": stt_stats["avg_rtf"],
                "cache_hit_rate": stt_stats["cache"]["hit_rate_percent"],
                "cache_effectiveness": stt_cache_stats["cache_effectiveness"],
                "gpu_memory_free": stt_stats.get("gpu_memory_current", {}).get(
                    "free_mb", 0
                ),
            }

        return {
            "service": {
                "initialized": self.is_initialized,
                "active": self.is_active,
                "state": self.state.value,
                "stt_state": self.stt_state.value,
                "phase": "Enhanced Phase 3",
            },
            "wake_word": wake_word_status,
            "stt_engine": stt_engine_status,
            "recording": {
                "active": self.recording_active,
                "duration": (
                    time.time() - self.recording_start_time
                    if self.recording_active
                    else 0
                ),
                "chunks_recorded": len(self.recorded_audio),
            },
            "real_time_transcription": {
                "enabled": self.config.real_time_transcription,
                "current_text": self.real_time_transcription,
                "confidence": self.transcription_confidence,
                "updates_sent": self.stats["real_time_updates"],
            },
            "configuration": {
                "wake_words": self.config.wake_words,
                "wake_word_confidence": self.config.wake_word_confidence,
                "stt_model": self.config.stt_config.MODEL_NAME,
                "stt_device": self.config.stt_config.DEVICE,
                "max_recording_duration": self.config.max_recording_duration,
                "silence_timeout": self.config.silence_timeout,
                "cache_enabled": self.config.cache_enabled,
                "vad_enabled": self.config.vad_enabled,
            },
            "statistics": self.stats.copy(),
        }

    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive enhanced statistics"""
        uptime = (
            time.time() - self.stats["service_start_time"]
            if self.stats["service_start_time"]
            else 0
        )

        # Basic service statistics
        service_stats = {
            "uptime_seconds": uptime,
            "wake_word_detections": self.stats["wake_word_detections"],
            "successful_transcriptions": self.stats["successful_transcriptions"],
            "failed_transcriptions": self.stats["failed_transcriptions"],
            "total_commands_processed": self.stats["total_commands_processed"],
            "average_stt_time": self.stats["average_stt_time"],
            "success_rate": (
                self.stats["successful_transcriptions"]
                / max(self.stats["total_commands_processed"], 1)
            ),
            "cache_hits": self.stats["cache_hits"],
            "real_time_updates": self.stats["real_time_updates"],
        }

        # Enhanced STT Engine statistics
        stt_engine_stats = {}
        if self.enhanced_stt_engine:
            stt_engine_stats = self.enhanced_stt_engine.get_statistics()

        # Audio quality analysis
        quality_analysis = {}
        if self.stats["audio_quality_stats"]:
            quality_data = self.stats["audio_quality_stats"]
            quality_analysis = {
                "total_recordings": len(quality_data),
                "average_rtf": np.mean([q["rtf"] for q in quality_data]),
                "average_confidence": np.mean([q["confidence"] for q in quality_data]),
                "average_duration": np.mean([q["duration"] for q in quality_data]),
                "cache_hit_rate": np.mean([q["cached"] for q in quality_data]) * 100,
                "rtf_p95": np.percentile([q["rtf"] for q in quality_data], 95),
                "confidence_p95": np.percentile(
                    [q["confidence"] for q in quality_data], 95
                ),
            }

        return {
            "service_statistics": service_stats,
            "stt_engine_statistics": stt_engine_stats,
            "audio_quality_analysis": quality_analysis,
            "configuration_summary": {
                "wake_words_count": len(self.config.wake_words),
                "stt_model": self.config.stt_config.MODEL_NAME,
                "cache_enabled": self.config.cache_enabled,
                "real_time_enabled": self.config.real_time_transcription,
                "vad_enabled": self.config.vad_enabled,
            },
        }


# Convenience functions for easy integration
def create_wake_word_stt_service(
    audio_infrastructure: UnifiedAudioInfrastructure, **kwargs
) -> WakeWordSTTService:
    """Create and initialize Wake Word + STT service"""
    service = WakeWordSTTService(audio_infrastructure, **kwargs)

    if not service.initialize():
        raise RuntimeError("Failed to initialize Wake Word + STT service")

    return service


# Example usage and testing
if __name__ == "__main__":

    async def test_service():
        """Test the unified service"""

        def on_command_ready(result: VoiceCommandResult):
            if result.success:
                print(
                    f"  Command: '{result.transcription}' (conf: {result.confidence:.2f}, time: {result.processing_time:.2f}s)"
                )
            else:
                print(f"  Command failed: {result.error_message}")

        def on_state_change(old_state: VoiceCommandState, new_state: VoiceCommandState):
            print(f"State change: {old_state.value} -> {new_state.value}")

        try:
            from .audio_infrastructure import get_kinect_audio_infrastructure

            print("Creating audio infrastructure...")
            audio_infra = get_kinect_audio_infrastructure()

            print("Creating Wake Word + STT service...")
            service = create_wake_word_stt_service(
                audio_infrastructure=audio_infra,
                wake_words=["octavia", "computer"],
                on_command_ready=on_command_ready,
                on_state_change=on_state_change,
            )

            # Start audio and service
            if audio_infra.start_capture():
                print("Audio infrastructure started")

                if service.start_service():
                    print("Wake Word + STT service started")
                    print("Say 'octavia' then speak a command...")

                    # Monitor service
                    while True:
                        await asyncio.sleep(5)
                        status = service.get_status()
                        print(
                            f"Status: {status['service']['state']} | Wake words: {status['wake_word']['statistics']['detections']}"
                        )

        except KeyboardInterrupt:
            print("\n Stopping...")
        except Exception as e:
            print(f"Error: {e}")
            import traceback

            traceback.print_exc()
        finally:
            if "service" in locals():
                service.stop_service()
            if "audio_infra" in locals():
                audio_infra.shutdown()
            print("Done.")

    if __name__ == "__main__":
        asyncio.run(test_service())
