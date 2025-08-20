#!/usr/bin/env python3
"""
Enhanced Voice Pipeline Orchestrator for OCTAVIA
Incorporates all improvements: beamforming, enhanced confidence, TV dialogue filtering
Room-optimized for 100" TV setup with Kinect beamforming
"""

import asyncio
import logging
import time
import threading
import traceback
import os
from typing import Optional, Dict, Any, Callable, List
from dataclasses import dataclass, asdict
from enum import Enum
import numpy as np
import sounddevice as sd
from src.core.config_utils import get_confidence_threshold

# Import our enhanced components
from src.services.voice.audio_infrastructure import (
    create_audio_infrastructure,
)
from src.services.voice.wakeword_integration import SimpleWakeWordIntegration
from src.services.voice.stt_integration import SimpleSTTIntegration
from src.services.voice.tts_integration import SimpleStyleTTS2Integration

# Import AI Engine for enterprise-grade AI integration
from src.services.ai.ai_engine import create_ai_engine, AIEngine

# Import our new enhancements
try:
    from src.services.ai.confidence.enhanced_confidence_scoring import (
        EnhancedConfidenceScorer,
    )
    from src.hardware.kinect.kinect_beamforming_integration import (
        KinectAudioProcessor,
        BeamformingConfig,
    )
    from src.hardware.kinect.room_optimized_beamforming import (
        create_room_optimized_beamforming_config,
    )

    ENHANCED_FEATURES_AVAILABLE = True
except ImportError as e:
    logging.warning(f"Enhanced features not available: {e}")
    ENHANCED_FEATURES_AVAILABLE = False


class EnhancedPipelineState(Enum):
    """Enhanced pipeline states with beamforming awareness"""

    STOPPED = "stopped"
    INITIALIZING = "initializing"
    CALIBRATING_BEAMFORMING = "calibrating_beamforming"
    LISTENING = "listening"
    WAKE_WORD_DETECTED = "wake_word_detected"
    RECORDING_COMMAND = "recording_command"
    PROCESSING_STT = "processing_stt"
    PROCESSING_AI = "processing_ai"
    GENERATING_TTS = "generating_tts"
    SPEAKING = "speaking"
    ERROR = "error"
    SHUTDOWN = "shutdown"


@dataclass
class EnhancedPipelineConfig:
    """Enhanced pipeline configuration with room optimization"""

    # Basic voice settings
    wake_words: List[str]
    confidence_threshold: float

    # Room optimization
    room_layout: Dict[str, Any]
    beamforming_config: Dict[str, Any]

    # Enhanced features
    enhanced_confidence_enabled: bool
    tv_dialogue_filtering_enabled: bool
    kinect_beamforming_enabled: bool

    # AI Engine config (replacing supervisor config)
    ai_engine_config: Dict[str, Any]
    tts_config: Dict[str, Any]

    # Performance
    performance_settings: Dict[str, Any]


@dataclass
class EnhancedInteractionResult:
    """Enhanced interaction result with confidence and beamforming metrics"""

    success: bool
    wake_word: str
    user_command: str
    ai_response: str
    total_time: float
    breakdown_times: Dict[str, float]

    # Enhanced metrics
    confidence_metrics: Optional[Dict[str, Any]] = None
    beamforming_metrics: Optional[Dict[str, Any]] = None
    tv_filtering_applied: bool = False
    audio_quality_score: float = 0.0
    error_message: Optional[str] = None


class EnhancedVoicePipelineOrchestrator:
    """
    Enhanced Voice Pipeline Orchestrator
    Integrates room-optimized beamforming, enhanced confidence scoring, and TV dialogue filtering
    """

    def __init__(
        self,
        ai_engine: Optional[AIEngine] = None,
        config: EnhancedPipelineConfig = None,
        on_interaction_complete: Callable[[EnhancedInteractionResult], None] = None,
        on_state_change: Callable[
            [EnhancedPipelineState, EnhancedPipelineState], None
        ] = None,
    ):
        self.logger = logging.getLogger(__name__)
        self.event_loop = asyncio.get_event_loop()

        # Core components
        self.ai_engine = ai_engine
        self.config = config or self._create_default_config()
        self.on_interaction_complete = on_interaction_complete
        self.on_state_change = on_state_change

        # Conversation state for continuations
        self.last_ai_response = None
        self.last_query = None
        self.pending_continuation = False

        # Enhanced components
        self.audio_infrastructure = None
        self.kinect_beamformer = None
        self.confidence_scorer = None

        # Model preloading integration
        self.voice_models_ready = False
        self.model_preload_status = {}

        # Voice services (modular architecture)
        self.wake_word_service = None
        self.stt_service = None
        self.tts_service = None

        # Notification sound for wake word acknowledgment
        self.notification_sound_path = "sounds/wake_acknowledged.wav"

        # State management
        self.state = EnhancedPipelineState.STOPPED
        self.is_initialized = False
        self.is_active = False
        self.is_speaking = False
        self.is_recording = False  # Flag to prevent duplicate recording

        # Current interaction tracking
        self.current_interaction = {
            "start_time": 0,
            "wake_word": "",
            "user_command": "",
            "ai_response": "",
            "stage_times": {},
            "confidence_data": {},
            "beamforming_data": {},
        }

        # Enhanced statistics
        self.stats = {
            "total_interactions": 0,
            "successful_interactions": 0,
            "failed_interactions": 0,
            "tv_filtered_attempts": 0,
            "beamforming_improvements": 0,
            "average_confidence_score": 0.0,
            "average_total_time": 0.0,
            "service_start_time": 0,
            "room_optimization_active": False,
        }

        # Thread safety
        self.state_lock = threading.Lock()

        self.logger.info("Enhanced Voice Pipeline Orchestrator initialized")

    @staticmethod
    async def run_sync(func: Callable[..., Any], *args, **kwargs) -> Any:
        """Run a synchronous function inside the async event loop without blocking."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, lambda: func(*args, **kwargs))

    def _create_default_config(self) -> EnhancedPipelineConfig:
        """Create default enhanced configuration"""

        # Get room-optimized beamforming config
        room_beamforming_config = {}
        if ENHANCED_FEATURES_AVAILABLE:
            try:
                room_beamforming_config = create_room_optimized_beamforming_config()
            except Exception as e:
                self.logger.warning(f"Could not load room optimization: {e}")

        return EnhancedPipelineConfig(
            wake_words=["octavia"],
            confidence_threshold=get_confidence_threshold(),  # Use centralized config
            room_layout={
                "tv_position": "wall_mounted_100_inch",
                "kinect_position": "below_tv_centered",
                "user_position": "couch_center_3m",
                "speaker_config": "left_right_high",
            },
            beamforming_config=room_beamforming_config,
            enhanced_confidence_enabled=ENHANCED_FEATURES_AVAILABLE,
            tv_dialogue_filtering_enabled=True,
            kinect_beamforming_enabled=ENHANCED_FEATURES_AVAILABLE,
            ai_engine_config={
                "timeout": 10.0,  # Reduced timeout since models are hot
                "retries": 1,
                "voice_optimized": True,
            },
            tts_config={
                "model_path": "models/StyleTTS2",
                "speaker_file": "models/StyleTTS2/speakers/jarvis_speaker.wav",
                "device": "auto",
            },
            performance_settings={
                "max_concurrent_interactions": 1,
                "interaction_timeout": 60.0,
                "tts_timeout": 30.0,
                "beamforming_calibration_time": 3.0,
            },
        )

    async def verify_voice_models_ready(self) -> bool:
        """
        Verify voice models are preloaded and ready
        Called by centralized model preloader
        """
        try:
            self.logger.info("Verifying voice system model readiness...")

            # Check if AI Engine is ready for voice processing
            if self.ai_engine:
                health_status = await self.run_sync(self.ai_engine.get_health_status)
                if health_status.get("ready", False):
                    model_name = health_status["config"]["supervisor_model"]
                    self.logger.info(f"AI Engine ready with model: {model_name}")
                else:
                    self.logger.warning(
                        "AI Engine not ready - may have slower responses"
                    )
            else:
                self.logger.warning(
                    "AI Engine not initialized - will create on first use"
                )

                # Skip voice model checking since we don't need preloaded voice models
                voice_models = [
                    "mattw/spicyboros-7b:q3_K_M",  # Primary worker for voice
                    "dolphin-mistral:latest",  # Fast voice responses
                    "all-minilm:latest",  # Embeddings for voice
                ]

                models_ready = 0
                for model in voice_models:
                    if model in rtx_models:
                        models_ready += 1
                        self.model_preload_status[model] = True
                    else:
                        self.model_preload_status[model] = False

                self.voice_models_ready = (
                    models_ready >= 2
                )  # Need at least 2 core models

                if self.voice_models_ready:
                    self.logger.info(
                        f"  Voice models ready: {models_ready}/{len(voice_models)} models available"
                    )
                else:
                    self.logger.warning(
                        f"WARNING: Voice models not ready: only {models_ready}/{len(voice_models)} available"
                    )

                return self.voice_models_ready

            # Skip voice model checking since we don't need them preloaded
            self.logger.info("Voice models will be loaded on-demand")
            return True  # Allow operation with on-demand loading

        except Exception as e:
            self.logger.error(f"Voice model verification failed: {e}")
            return False

    async def initialize(self) -> bool:
        """Initialize enhanced pipeline with beamforming and confidence scoring"""
        try:
            self.logger.info("Initializing Enhanced Voice Pipeline...")
            self._set_state(EnhancedPipelineState.INITIALIZING)

            # Initialize audio infrastructure with room optimization
            if not await self._initialize_enhanced_audio():
                return False

            # Initialize enhanced wake word detection
            if not await self._initialize_enhanced_wake_word():
                return False

            # Initialize enhanced STT
            if not await self._initialize_enhanced_stt():
                return False

            # Initialize TTS
            if not await self._initialize_enhanced_tts():
                return False

            # Setup enhanced pipeline coordination
            if not await self._setup_enhanced_coordination():
                return False

            # Calibrate beamforming if enabled
            if self.config.kinect_beamforming_enabled and self.kinect_beamformer:
                await self._calibrate_beamforming()

            self.is_initialized = True
            self.stats["service_start_time"] = time.time()
            self.stats["room_optimization_active"] = (
                self.config.kinect_beamforming_enabled
            )

            self.logger.info("Enhanced Voice Pipeline initialized successfully")
            return True

        except Exception as e:
            self.logger.error(f"Enhanced pipeline initialization failed: {e}")
            self._set_state(EnhancedPipelineState.ERROR)
            return False

    async def _initialize_enhanced_audio(self) -> bool:
        """Initialize audio infrastructure with beamforming"""
        try:
            # Create audio infrastructure with config values
            self.audio_infrastructure = create_audio_infrastructure(
                sample_rate=16000,
                channels=1,  # Output will be beamformed to single channel
                chunk_size=4000,  # Match simple system for faster wake word detection
                vad_chunk_size=960,
                buffer_duration=30.0,  # Larger buffer for high-end hardware
            )

            # Initialize Kinect beamforming if enabled
            if self.config.kinect_beamforming_enabled and ENHANCED_FEATURES_AVAILABLE:
                try:
                    # Create beamforming config from room optimization
                    beamforming_config = BeamformingConfig(
                        enabled=True,
                        sample_rate=16000,
                        num_microphones=4,
                        target_direction=self.config.beamforming_config.get(
                            "target_direction", [0.0, 1.0, 0.0]
                        ),
                        null_direction=self.config.beamforming_config.get(
                            "null_direction", [0.0, 0.5, 0.0]
                        ),
                    )

                    self.kinect_beamformer = KinectAudioProcessor(
                        wake_words=self.config.wake_words,
                        beamforming_config=beamforming_config,
                    )

                    self.logger.info("Kinect beamforming processor created")

                except Exception as e:
                    self.logger.warning(
                        f"Kinect beamforming setup failed, continuing without: {e}"
                    )
                    self.kinect_beamformer = None

            self.logger.info("Enhanced audio infrastructure initialized")
            return True

        except Exception as e:
            self.logger.error(f"Enhanced audio initialization failed: {e}")
            return False

    async def _initialize_enhanced_wake_word(self) -> bool:
        """Initialize wake word service with enhanced confidence scoring"""
        try:
            # Create enhanced confidence scorer if available
            if self.config.enhanced_confidence_enabled and ENHANCED_FEATURES_AVAILABLE:
                self.confidence_scorer = EnhancedConfidenceScorer(
                    self.config.wake_words
                )
                self.logger.info("Enhanced confidence scorer initialized")

            # Create wake word service
            self.wake_word_service = SimpleWakeWordIntegration(
                wake_words=self.config.wake_words,
                confidence_threshold=self.config.confidence_threshold,
                on_wake_word_detected=self._on_wake_word_detected,
            )

            # Start wake word service
            if not await self.run_sync(self.wake_word_service.start):
                self.logger.error("Failed to start wake word service")
                return False

            # Register with audio infrastructure
            if not await self.run_sync(
                self.wake_word_service.register_with_audio_infrastructure,
                self.audio_infrastructure,
            ):
                self.logger.warning(
                    "Wake word service audio infrastructure registration failed"
                )

            self.logger.info("Enhanced wake word service initialized")
            return True

        except Exception as e:
            self.logger.error(f"Enhanced wake word initialization failed: {e}")
            return False

    async def _initialize_enhanced_stt(self) -> bool:
        """Initialize STT service with noise filtering"""
        try:
            self.stt_service = SimpleSTTIntegration(
                model_name="large-v3-turbo", cache_enabled=True, vad_enabled=False
            )

            if not self.stt_service.initialize():
                self.logger.error("Failed to initialize STT service")
                return False

            # Register with audio infrastructure
            if not await self.run_sync(
                self.stt_service.register_with_audio_infrastructure,
                self.audio_infrastructure,
            ):
                self.logger.warning(
                    "STT service audio infrastructure registration failed"
                )

            self.logger.info("Enhanced STT service initialized")
            return True

        except Exception as e:
            self.logger.error(f"Enhanced STT initialization failed: {e}")
            return False

    async def _initialize_enhanced_tts(self) -> bool:
        """Initialize TTS service"""
        try:
            speaker_file = self.config.tts_config.get("speaker_file")

            self.tts_service = SimpleStyleTTS2Integration(
                styletts2_path=self.config.tts_config["model_path"],
                speaker_file=speaker_file,
            )

            if not await self.run_sync(self.tts_service.initialize, speaker_file):
                self.logger.warning(
                    "StyleTTS2 initialization failed, will use fallback"
                )

            # Register with audio infrastructure
            if not await self.run_sync(
                self.tts_service.register_with_audio_infrastructure,
                self.audio_infrastructure,
            ):
                self.logger.warning(
                    "TTS service audio infrastructure registration failed"
                )

            self.logger.info("Enhanced TTS service initialized")
            return True

        except Exception as e:
            self.logger.error(f"Enhanced TTS initialization failed: {e}")
            return False

    async def _setup_enhanced_coordination(self) -> bool:
        """Setup coordination between all enhanced components"""
        try:
            # All services are now coordinated through the audio infrastructure
            # and callback-based interaction handling

            # If beamforming is available, integrate it
            if await self.run_sync(
                self.kinect_beamformer.register_with_audio_infrastructure,
                self.audio_infrastructure,
            ):
                self.logger.info(
                    "Kinect beamformer integrated with audio infrastructure"
                )
            else:
                self.logger.warning("Kinect beamformer integration failed")

            return True

        except Exception as e:
            self.logger.error(f"Enhanced coordination setup failed: {e}")
            return False

    async def _calibrate_beamforming(self) -> bool:
        """Calibrate beamforming for room acoustics"""
        try:
            if not self.kinect_beamformer:
                return True

            self.logger.info("Calibrating beamforming for room acoustics...")
            self._set_state(EnhancedPipelineState.CALIBRATING_BEAMFORMING)

            # Start beamforming calibration
            calibration_time = self.config.performance_settings[
                "beamforming_calibration_time"
            ]

            if await self.run_sync(self.kinect_beamformer.start_enhanced_audio_capture):
                # Let it run for calibration period
                await asyncio.sleep(calibration_time)

                # Get calibration results
                stats = await self.run_sync(
                    self.kinect_beamformer.get_enhanced_statistics
                )
                beamforming_stats = stats.get("beamforming", {})

                if (
                    beamforming_stats.get("performance", {}).get("chunks_processed", 0)
                    > 0
                ):
                    self.logger.info("Beamforming calibration completed successfully")
                    self.stats["beamforming_improvements"] += 1
                else:
                    self.logger.warning("Beamforming calibration produced no data")

                return True
            else:
                self.logger.error("Failed to start beamforming for calibration")
                return False

        except Exception as e:
            self.logger.error(f"Beamforming calibration failed: {e}")
            return False

    async def start_pipeline(self) -> bool:
        """Start the enhanced voice pipeline"""
        if not self.is_initialized:
            self.logger.error("Enhanced pipeline not initialized")
            return False

        if self.is_active:
            self.logger.warning("Enhanced pipeline already active")
            return True

        try:
            # Start audio infrastructure (check if already running)
            if not self.audio_infrastructure.is_capturing:
                if not await self.run_sync(self.audio_infrastructure.start_capture):
                    self.logger.error("Failed to start audio infrastructure")
                    return False
            else:
                self.logger.info("Audio infrastructure already running")

            # Start Kinect beamforming if available
            if self.kinect_beamformer:
                if not await self.run_sync(
                    self.kinect_beamformer.start_enhanced_audio_capture
                ):
                    self.logger.warning(
                        "Kinect beamforming failed to start, continuing without"
                    )

            self.is_active = True
            self._set_state(EnhancedPipelineState.LISTENING)

            self.logger.info("Enhanced Voice Pipeline started successfully")
            self.logger.info(
                f"Room optimization: {'ACTIVE' if self.kinect_beamformer else 'DISABLED'}"
            )
            self.logger.info(
                f"Enhanced confidence: {'ENABLED' if self.confidence_scorer else 'DISABLED'}"
            )
            self.logger.info(
                f"TV filtering: {'ENABLED' if self.config.tv_dialogue_filtering_enabled else 'DISABLED'}"
            )

            return True

        except Exception as e:
            self.logger.error(f"Failed to start enhanced pipeline: {e}")
            self._set_state(EnhancedPipelineState.ERROR)
            return False

    async def stop_pipeline(self):
        """Stop the enhanced voice pipeline"""
        if not self.is_active:
            return

        try:
            self._set_state(EnhancedPipelineState.SHUTDOWN)

            # Stop TTS if playing
            if self.is_speaking and self.tts_service:
                # TTS stopping would be handled here
                pass

            # Stop all voice services
            if self.wake_word_service:
                self.wake_word_service.stop()
                if self.wake_word_service.is_using_audio_infrastructure():
                    self.wake_word_service.unregister_from_audio_infrastructure()

            if self.stt_service:
                if self.stt_service.is_using_audio_infrastructure():
                    self.stt_service.unregister_from_audio_infrastructure()
                self.stt_service.shutdown()

            if self.tts_service:
                if self.tts_service.is_using_audio_infrastructure():
                    self.tts_service.unregister_from_audio_infrastructure()
                self.tts_service.shutdown()

            # Stop Kinect beamforming
            if self.kinect_beamformer:
                self.kinect_beamformer.shutdown()

            # Stop audio infrastructure
            if self.audio_infrastructure:
                self.audio_infrastructure.stop_capture()
                self.audio_infrastructure.shutdown()

            self.is_active = False
            self._set_state(EnhancedPipelineState.STOPPED)

            self.logger.info("Enhanced Voice Pipeline stopped")

        except Exception as e:
            self.logger.error(f"Error stopping enhanced pipeline: {e}")

    def _set_state(self, new_state: EnhancedPipelineState):
        """Set pipeline state with thread safety"""
        with self.state_lock:
            if self.state != new_state:
                old_state = self.state
                self.state = new_state

                self.logger.debug(
                    f"Pipeline state: {old_state.value} → {new_state.value}"
                )

                # Record stage timing
                if (
                    hasattr(self.current_interaction, "stage_times")
                    and self.current_interaction.get("start_time", 0) > 0
                ):
                    stage_key = f"to_{new_state.value}"
                    self.current_interaction["stage_times"][stage_key] = time.time()

                # Notify state change callback
                if self.on_state_change:
                    try:
                        self.on_state_change(old_state, new_state)
                    except Exception as e:
                        self.logger.error(f"State change callback error: {e}")

    def _on_wake_word_detected(self, wake_word: str):
        """Handle wake word detection"""
        try:
            self.logger.info(f"Wake word detected: '{wake_word}' - CALLBACK TRIGGERED")
            self._set_state(EnhancedPipelineState.WAKE_WORD_DETECTED)

            # Start new interaction
            self._start_new_interaction(wake_word)

            # Begin STT recording (schedule from thread-safe context)
            self.logger.info("Scheduling STT recording task...")

            # Schedule the async recording task properly
            try:
                loop = self.event_loop
                if loop.is_running():
                    # Schedule the async method to run on the main event loop
                    self.logger.info("Submitting STT recording task to event loop...")
                    future = asyncio.run_coroutine_threadsafe(self._start_stt_recording(), loop)
                    self.logger.info("STT recording task submitted successfully")
                else:
                    self.logger.error(
                        "Event loop not running - cannot schedule STT recording"
                    )
            except RuntimeError as e:
                self.logger.error(f"No event loop available: {e}")
                # Fallback: try to create a new event loop if needed
                try:
                    self.event_loop.create_task(self._start_stt_recording())
                except Exception as fallback_e:
                    self.logger.error(f"Fallback also failed: {fallback_e}")

        except Exception as e:
            self.logger.error(f"Error handling wake word detection: {e}")
            traceback.print_exc()

    def _start_new_interaction(self, wake_word: str):
        """Start tracking a new enhanced interaction"""
        self.current_interaction = {
            "start_time": time.time(),
            "wake_word": wake_word,
            "user_command": "",
            "ai_response": "",
            "stage_times": {"start": time.time()},
            "confidence_data": {},
            "beamforming_data": {},
        }

        # Get current beamforming stats if available
        if self.kinect_beamformer:
            try:
                stats = self.kinect_beamformer.get_enhanced_statistics()
                self.current_interaction["beamforming_data"] = stats.get(
                    "beamforming", {}
                )
            except Exception as e:
                self.logger.warning(f"Could not get beamforming stats: {e}")

        self.logger.debug("Started new enhanced voice interaction")

    async def _start_stt_recording(self):
        """Start STT recording for user command"""
        try:
            self.logger.info("_start_stt_recording() method called - executing now")
            if self.is_recording:
                self.logger.info("Recording already in progress, skipping duplicate")
                return

            self.is_recording = True
            self.logger.info("STT recording started - playing immediate notification")
            self._set_state(EnhancedPipelineState.RECORDING_COMMAND)

            # Play notification sound FIRST - indicate we heard the wake word
            self.logger.info("Playing notification sound - wake word acknowledged")
            self._play_notification()

            # Start STT recording mode after notification
            self.logger.info("Starting STT recording mode...")
            self.stt_service.start_recording_mode()
            self.logger.info("STT recording mode active - ready for user input")

            # Record for up to 6 seconds or until silence
            recording_timeout = 6.0
            silence_timeout = 2.0

            self.logger.info(f"Recording for {recording_timeout} seconds...")
            await asyncio.sleep(recording_timeout)  # Simplified for now

            # Stop recording and get audio
            self.logger.info("Stopping recording and getting audio...")
            self.is_recording = False  # Reset recording flag
            recorded_audio = self.stt_service.stop_recording_mode()

            if recorded_audio is not None:
                self.logger.info("Audio recorded, processing with STT...")
                await self._process_stt(recorded_audio)
            else:
                self.logger.warning("No audio recorded")
                await self._reset_to_listening_state()

        except Exception as e:
            self.logger.error(f"STT recording error: {e}")
            self.is_recording = False
            self._reset_to_listening_state()

    def _start_stt_recording_sync(self):
        """Synchronous version of STT recording for thread-safe calling"""
        try:
            if self.is_recording:
                self.logger.info("Recording already in progress, skipping duplicate")
                return
            self.is_recording = True
            self.logger.info("STT recording method called (sync) - starting recording")
            self._set_state(EnhancedPipelineState.RECORDING_COMMAND)

            # Start STT recording mode
            self.logger.info("Starting STT recording mode...")
            self.stt_service.start_recording_mode()

            # Play notification sound - NOW the system is ready for user input
            self.logger.info("Playing notification sound - ready for user input")
            self._play_notification()

            # For sync version, we'll use a simpler approach
            self.logger.info("Recording started - user has 6 seconds to speak...")

            # Start a timer to handle recording completion
            def complete_recording():
                try:
                    self.logger.info("Recording timeout reached, stopping...")
                    recorded_audio = self.stt_service.stop_recording_mode()
                    self.is_recording = False  # Reset recording flag

                    if recorded_audio is not None:
                        self.logger.info("Audio recorded, processing with STT...")

                        # Process the audio with STT (synchronously)
                        try:
                            result = self.stt_service.transcribe_audio(
                                recorded_audio, "voice_command"
                            )
                            if result and result.get("success"):
                                transcription = result.get("transcription", "").strip()
                                confidence = result.get("quality_metrics", {}).get(
                                    "avg_confidence", 0.0
                                )
                                self.logger.info(
                                    f"STT Result: '{transcription}' (confidence: {confidence:.2f})"
                                )

                                if transcription:
                                    self.logger.info(
                                        f"Command recognized: {transcription}"
                                    )
                                    # Send to AI engine for processing (async in thread)
                                    try:
                                        self.logger.info(
                                            f"AI engine status: {self.ai_engine is not None}"
                                        )
                                        if not self.ai_engine:
                                            self.logger.warning(
                                                "AI engine not available - attempting to create one"
                                            )
                                            # Try to create AI engine on demand
                                            try:
                                                from src.services.ai.ai_engine import (
                                                    create_ai_engine,
                                                )

                                                def create_ai():
                                                    loop = asyncio.new_event_loop()
                                                    asyncio.set_event_loop(loop)
                                                    try:
                                                        ai_engine = (
                                                            loop.run_until_complete(
                                                                create_ai_engine()
                                                            )
                                                        )
                                                        self.ai_engine = ai_engine
                                                        self.logger.info(
                                                            "AI engine created on demand"
                                                        )
                                                        return True
                                                    except Exception as e:
                                                        self.logger.error(
                                                            f"Failed to create AI engine on demand: {e}"
                                                        )
                                                        return False
                                                    finally:
                                                        loop.close()

                                                if create_ai():
                                                    self.logger.info(
                                                        "Using on-demand AI engine"
                                                    )
                                                else:
                                                    self.logger.error(
                                                        "Could not create AI engine - no AI processing available"
                                                    )
                                                    return
                                            except Exception as e:
                                                self.logger.error(
                                                    f"Error creating AI engine on demand: {e}"
                                                )
                                                return

                                        if self.ai_engine:
                                            self.logger.info(
                                                "Processing command through agents first..."
                                            )
                                            # Try agent registry first, fall back to AI engine

                                            def run_command_processing():
                                                # Try agents first, then AI engine as fallback
                                                try:
                                                    # First try the supervisor (which routes to agents/tools)
                                                    supervisor_response = self._try_supervisor_processing_sync(
                                                        transcription
                                                    )

                                                    if supervisor_response:
                                                        self.logger.info(
                                                            f"Supervisor handled command: {supervisor_response}"
                                                        )
                                                        ai_response = (
                                                            supervisor_response
                                                        )
                                                    else:
                                                        # Fall back to direct AI engine
                                                        self.logger.info(
                                                            "Supervisor failed, trying direct AI engine..."
                                                        )
                                                        ai_response = self._process_ai_command_sync(
                                                            transcription
                                                        )

                                                    if ai_response:
                                                        self.logger.info(
                                                            f"AI Response: {ai_response}"
                                                        )

                                                        # Store the full response for potential continuation
                                                        self.last_ai_response = (
                                                            ai_response
                                                        )

                                                        # Play TTS response
                                                        self.logger.info(
                                                            "Generating TTS response..."
                                                        )

                                                        # Pause wake word detection during TTS
                                                        if (
                                                            self.wake_word_service
                                                            and hasattr(
                                                                self.wake_word_service,
                                                                "pause_for_tts",
                                                            )
                                                        ):
                                                            self.wake_word_service.pause_for_tts()
                                                            self.logger.debug(
                                                                "Wake word detection paused for TTS"
                                                            )

                                                        try:
                                                            if self.tts_service:
                                                                audio_bytes = self.tts_service.synthesize_speech(
                                                                    ai_response
                                                                )
                                                                if audio_bytes:
                                                                    self.logger.info(
                                                                        "TTS audio generated successfully"
                                                                    )
                                                                    # Play through audio infrastructure if available
                                                                    if (
                                                                        self.tts_service.is_using_audio_infrastructure()
                                                                    ):
                                                                        success = self.tts_service.synthesize_and_play_through_infrastructure(
                                                                            ai_response
                                                                        )
                                                                        if success:
                                                                            self.logger.info(
                                                                                "TTS playback completed through audio infrastructure"
                                                                            )
                                                                        else:
                                                                            self.logger.warning(
                                                                                "TTS playback failed through audio infrastructure"
                                                                            )

                                                                        # Reset to listening state after TTS completion
                                                                        self._reset_to_listening_state()
                                                                    else:
                                                                        # Direct playback fallback
                                                                        self.logger.info(
                                                                            "Playing TTS audio directly..."
                                                                        )
                                                                        success = self.tts_service._play_audio_bytes(
                                                                            audio_bytes
                                                                        )
                                                                        if success:
                                                                            self.logger.info(
                                                                                "TTS playback completed"
                                                                            )
                                                                        else:
                                                                            self.logger.warning(
                                                                                "TTS direct playback failed"
                                                                            )

                                                                        # Reset to listening state after TTS completion
                                                                        self._reset_to_listening_state()
                                                                else:
                                                                    self.logger.error(
                                                                        "TTS audio generation failed"
                                                                    )
                                                                    self._reset_to_listening_state()
                                                            else:
                                                                self.logger.warning(
                                                                    "TTS service not available"
                                                                )
                                                                self._reset_to_listening_state()
                                                        except Exception as tts_e:
                                                            self.logger.error(
                                                                f"TTS processing error: {tts_e}"
                                                            )
                                                            self._reset_to_listening_state()
                                                    else:
                                                        self.logger.warning(
                                                            "No AI response received"
                                                        )
                                                        self._reset_to_listening_state()
                                                except Exception as e:
                                                    self.logger.error(
                                                        f"AI processing thread error: {e}"
                                                    )
                                                    self._reset_to_listening_state()

                                            # Start command processing in background thread
                                            command_thread = threading.Thread(
                                                target=run_command_processing,
                                                daemon=True,
                                            )
                                            command_thread.start()
                                        else:
                                            self.logger.warning(
                                                "AI engine not available"
                                            )
                                    except Exception as ai_error:
                                        self.logger.error(
                                            f"AI processing error: {ai_error}"
                                        )
                                else:
                                    self.logger.info("No transcription produced")
                            else:
                                error = (
                                    result.get("error", "Unknown error")
                                    if result
                                    else "STT failed"
                                )
                                self.logger.error(f"STT processing failed: {error}")
                        except Exception as e:
                            self.logger.error(f"STT processing error: {e}")
                    else:
                        self.logger.warning("No audio recorded")

                    # Return to listening state
                    self._set_state(EnhancedPipelineState.LISTENING)

                except Exception as e:
                    self.logger.error(f"Recording completion error: {e}")

            # Start the completion timer in a separate thread
            timer_thread = threading.Thread(target=complete_recording, daemon=True)
            timer_thread.start()

        except Exception as e:
            self.logger.error(f"Sync STT recording error: {e}")
            self._set_state(EnhancedPipelineState.LISTENING)

    async def _process_ai_command(self, command: str) -> str:
        """Process command with AI engine - SIMPLIFIED"""
        try:
            # Ensure AI Engine exists
            if not self.ai_engine:
                self.logger.info("Creating AI engine on demand...")
                from src.services.ai.ai_engine import create_ai_engine

                self.ai_engine = await create_ai_engine()

            if not self.ai_engine:
                return "I'm sorry, the AI system is not available right now."

            # Use supervisor routing directly (bypass AI Engine's flawed process_query)
            try:
                result = await self.ai_engine.supervisor.run(command, timeout=30.0)

                if result and "messages" in result and result["messages"]:
                    # Extract response from supervisor result structure
                    last_message = result["messages"][-1]
                    response_text = (
                        last_message.content
                        if hasattr(last_message, "content")
                        else str(last_message)
                    )
                    return response_text
                elif result and "response" in result:
                    return result["response"]
                else:
                    return "I didn't get a response from the AI system."

            except asyncio.TimeoutError:
                return "The request took too long to process. Please try again."
            except Exception as e:
                self.logger.error(f"Supervisor processing error: {e}")
                return "I encountered an error processing your request."

        except Exception as e:
            self.logger.error(f"AI command processing error: {e}")
            return "I'm sorry, I couldn't process that request."

    def _try_supervisor_processing_sync(self, command: str) -> str:
        """Process command through supervisor (with fast-path optimization)"""
        try:
            # FAST PATH: Check for common lighting commands first (avoid 6s delay)
            fast_response = self._try_fast_path_routing(command)
            if fast_response:
                self.logger.info("Fast-path handled command")
                return fast_response

            if not self.ai_engine or not self.ai_engine.supervisor:
                self.logger.warning("Supervisor not available")
                return None

            # SLOW PATH: Full supervisor routing for complex commands
            self.logger.info("Using full supervisor routing...")

            # Create async context for supervisor processing
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

            try:
                # Use supervisor.run() which has agent/tool routing logic (NOT ai_engine.process_query)
                self.logger.info(
                    "Routing command through supervisor for agent/tool decision..."
                )
                result = loop.run_until_complete(
                    self.ai_engine.supervisor.run(command, timeout=30.0)
                )

                if result:
                    # Extract response from supervisor result structure
                    if "response" in result:
                        response_text = result["response"]
                    elif "messages" in result and result["messages"]:
                        # Extract from AI message
                        last_message = result["messages"][-1]
                        response_text = (
                            last_message.content
                            if hasattr(last_message, "content")
                            else str(last_message)
                        )
                    else:
                        response_text = str(result)

                    self.logger.info(
                        f"Supervisor processed command: {response_text[:100]}..."
                    )
                    return response_text
                else:
                    self.logger.warning("Supervisor returned no response")
                    return None

            finally:
                loop.close()

        except Exception as e:
            self.logger.error(f"Supervisor processing error: {e}")
            return None

    def _try_fast_path_routing(self, command: str) -> str:
        """Fast-path routing for common commands (avoid supervisor delay)"""
        try:
            command_lower = command.lower()

            # Common lighting patterns
            lighting_patterns = [
                ("turn on", "lights", "on"),
                ("turn off", "lights", "off"),
                ("dim", "lights", "dim"),
                ("brighten", "lights", "brighten"),
                ("lights on", "lights", "on"),
                ("lights off", "lights", "off"),
            ]

            for trigger, device_type, action in lighting_patterns:
                if trigger in command_lower and (
                    "light" in command_lower or device_type in command_lower
                ):
                    # Extract room if possible
                    room = "living room"  # Default
                    if "living room" in command_lower:
                        room = "living room"
                    elif "bedroom" in command_lower:
                        room = "bedroom"
                    elif "kitchen" in command_lower:
                        room = "kitchen"
                    elif "stairs" in command_lower:
                        room = "stairs"

                    # Execute directly through LangGraph agent
                    return self._execute_fast_lighting_command(action, room)

            # Common media patterns
            media_patterns = [
                ("play", "media", "play"),
                ("pause", "media", "pause"),
                ("stop", "media", "stop"),
                ("resume", "media", "resume"),
                ("search for", "media", "search"),
                ("find movie", "media", "search"),
                ("play movie", "media", "play"),
                ("what movies", "media", "browse"),
            ]

            for trigger, device_type, action in media_patterns:
                if trigger in command_lower:
                    # Execute directly through media LangGraph agent
                    return self._execute_fast_media_command(action, command)

            # No fast-path match
            return None

        except Exception as e:
            self.logger.error(f"Fast-path routing error: {e}")
            return None

    def _execute_fast_lighting_command(self, action: str, room: str) -> str:
        """Execute lighting command directly through LangGraph agent"""
        try:
            from ...agents.registry.agent_registry import agent_registry

            # Build lighting command
            command = (
                f"turn {action} {room} lights"
                if action in ["on", "off"]
                else f"{action} {room} lights"
            )

            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

            try:
                # Initialize agent registry if needed
                if not hasattr(agent_registry, "agents") or not agent_registry.agents:
                    loop.run_until_complete(agent_registry.initialize())

                # Get LangGraph agent directly
                langgraph_agent = agent_registry.get_agent("smart_home_langgraph")
                if langgraph_agent:
                    self.logger.info(
                        f"Fast-path: routing '{command}' to LangGraph agent"
                    )
                    result = loop.run_until_complete(
                        langgraph_agent.execute_intent(
                            command, {"source": "voice_fast_path", "room": room}
                        )
                    )

                    if result and result.success:
                        return result.message
                    elif result:
                        return result.message  # Return message even if not successful

                return None

            finally:
                loop.close()

        except Exception as e:
            self.logger.error(f"Fast lighting command execution error: {e}")
            return None

    def _execute_fast_media_command(self, action: str, command: str) -> str:
        """Execute media command directly through media LangGraph agent"""
        try:
            from ...agents.registry.agent_registry import agent_registry

            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

            try:
                # Initialize agent registry if needed
                if not hasattr(agent_registry, "agents") or not agent_registry.agents:
                    loop.run_until_complete(agent_registry.initialize())

                # Get media LangGraph agent directly
                media_agent = agent_registry.get_agent("media_langgraph")
                if media_agent:
                    self.logger.info(f"Fast-path: routing '{command}' to media agent")
                    result = loop.run_until_complete(
                        media_agent.run(
                            command, {"source": "voice_fast_path", "action": action}
                        )
                    )

                    if result:
                        return result

                return None

            finally:
                loop.close()

        except Exception as e:
            self.logger.error(f"Fast media command execution error: {e}")
            return None

    def _process_ai_command_sync(self, command: str) -> str:
        """Process command with AI engine (synchronous version for faster processing)"""
        try:
            if not self.ai_engine:
                return None

            # Check for continuation request
            if command.lower().strip() in [
                "continue",
                "go on",
                "keep going",
                "more",
                "finish",
            ]:
                if self.pending_continuation and self.last_query:
                    self.logger.info("Processing continuation request...")
                    return self._get_continuation_response()
                else:
                    return "I don't have anything to continue. Please ask me a new question."

            # Store query for potential continuation
            self.last_query = command
            self.pending_continuation = False

            # Direct synchronous call to supervisor (bypass AI engine's flawed process_query)
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                result = loop.run_until_complete(
                    self.ai_engine.supervisor.run(command, timeout=30.0)
                )
                
                # Convert supervisor result to expected format
                if result and "messages" in result and result["messages"]:
                    last_message = result["messages"][-1]
                    response_content = (
                        last_message.content
                        if hasattr(last_message, "content")
                        else str(last_message)
                    )
                    # Create AIResponse-like object
                    response = type('AIResponse', (), {
                        'content': response_content,
                        'confidence': 0.95,  # High confidence for tool execution
                        'metadata': {'is_truncated': False}
                    })()
                else:
                    return None

                if response and response.confidence > 0:
                    response_text = response.content.strip()

                    # Check if response was truncated
                    is_truncated = response.metadata.get("is_truncated", False)
                    if is_truncated:
                        self.pending_continuation = True
                        response_text += (
                            " Would you like me to continue? Just say 'continue'."
                        )
                        self.logger.info(
                            "Response was truncated - offering continuation"
                        )

                    return response_text
                else:
                    error_msg = (
                        response.metadata.get("error", "Unknown error")
                        if response
                        else "No response"
                    )
                    self.logger.error(f"AI processing failed: {error_msg}")
                    return None
            finally:
                loop.close()

        except Exception as e:
            self.logger.error(f"AI command processing error: {e}")
            return None

    def _get_continuation_response(self) -> str:
        """Get continuation of previous response"""
        try:
            if not self.ai_engine or not self.last_query:
                return None

            continuation_prompt = f"Please continue your previous response to: {self.last_query}. Pick up where you left off and complete the response."

            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                result = loop.run_until_complete(
                    self.ai_engine.supervisor.run(continuation_prompt, timeout=15.0)
                )
                
                # Convert supervisor result to expected format
                if result and "messages" in result and result["messages"]:
                    last_message = result["messages"][-1]
                    response_content = (
                        last_message.content
                        if hasattr(last_message, "content")
                        else str(last_message)
                    )
                    # Create AIResponse-like object
                    response = type('AIResponse', (), {
                        'content': response_content,
                        'confidence': 0.95,
                        'metadata': {'is_truncated': False}
                    })()
                else:
                    response = None

                if response and response.confidence > 0:
                    self.pending_continuation = False  # Clear continuation state
                    return response.content.strip()
                else:
                    return "I'm sorry, I couldn't continue the previous response."
            finally:
                loop.close()

        except Exception as e:
            self.logger.error(f"Continuation processing error: {e}")
            return "I'm sorry, I encountered an error while continuing."

    def _reset_to_listening_state(self):
        """Reset system to listening state after completing interaction"""
        try:
            self.logger.info("Resetting to listening state - ready for next wake word")

            # Reset state flags
            self.is_recording = False
            self.is_speaking = False

            # Return to listening state
            self._set_state(EnhancedPipelineState.LISTENING)

            # Re-enable wake word detection properly
            if self.wake_word_service:
                if hasattr(self.wake_word_service, "resume_after_tts"):
                    self.wake_word_service.resume_after_tts()
                    self.logger.info("Wake word detection resumed after TTS")
                if hasattr(self.wake_word_service, "resume_after_stt"):
                    self.wake_word_service.resume_after_stt()
                    self.logger.info("Wake word detection resumed after STT")

                # Ensure the service is in proper listening state
                if hasattr(self.wake_word_service, "start_detection"):
                    if not self.wake_word_service.running:
                        self.wake_word_service.start_detection()
                        self.logger.info("Wake word detection restarted")

        except Exception as e:
            self.logger.error(f"Error resetting to listening state: {e}")

    async def _process_stt(self, audio_data):
        """Process STT with enhanced confidence (pauses wakeword during STT)."""
        # Pause wakeword while we run STT to avoid cross-talk / echo triggers
        try:
            if self.wake_word_service and hasattr(
                self.wake_word_service, "pause_for_stt"
            ):
                self.wake_word_service.pause_for_stt()
        except Exception as e:
            self.logger.warning(f"Could not pause wakeword for STT: {e}")

        try:
            self._set_state(EnhancedPipelineState.PROCESSING_STT)

            # Transcribe using enhanced STT
            result = self.stt_service.transcribe_audio(audio_data, "voice_command")

            if not result.get("success", False):
                await self._handle_interaction_error("STT transcription failed")
                return

            transcription = result.get("transcription", "").strip()
            if not transcription:
                await self._handle_interaction_error("No speech detected")
                return

            # Apply TV dialogue filtering if enabled
            if self.config.tv_dialogue_filtering_enabled and self.confidence_scorer:
                enhanced_metrics = self.confidence_scorer.calculate_enhanced_confidence(
                    text=transcription,
                    detected_wake_word=self.current_interaction["wake_word"],
                    vosk_confidence=result.get("confidence_score", 0.0),
                    audio_rms=result.get("quality_metrics", {}).get(
                        "average_logprob", 0.5
                    ),
                    is_partial=False,
                    system_state="listening",
                )

                # Store confidence data
                self.current_interaction["confidence_data"] = {
                    "enhanced_confidence": enhanced_metrics.combined_confidence,
                    "confidence_source": enhanced_metrics.confidence_source,
                    "tv_dialogue_detected": enhanced_metrics.linguistic_confidence
                    < 0.3,
                }

                # Filter out TV dialogue
                if enhanced_metrics.combined_confidence < 0.4:
                    self.stats["tv_filtered_attempts"] += 1
                    self.logger.info(
                        f"Filtered potential TV dialogue: '{transcription}' "
                        f"(conf: {enhanced_metrics.combined_confidence:.2f})"
                    )
                    # Return to listening instead of error
                    self._set_state(EnhancedPipelineState.LISTENING)
                    return

            # Update interaction
            self.current_interaction["user_command"] = transcription
            self.current_interaction["stage_times"]["stt_complete"] = time.time()

            self.logger.info(f"Processing enhanced AI command: '{transcription}'")

            # Process with AI
            await self._process_with_ai(transcription)

        except Exception as e:
            self.logger.error(f"Enhanced STT processing error: {e}")
            await self._handle_interaction_error(f"STT processing failed: {e}")

        finally:
            # Resume wakeword after STT completes (TTS will pause again below)
            try:
                if self.wake_word_service and hasattr(
                    self.wake_word_service, "resume_after_stt"
                ):
                    self.wake_word_service.resume_after_stt()
            except Exception as e:
                self.logger.warning(f"Could not resume wakeword after STT: {e}")

    async def _process_with_ai(self, user_command: str):
        """Process command with AI Engine"""
        try:
            self._set_state(EnhancedPipelineState.PROCESSING_AI)
            ai_start_time = time.time()

            # Ensure AI Engine is available
            if not self.ai_engine:
                self.logger.info("AI Engine not initialized - creating on demand...")
                self.ai_engine = await create_ai_engine()

            # Process with supervisor directly (bypass AI Engine's flawed process_query)
            supervisor_result = await self.ai_engine.supervisor.run(
                user_command, timeout=30.0  # Use fixed timeout instead of config
            )

            # Convert supervisor result to expected format
            if supervisor_result and "messages" in supervisor_result and supervisor_result["messages"]:
                last_message = supervisor_result["messages"][-1]
                response_content = (
                    last_message.content
                    if hasattr(last_message, "content")
                    else str(last_message)
                )
                processing_time = supervisor_result.get("total_processing_time", time.time() - ai_start_time)
                
                ai_result = {
                    "response": response_content,
                    "processing_time": processing_time,
                    "confidence": 0.95,  # High confidence for tool execution
                    "source": "supervisor",
                }
            else:
                ai_result = {
                    "response": "I couldn't process that request.",
                    "processing_time": time.time() - ai_start_time,
                    "confidence": 0.0,
                    "source": "error",
                }

            ai_processing_time = time.time() - ai_start_time
            self.current_interaction["stage_times"]["ai_complete"] = time.time()

            # Extract AI response
            ai_response = self._extract_ai_response(ai_result)
            if not ai_response:
                await self._handle_interaction_error("No AI response generated")
                return

            self.current_interaction["ai_response"] = ai_response
            # Clean AI response for logging (remove problematic Unicode characters)
            clean_response = ai_response[:100].encode('ascii', 'replace').decode('ascii')
            self.logger.info(
                f"AI response ready ({ai_processing_time:.2f}s): {clean_response}..."
            )

            # Generate TTS
            await self._generate_and_play_tts(ai_response)

        except Exception as e:
            self.logger.error(f"Enhanced AI processing error: {e}")
            await self._handle_interaction_error(f"AI processing failed: {e}")

    def _extract_ai_response(self, ai_result: Dict[str, Any]) -> str:
        """Extract response text from AI result"""
        try:
            if isinstance(ai_result, dict):
                for key in ["response", "content", "text", "output"]:
                    if key in ai_result and ai_result[key]:
                        return str(ai_result[key])

            return "I understand your request."

        except Exception as e:
            self.logger.error(f"Error extracting AI response: {e}")
            return "I had trouble processing that request."

    async def _generate_and_play_tts(self, response_text: str):
        """Generate and play TTS response (avoids double-synth and pauses wake word during TTS)"""
        try:
            self._set_state(EnhancedPipelineState.GENERATING_TTS)
            tts_start_time = time.time()

            audio_bytes = None
            using_infra = False

            # If the TTS service is wired to audio infrastructure, let it handle playback.
            try:
                using_infra = bool(
                    getattr(
                        self.tts_service, "is_using_audio_infrastructure", lambda: False
                    )()
                )
            except Exception:
                using_infra = False

            if not using_infra:
                # Synthesize now; we'll play the bytes directly
                audio_bytes = self.tts_service.synthesize_speech(response_text)

            if audio_bytes is None and not using_infra:
                # Could not synthesize; use fallback
                await self._play_fallback_tts(response_text)
                return

            self.current_interaction["stage_times"]["tts_generated"] = time.time()

            # Play (handles pause/resume around TTS)
            await self._play_tts_audio(audio_bytes if not using_infra else None)

        except Exception as e:
            self.logger.error(f"Enhanced TTS generation error: {e}")
            await self._play_fallback_tts(response_text)

    async def _play_tts_audio(self, audio_bytes: bytes):
        """Play TTS audio; handles infra/non-infra paths and wake-word pause/resume."""
        try:
            self._set_state(EnhancedPipelineState.SPEAKING)
            self.is_speaking = True

            # Pause wake word explicitly for TTS playback (prevents self-triggering)
            try:
                if self.wake_word_service and hasattr(
                    self.wake_word_service, "pause_for_tts"
                ):
                    self.wake_word_service.pause_for_tts()
            except Exception as e:
                self.logger.warning(f"Could not pause wake word for TTS: {e}")

            # Use audio infrastructure if available
            using_infra = False
            try:
                using_infra = bool(
                    getattr(
                        self.tts_service, "is_using_audio_infrastructure", lambda: False
                    )()
                )
            except Exception:
                using_infra = False

            if using_infra:
                # Let infra synth/play using the text (no double-synth).
                text = self.current_interaction.get("ai_response", "")
                try:
                    result = (
                        self.tts_service.synthesize_and_play_through_infrastructure(
                            text
                        )
                    )
                except TypeError:
                    # Older API may not accept args; just call it
                    result = (
                        self.tts_service.synthesize_and_play_through_infrastructure()
                    )

                # Try to sleep for playback duration if provided; else estimate
                duration_s = None
                if isinstance(result, (tuple, list)) and len(result) >= 2:
                    # (success, duration_secs)
                    duration_s = result[1]
                    result = bool(result[0])
                success = bool(result)

                if success:
                    if not isinstance(duration_s, (int, float)) or duration_s <= 0:
                        duration_s = self._estimate_tts_duration(
                            self.current_interaction.get("ai_response", "")
                        )
                    await asyncio.sleep(duration_s)
                else:
                    # Fallback to local if infra fails
                    await self._play_fallback_tts(
                        self.current_interaction.get("ai_response", "")
                    )
                    return
            else:
                # Direct playback path using bytes we synthesized earlier
                success = self.tts_service._play_audio_bytes(audio_bytes)
                if not success:
                    await self._play_fallback_tts(
                        self.current_interaction.get("ai_response", "")
                    )
                    return

            # Resume wake word after TTS
            try:
                if self.wake_word_service and hasattr(
                    self.wake_word_service, "resume_after_tts"
                ):
                    self.wake_word_service.resume_after_tts()
                if self.wake_word_service and hasattr(
                    self.wake_word_service, "resume_after_stt"
                ):
                    # If STT was paused before AI, resume here as well
                    self.wake_word_service.resume_after_stt()
            except Exception as e:
                self.logger.warning(f"Could not resume wake word after TTS: {e}")

            await self._complete_interaction()

        except Exception as e:
            self.logger.error(f"Enhanced TTS playback error: {e}")
            await self._handle_interaction_error(f"TTS playback failed: {e}")
        finally:
            self.is_speaking = False

    async def _play_fallback_tts(self, text: str):
        """Play TTS using fallback pyttsx3"""
        try:
            import pyttsx3

            self._set_state(EnhancedPipelineState.SPEAKING)
            self.is_speaking = True

            def run_tts():
                try:
                    engine = pyttsx3.init()
                    engine.setProperty("rate", 150)
                    engine.setProperty("volume", 0.8)
                    engine.say(text)
                    engine.runAndWait()
                except Exception as e:
                    self.logger.error(f"Fallback TTS error: {e}")

            await self.event_loop.run_in_executor(None, run_tts)
            await self._complete_interaction()

        except Exception as e:
            self.logger.error(f"Fallback TTS error: {e}")
            await self._handle_interaction_error(f"TTS failed: {e}")
        finally:
            self.is_speaking = False

    async def _complete_interaction(self):
        """Complete the enhanced interaction"""
        try:
            total_time = time.time() - self.current_interaction["start_time"]
            self.current_interaction["stage_times"]["complete"] = time.time()

            # Calculate breakdown times
            stages = self.current_interaction["stage_times"]
            breakdown_times = {}

            if "start" in stages and "stt_complete" in stages:
                breakdown_times["wake_word_to_stt"] = (
                    stages["stt_complete"] - stages["start"]
                )
            if "stt_complete" in stages and "ai_complete" in stages:
                breakdown_times["ai_processing"] = (
                    stages["ai_complete"] - stages["stt_complete"]
                )
            if "ai_complete" in stages and "tts_generated" in stages:
                breakdown_times["tts_generation"] = (
                    stages["tts_generated"] - stages["ai_complete"]
                )
            if "tts_generated" in stages and "complete" in stages:
                breakdown_times["tts_playback"] = (
                    stages["complete"] - stages["tts_generated"]
                )

            # Calculate audio quality score
            audio_quality_score = 0.5  # Default
            if self.current_interaction["confidence_data"]:
                audio_quality_score = self.current_interaction["confidence_data"].get(
                    "enhanced_confidence", 0.5
                )

            # Create enhanced result
            result = EnhancedInteractionResult(
                success=True,
                wake_word=self.current_interaction["wake_word"],
                user_command=self.current_interaction["user_command"],
                ai_response=self.current_interaction["ai_response"],
                total_time=total_time,
                breakdown_times=breakdown_times,
                confidence_metrics=self.current_interaction["confidence_data"],
                beamforming_metrics=self.current_interaction["beamforming_data"],
                tv_filtering_applied=self.config.tv_dialogue_filtering_enabled,
                audio_quality_score=audio_quality_score,
            )

            # Update enhanced statistics
            self._update_enhanced_stats(result)

            self.logger.info(
                f"Enhanced voice interaction completed ({total_time:.2f}s)"
            )
            self.logger.info(
                f"  Quality score: {audio_quality_score:.2f}, Beamforming: {'ACTIVE' if self.kinect_beamformer else 'N/A'}"
            )

            # Notify callback
            if self.on_interaction_complete:
                try:
                    self.on_interaction_complete(result)
                except Exception as e:
                    self.logger.error(f"Interaction complete callback error: {e}")

            # Return to listening
            self._set_state(EnhancedPipelineState.LISTENING)

        except Exception as e:
            self.logger.error(f"Error completing enhanced interaction: {e}")

    async def _handle_interaction_error(self, error_message: str):
        """Handle enhanced interaction error"""
        try:
            total_time = time.time() - self.current_interaction.get(
                "start_time", time.time()
            )

            result = EnhancedInteractionResult(
                success=False,
                wake_word=self.current_interaction.get("wake_word", ""),
                user_command=self.current_interaction.get("user_command", ""),
                ai_response="",
                total_time=total_time,
                breakdown_times={},
                confidence_metrics=self.current_interaction.get("confidence_data", {}),
                beamforming_metrics=self.current_interaction.get(
                    "beamforming_data", {}
                ),
                tv_filtering_applied=self.config.tv_dialogue_filtering_enabled,
                audio_quality_score=0.0,
                error_message=error_message,
            )

            self.stats["failed_interactions"] += 1
            self.logger.error(f"Enhanced voice interaction failed: {error_message}")

            # Notify callback
            if self.on_interaction_complete:
                try:
                    self.on_interaction_complete(result)
                except Exception as e:
                    self.logger.error(f"Error callback error: {e}")

            # Return to listening
            self._set_state(EnhancedPipelineState.LISTENING)

        except Exception as e:
            self.logger.error(f"Error handling enhanced interaction error: {e}")

    def _update_enhanced_stats(self, result: EnhancedInteractionResult):
        """Update enhanced interaction statistics"""
        self.stats["total_interactions"] += 1

        if result.success:
            self.stats["successful_interactions"] += 1

            # Update average times
            old_avg = self.stats["average_total_time"]
            count = self.stats["successful_interactions"]
            self.stats["average_total_time"] = (
                old_avg * (count - 1) + result.total_time
            ) / count

            # Update average confidence score
            old_conf_avg = self.stats["average_confidence_score"]
            self.stats["average_confidence_score"] = (
                old_conf_avg * (count - 1) + result.audio_quality_score
            ) / count

    def _play_notification(self):
        """Play wake word acknowledgment sound (like simple system)"""
        try:
            if os.path.exists(self.notification_sound_path):
                # Try to import soundfile for WAV playback
                try:
                    import soundfile as sf

                    data, fs = sf.read(self.notification_sound_path)
                    sd.play(data, fs)
                    self.logger.debug("Wake word notification sound played")
                except ImportError:
                    # Fallback if soundfile not available
                    self._play_fallback_beep()
            else:
                # Fallback: simple beep using numpy
                self._play_fallback_beep()

        except Exception as e:
            self.logger.error(f"Notification sound error: {e}")
            # Text fallback
            self.logger.info("*** WAKE WORD DETECTED - READY FOR COMMAND ***")

    def _play_fallback_beep(self):
        """Play fallback notification beep"""
        try:
            duration = 0.2  # 200ms
            sample_rate = 16000
            t = np.linspace(0, duration, int(sample_rate * duration))
            beep = 0.3 * np.sin(2 * np.pi * 800 * t)  # 800Hz beep
            sd.play(beep, sample_rate)
            self.logger.debug("Wake word notification beep played")
        except Exception as e:
            self.logger.error(f"Fallback beep error: {e}")

    def _estimate_tts_duration(self, text: str) -> float:
        """Estimate TTS duration based on text length"""
        try:
            if not text:
                return 1.0  # Minimum duration
            
            # Rough estimation: ~150 words per minute, ~5 characters per word
            words = len(text) / 5.0
            duration = (words / 150.0) * 60.0  # Convert to seconds
            
            # Add minimum and maximum bounds
            duration = max(1.0, min(30.0, duration))  # Between 1-30 seconds
            
            return duration
        except Exception as e:
            self.logger.error(f"Error estimating TTS duration: {e}")
            return 3.0  # Default fallback

    def get_enhanced_status(self) -> Dict[str, Any]:
        """Get comprehensive enhanced pipeline status"""
        base_status = {
            "pipeline": {
                "state": self.state.value,
                "initialized": self.is_initialized,
                "active": self.is_active,
                "speaking": self.is_speaking,
            },
            "enhanced_features": {
                "room_optimization": self.stats["room_optimization_active"],
                "kinect_beamforming": self.kinect_beamformer is not None,
                "enhanced_confidence": self.confidence_scorer is not None,
                "tv_dialogue_filtering": self.config.tv_dialogue_filtering_enabled,
            },
            "current_interaction": {
                "active": self.current_interaction.get("start_time", 0) > 0,
                "duration": time.time()
                - self.current_interaction.get("start_time", time.time()),
                "wake_word": self.current_interaction.get("wake_word", ""),
                "user_command": self.current_interaction.get("user_command", ""),
            },
            "statistics": self.stats.copy(),
        }

        # Add beamforming status if available
        if self.kinect_beamformer:
            try:
                beamforming_stats = self.kinect_beamformer.get_enhanced_statistics()
                base_status["beamforming"] = beamforming_stats
            except Exception as e:
                self.logger.warning(f"Could not get beamforming status: {e}")

        return base_status

    def get_status(self) -> Dict[str, Any]:
        """Dashboard compatibility method - returns enhanced status"""
        return self.get_enhanced_status()

    def get_performance_metrics(self) -> Dict[str, Any]:
        """Dashboard compatibility method - returns performance metrics"""
        enhanced_status = self.get_enhanced_status()

        # Extract performance-focused metrics for dashboard
        return {
            "success_rate": (
                enhanced_status["statistics"]["successful_interactions"]
                / max(1, enhanced_status["statistics"]["total_interactions"])
            ),
            "average_total_time": enhanced_status["statistics"][
                "average_total_time"
            ],  # Dashboard expects this key
            "average_response_time": enhanced_status["statistics"][
                "average_total_time"
            ],  # Alternative naming
            "average_confidence": enhanced_status["statistics"][
                "average_confidence_score"
            ],
            "total_interactions": enhanced_status["statistics"]["total_interactions"],
            "failed_interactions": enhanced_status["statistics"]["failed_interactions"],
            "room_optimization_active": enhanced_status["enhanced_features"][
                "room_optimization"
            ],
            "beamforming_active": enhanced_status["enhanced_features"][
                "kinect_beamforming"
            ],
            "tv_filtering_active": enhanced_status["enhanced_features"][
                "tv_dialogue_filtering"
            ],
            "tv_filtered_attempts": enhanced_status["statistics"][
                "tv_filtered_attempts"
            ],
        }


# Convenience function
def create_enhanced_voice_orchestrator(
    ai_engine: Optional[AIEngine] = None, room_config: Dict[str, Any] = None, **kwargs
) -> EnhancedVoicePipelineOrchestrator:
    """Create enhanced voice orchestrator with room optimization"""

    config = None
    if room_config:
        # Create custom config with room optimization
        default_config = EnhancedVoicePipelineOrchestrator()._create_default_config()

        # Update beamforming config with room specifics
        if "beamforming_config" in room_config:
            default_config.beamforming_config.update(room_config["beamforming_config"])

        config = default_config

    orchestrator = EnhancedVoicePipelineOrchestrator(
        ai_engine=ai_engine, config=config, **kwargs
    )

    return orchestrator


if __name__ == "__main__":
    # Test the enhanced orchestrator

    async def test_enhanced_orchestrator():
        """Test the enhanced voice pipeline orchestrator"""

        def on_interaction_complete(result: EnhancedInteractionResult):
            if result.success:
                print(f"Enhanced interaction completed ({result.total_time:.2f}s):")
                print(f"  Wake word: {result.wake_word}")
                print(f"  Command: '{result.user_command}'")
                print(f"  Response: '{result.ai_response[:100]}...'")
                print(f"  Quality score: {result.audio_quality_score:.2f}")
                print(
                    f"  Beamforming: {'ACTIVE' if result.beamforming_metrics else 'N/A'}"
                )
                print(
                    f"  TV filtering: {'APPLIED' if result.tv_filtering_applied else 'DISABLED'}"
                )
            else:
                print(f"Enhanced interaction failed: {result.error_message}")

        def on_state_change(old_state, new_state):
            print(f"Enhanced pipeline state: {old_state.value} -> {new_state.value}")

        try:
            # Mock AI supervisor for testing
            class MockAISupervisor:
                async def voice_optimized_run(self, command, timeout=30, retries=1):
                    return {"response": f"I heard you say: {command}"}

            ai_engine = None  # Will be created on-demand

            print("Creating enhanced voice orchestrator...")
            orchestrator = create_enhanced_voice_orchestrator(
                ai_engine=ai_engine,
                on_interaction_complete=on_interaction_complete,
                on_state_change=on_state_change,
            )

            print("Initializing enhanced pipeline...")
            if await orchestrator.initialize():
                print("Enhanced orchestrator initialized successfully")

                if await orchestrator.start_pipeline():
                    print("Enhanced voice pipeline started")
                    print("Room optimization and beamforming ready")
                    print("Say your wake word and give commands...")

                    # Monitor enhanced pipeline
                    for i in range(6):  # Monitor for 1 minute
                        await asyncio.sleep(10)
                        status = orchestrator.get_enhanced_status()
                        stats = status["statistics"]

                        print(
                            f"Enhanced Status: {status['pipeline']['state']} | "
                            f"Interactions: {stats['total_interactions']} | "
                            f"TV filtered: {stats['tv_filtered_attempts']} | "
                            f"Avg quality: {stats['average_confidence_score']:.2f}"
                        )

                        if not status["pipeline"]["active"]:
                            break

        except KeyboardInterrupt:
            print("\nStopping enhanced orchestrator...")
        except Exception as e:
            print(f"Enhanced orchestrator error: {e}")
            import traceback

            traceback.print_exc()
        finally:
            if "orchestrator" in locals():
                await orchestrator.stop_pipeline()
            print("Enhanced orchestrator test complete.")

    asyncio.run(test_enhanced_orchestrator())
