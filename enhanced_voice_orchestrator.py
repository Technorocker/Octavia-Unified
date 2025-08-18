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
import json
from typing import Optional, Dict, Any, Callable, List
from dataclasses import dataclass, asdict
from enum import Enum
import numpy as np

# Import our enhanced components
from src.services.voice.audio_infrastructure import UnifiedAudioInfrastructure, create_audio_infrastructure
from src.services.voice.wakeword_integration import SimpleWakeWordIntegration
from src.services.voice.stt_integration import SimpleSTTIntegration
from src.services.voice.tts_integration import SimpleStyleTTS2Integration

# Import our new enhancements
try:
    from enhanced_confidence_scoring import EnhancedConfidenceScorer, ConfidenceMetrics
    from kinect_beamforming_integration import KinectAudioProcessor, BeamformingConfig
    from room_optimized_beamforming import create_room_optimized_beamforming_config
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
    
    # AI and TTS
    ai_supervisor_config: Dict[str, Any]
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
        ai_supervisor,
        config: EnhancedPipelineConfig = None,
        on_interaction_complete: Callable[[EnhancedInteractionResult], None] = None,
        on_state_change: Callable[[EnhancedPipelineState, EnhancedPipelineState], None] = None,
    ):
        self.logger = logging.getLogger(__name__)
        
        # Core components
        self.ai_supervisor = ai_supervisor
        self.config = config or self._create_default_config()
        self.on_interaction_complete = on_interaction_complete
        self.on_state_change = on_state_change
        
        # Enhanced components
        self.audio_infrastructure = None
        self.kinect_beamformer = None
        self.confidence_scorer = None
        
        # Voice services (modular architecture)
        self.wake_word_service = None
        self.stt_service = None
        self.tts_service = None
        
        # State management
        self.state = EnhancedPipelineState.STOPPED
        self.is_initialized = False
        self.is_active = False
        self.is_speaking = False
        
        # Current interaction tracking
        self.current_interaction = {
            "start_time": 0,
            "wake_word": "",
            "user_command": "",
            "ai_response": "",
            "stage_times": {},
            "confidence_data": {},
            "beamforming_data": {}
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
            "room_optimization_active": False
        }
        
        # Thread safety
        self.state_lock = threading.Lock()
        
        self.logger.info("Enhanced Voice Pipeline Orchestrator initialized")
    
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
            wake_words=["octavia", "computer"],
            confidence_threshold=0.6,
            
            room_layout={
                "tv_position": "wall_mounted_100_inch",
                "kinect_position": "below_tv_centered", 
                "user_position": "couch_center_3m",
                "speaker_config": "left_right_high"
            },
            
            beamforming_config=room_beamforming_config,
            
            enhanced_confidence_enabled=ENHANCED_FEATURES_AVAILABLE,
            tv_dialogue_filtering_enabled=True,
            kinect_beamforming_enabled=ENHANCED_FEATURES_AVAILABLE,
            
            ai_supervisor_config={
                "timeout": 30.0,
                "retries": 1,
                "voice_optimized": True
            },
            
            tts_config={
                "model_path": "models/StyleTTS2",
                "speaker_file": "models/StyleTTS2/speakers/jarvis_speaker.wav",
                "device": "auto"
            },
            
            performance_settings={
                "max_concurrent_interactions": 1,
                "interaction_timeout": 60.0,
                "tts_timeout": 30.0,
                "beamforming_calibration_time": 3.0
            }
        )
    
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
            self.stats["room_optimization_active"] = self.config.kinect_beamforming_enabled
            
            self.logger.info("Enhanced Voice Pipeline initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Enhanced pipeline initialization failed: {e}")
            self._set_state(EnhancedPipelineState.ERROR)
            return False
    
    async def _initialize_enhanced_audio(self) -> bool:
        """Initialize audio infrastructure with beamforming"""
        try:
            # Create audio infrastructure
            self.audio_infrastructure = create_audio_infrastructure(
                sample_rate=16000,
                channels=1,  # Output will be beamformed to single channel
                chunk_size=480,
                vad_chunk_size=960,
                buffer_duration=10.0
            )
            
            # Initialize Kinect beamforming if enabled
            if self.config.kinect_beamforming_enabled and ENHANCED_FEATURES_AVAILABLE:
                try:
                    # Create beamforming config from room optimization
                    beamforming_config = BeamformingConfig(
                        enabled=True,
                        sample_rate=16000,
                        num_microphones=4,
                        target_direction=self.config.beamforming_config.get("target_direction", [0.0, 1.0, 0.0]),
                        null_direction=self.config.beamforming_config.get("null_direction", [0.0, 0.5, 0.0])
                    )
                    
                    self.kinect_beamformer = KinectAudioProcessor(
                        wake_words=self.config.wake_words,
                        beamforming_config=beamforming_config
                    )
                    
                    self.logger.info("Kinect beamforming processor created")
                    
                except Exception as e:
                    self.logger.warning(f"Kinect beamforming setup failed, continuing without: {e}")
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
                self.confidence_scorer = EnhancedConfidenceScorer(self.config.wake_words)
                self.logger.info("Enhanced confidence scorer initialized")
            
            # Create wake word service
            self.wake_word_service = SimpleWakeWordIntegration(
                wake_words=self.config.wake_words,
                confidence_threshold=self.config.confidence_threshold,
                on_wake_word_detected=self._on_wake_word_detected
            )
            
            # Start wake word service
            if not self.wake_word_service.start():
                self.logger.error("Failed to start wake word service")
                return False
            
            # Register with audio infrastructure
            if not self.wake_word_service.register_with_audio_infrastructure(self.audio_infrastructure):
                self.logger.warning("Wake word service audio infrastructure registration failed")
            
            self.logger.info("Enhanced wake word service initialized")
            return True
            
        except Exception as e:
            self.logger.error(f"Enhanced wake word initialization failed: {e}")
            return False
    
    async def _initialize_enhanced_stt(self) -> bool:
        """Initialize STT service with noise filtering"""
        try:
            self.stt_service = SimpleSTTIntegration(
                model_name="large-v3-turbo",
                cache_enabled=True,
                vad_enabled=True
            )
            
            if not self.stt_service.initialize():
                self.logger.error("Failed to initialize STT service")
                return False
            
            # Register with audio infrastructure
            if not self.stt_service.register_with_audio_infrastructure(self.audio_infrastructure):
                self.logger.warning("STT service audio infrastructure registration failed")
            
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
                speaker_file=speaker_file
            )
            
            if not self.tts_service.initialize(speaker_file):
                self.logger.warning("StyleTTS2 initialization failed, will use fallback")
            
            # Register with audio infrastructure
            if not self.tts_service.register_with_audio_infrastructure(self.audio_infrastructure):
                self.logger.warning("TTS service audio infrastructure registration failed")
            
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
            if self.kinect_beamformer:
                if self.kinect_beamformer.register_with_audio_infrastructure(self.audio_infrastructure):
                    self.logger.info("Kinect beamformer integrated with audio infrastructure")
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
            calibration_time = self.config.performance_settings["beamforming_calibration_time"]
            
            if self.kinect_beamformer.start_enhanced_audio_capture():
                # Let it run for calibration period
                await asyncio.sleep(calibration_time)
                
                # Get calibration results
                stats = self.kinect_beamformer.get_enhanced_statistics()
                beamforming_stats = stats.get("beamforming", {})
                
                if beamforming_stats.get("performance", {}).get("chunks_processed", 0) > 0:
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
            # Start audio infrastructure
            if not self.audio_infrastructure.start_capture():
                self.logger.error("Failed to start audio infrastructure")
                return False
            
            # Start Kinect beamforming if available
            if self.kinect_beamformer:
                if not self.kinect_beamformer.start_enhanced_audio_capture():
                    self.logger.warning("Kinect beamforming failed to start, continuing without")
            
            self.is_active = True
            self._set_state(EnhancedPipelineState.LISTENING)
            
            self.logger.info("Enhanced Voice Pipeline started successfully")
            self.logger.info(f"Room optimization: {'ACTIVE' if self.kinect_beamformer else 'DISABLED'}")
            self.logger.info(f"Enhanced confidence: {'ENABLED' if self.confidence_scorer else 'DISABLED'}")
            self.logger.info(f"TV filtering: {'ENABLED' if self.config.tv_dialogue_filtering_enabled else 'DISABLED'}")
            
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
                
                self.logger.debug(f"Pipeline state: {old_state.value} → {new_state.value}")
                
                # Record stage timing
                if hasattr(self.current_interaction, "stage_times") and self.current_interaction.get("start_time", 0) > 0:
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
            self.logger.info(f"Enhanced wake word detected: '{wake_word}'")
            self._set_state(EnhancedPipelineState.WAKE_WORD_DETECTED)
            
            # Start new interaction
            self._start_new_interaction(wake_word)
            
            # Begin STT recording
            asyncio.create_task(self._start_stt_recording())
            
        except Exception as e:
            self.logger.error(f"Error handling wake word detection: {e}")
    
    def _start_new_interaction(self, wake_word: str):
        """Start tracking a new enhanced interaction"""
        self.current_interaction = {
            "start_time": time.time(),
            "wake_word": wake_word,
            "user_command": "",
            "ai_response": "",
            "stage_times": {"start": time.time()},
            "confidence_data": {},
            "beamforming_data": {}
        }
        
        # Get current beamforming stats if available
        if self.kinect_beamformer:
            try:
                stats = self.kinect_beamformer.get_enhanced_statistics()
                self.current_interaction["beamforming_data"] = stats.get("beamforming", {})
            except Exception as e:
                self.logger.warning(f"Could not get beamforming stats: {e}")
        
        self.logger.debug("Started new enhanced voice interaction")
    
    async def _start_stt_recording(self):
        """Start STT recording for user command"""
        try:
            self._set_state(EnhancedPipelineState.RECORDING_COMMAND)
            
            # Start STT recording mode
            self.stt_service.start_recording_mode()
            
            # Record for up to 15 seconds or until silence
            recording_timeout = 15.0
            silence_timeout = 2.0
            
            await asyncio.sleep(recording_timeout)  # Simplified for now
            
            # Stop recording and get audio
            recorded_audio = self.stt_service.stop_recording_mode()
            
            if recorded_audio is not None:
                await self._process_stt(recorded_audio)
            else:
                await self._handle_interaction_error("No audio recorded")
                
        except Exception as e:
            self.logger.error(f"STT recording error: {e}")
            await self._handle_interaction_error(f"Recording failed: {e}")
    
    async def _process_stt(self, audio_data):
        """Process STT with enhanced confidence"""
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
                # Check if this looks like TV dialogue
                enhanced_metrics = self.confidence_scorer.calculate_enhanced_confidence(
                    text=transcription,
                    detected_wake_word=self.current_interaction["wake_word"],
                    vosk_confidence=result.get("confidence_score", 0.0),
                    audio_rms=result.get("quality_metrics", {}).get("average_logprob", 0.5),
                    is_partial=False,
                    system_state="listening"
                )
                
                # Store confidence data
                self.current_interaction["confidence_data"] = {
                    "enhanced_confidence": enhanced_metrics.combined_confidence,
                    "confidence_source": enhanced_metrics.confidence_source,
                    "tv_dialogue_detected": enhanced_metrics.linguistic_confidence < 0.3
                }
                
                # Filter out TV dialogue
                if enhanced_metrics.combined_confidence < 0.4:
                    self.stats["tv_filtered_attempts"] += 1
                    self.logger.info(f"Filtered potential TV dialogue: '{transcription}' (conf: {enhanced_metrics.combined_confidence:.2f})")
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
    
    async def _process_with_ai(self, user_command: str):
        """Process command with AI supervisor"""
        try:
            self._set_state(EnhancedPipelineState.PROCESSING_AI)
            ai_start_time = time.time()
            
            # Use AI supervisor (assuming it has voice_optimized_run method)
            if hasattr(self.ai_supervisor, 'voice_optimized_run'):
                ai_result = await self.ai_supervisor.voice_optimized_run(
                    user_command,
                    timeout=self.config.ai_supervisor_config["timeout"],
                    retries=self.config.ai_supervisor_config["retries"]
                )
            else:
                # Fallback to regular processing
                ai_result = {"response": "I understand your request, but I need more implementation details."}
            
            ai_processing_time = time.time() - ai_start_time
            self.current_interaction["stage_times"]["ai_complete"] = time.time()
            
            # Extract AI response
            ai_response = self._extract_ai_response(ai_result)
            if not ai_response:
                await self._handle_interaction_error("No AI response generated")
                return
            
            self.current_interaction["ai_response"] = ai_response
            self.logger.info(f"AI response ready ({ai_processing_time:.2f}s): {ai_response[:100]}...")
            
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
        """Generate and play TTS response"""
        try:
            self._set_state(EnhancedPipelineState.GENERATING_TTS)
            tts_start_time = time.time()
            
            # Generate TTS using enhanced service
            audio_bytes = self.tts_service.synthesize_speech(response_text)
            
            if audio_bytes:
                tts_generation_time = time.time() - tts_start_time
                self.current_interaction["stage_times"]["tts_generated"] = time.time()
                
                # Play audio
                await self._play_tts_audio(audio_bytes)
            else:
                await self._play_fallback_tts(response_text)
                
        except Exception as e:
            self.logger.error(f"Enhanced TTS generation error: {e}")
            await self._play_fallback_tts(response_text)
    
    async def _play_tts_audio(self, audio_bytes: bytes):
        """Play TTS audio"""
        try:
            self._set_state(EnhancedPipelineState.SPEAKING)
            self.is_speaking = True
            
            # Use TTS service's audio infrastructure integration
            if self.tts_service.is_using_audio_infrastructure():
                success = self.tts_service.synthesize_and_play_through_infrastructure(
                    self.current_interaction["ai_response"]
                )
                
                if success:
                    # Wait for playback to complete (simplified)
                    await asyncio.sleep(len(audio_bytes) / 32000)  # Rough estimate
                else:
                    await self._play_fallback_tts(self.current_interaction["ai_response"])
                    return
            else:
                # Direct audio playback fallback
                success = self.tts_service._play_audio_bytes(audio_bytes)
                if not success:
                    await self._play_fallback_tts(self.current_interaction["ai_response"])
                    return
            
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
            
            await asyncio.get_event_loop().run_in_executor(None, run_tts)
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
                breakdown_times["wake_word_to_stt"] = stages["stt_complete"] - stages["start"]
            if "stt_complete" in stages and "ai_complete" in stages:
                breakdown_times["ai_processing"] = stages["ai_complete"] - stages["stt_complete"]
            if "ai_complete" in stages and "tts_generated" in stages:
                breakdown_times["tts_generation"] = stages["tts_generated"] - stages["ai_complete"]
            if "tts_generated" in stages and "complete" in stages:
                breakdown_times["tts_playback"] = stages["complete"] - stages["tts_generated"]
            
            # Calculate audio quality score
            audio_quality_score = 0.5  # Default
            if self.current_interaction["confidence_data"]:
                audio_quality_score = self.current_interaction["confidence_data"].get("enhanced_confidence", 0.5)
            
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
                audio_quality_score=audio_quality_score
            )
            
            # Update enhanced statistics
            self._update_enhanced_stats(result)
            
            self.logger.info(f"Enhanced voice interaction completed ({total_time:.2f}s)")
            self.logger.info(f"  Quality score: {audio_quality_score:.2f}, Beamforming: {'ACTIVE' if self.kinect_beamformer else 'N/A'}")
            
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
            total_time = time.time() - self.current_interaction.get("start_time", time.time())
            
            result = EnhancedInteractionResult(
                success=False,
                wake_word=self.current_interaction.get("wake_word", ""),
                user_command=self.current_interaction.get("user_command", ""),
                ai_response="",
                total_time=total_time,
                breakdown_times={},
                confidence_metrics=self.current_interaction.get("confidence_data", {}),
                beamforming_metrics=self.current_interaction.get("beamforming_data", {}),
                tv_filtering_applied=self.config.tv_dialogue_filtering_enabled,
                audio_quality_score=0.0,
                error_message=error_message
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
            self.stats["average_total_time"] = (old_avg * (count - 1) + result.total_time) / count
            
            # Update average confidence score
            old_conf_avg = self.stats["average_confidence_score"]
            self.stats["average_confidence_score"] = (old_conf_avg * (count - 1) + result.audio_quality_score) / count
    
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
                "tv_dialogue_filtering": self.config.tv_dialogue_filtering_enabled
            },
            "current_interaction": {
                "active": self.current_interaction.get("start_time", 0) > 0,
                "duration": time.time() - self.current_interaction.get("start_time", time.time()),
                "wake_word": self.current_interaction.get("wake_word", ""),
                "user_command": self.current_interaction.get("user_command", "")
            },
            "statistics": self.stats.copy()
        }
        
        # Add beamforming status if available
        if self.kinect_beamformer:
            try:
                beamforming_stats = self.kinect_beamformer.get_enhanced_statistics()
                base_status["beamforming"] = beamforming_stats
            except Exception as e:
                self.logger.warning(f"Could not get beamforming status: {e}")
        
        return base_status


# Convenience function
def create_enhanced_voice_orchestrator(
    ai_supervisor,
    room_config: Dict[str, Any] = None,
    **kwargs
) -> EnhancedVoicePipelineOrchestrator:
    """Create enhanced voice orchestrator with room optimization"""
    
    config = None
    if room_config:
        # Create custom config with room optimization
        default_config = EnhancedVoicePipelineOrchestrator(ai_supervisor)._create_default_config()
        
        # Update beamforming config with room specifics
        if "beamforming_config" in room_config:
            default_config.beamforming_config.update(room_config["beamforming_config"])
        
        config = default_config
    
    orchestrator = EnhancedVoicePipelineOrchestrator(
        ai_supervisor=ai_supervisor,
        config=config,
        **kwargs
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
                print(f"  Beamforming: {'ACTIVE' if result.beamforming_metrics else 'N/A'}")
                print(f"  TV filtering: {'APPLIED' if result.tv_filtering_applied else 'DISABLED'}")
            else:
                print(f"Enhanced interaction failed: {result.error_message}")
        
        def on_state_change(old_state, new_state):
            print(f"Enhanced pipeline state: {old_state.value} -> {new_state.value}")
        
        try:
            # Mock AI supervisor for testing
            class MockAISupervisor:
                async def voice_optimized_run(self, command, timeout=30, retries=1):
                    return {"response": f"I heard you say: {command}"}
            
            ai_supervisor = MockAISupervisor()
            
            print("Creating enhanced voice orchestrator...")
            orchestrator = create_enhanced_voice_orchestrator(
                ai_supervisor=ai_supervisor,
                on_interaction_complete=on_interaction_complete,
                on_state_change=on_state_change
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
                        
                        print(f"Enhanced Status: {status['pipeline']['state']} | "
                              f"Interactions: {stats['total_interactions']} | "
                              f"TV filtered: {stats['tv_filtered_attempts']} | "
                              f"Avg quality: {stats['average_confidence_score']:.2f}")
                        
                        if not status["pipeline"]["active"]:
                            break
            
        except KeyboardInterrupt:
            print("\nStopping enhanced orchestrator...")
        except Exception as e:
            print(f"Enhanced orchestrator error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if 'orchestrator' in locals():
                await orchestrator.stop_pipeline()
            print("Enhanced orchestrator test complete.")
    
    asyncio.run(test_enhanced_orchestrator())