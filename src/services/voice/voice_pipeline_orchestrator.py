"""
OCTAVIA Voice Pipeline Orchestrator
Main state machine coordinator for the entire voice AI pipeline
Orchestrates: Audio → Wake Word → STT → AI → TTS → Audio
"""

import asyncio
import logging
import time
import threading
from typing import Optional, Dict, Any, Callable, List
from dataclasses import dataclass
from enum import Enum
import json

from .audio_infrastructure import UnifiedAudioInfrastructure
from .wake_word_stt_service import (
    WakeWordSTTService,
    VoiceCommandResult,
    VoiceCommandState,
)
from .styletts2_integration import OptimizedStyleTTS2Engine


class PipelineState(Enum):
    """Overall pipeline states"""

    STOPPED = "stopped"
    INITIALIZING = "initializing"
    LISTENING = "listening"  # Listening for wake word
    WAKE_WORD_DETECTED = "wake_word_detected"  # Wake word just detected
    RECORDING_COMMAND = "recording_command"  # Recording user command
    PROCESSING_STT = "processing_stt"  # Converting speech to text
    PROCESSING_AI = "processing_ai"  # AI processing the command
    GENERATING_TTS = "generating_tts"  # Converting response to speech
    SPEAKING = "speaking"  # Playing TTS response
    ERROR = "error"
    SHUTDOWN = "shutdown"


class TTSState(Enum):
    """TTS processing states"""

    IDLE = "idle"
    GENERATING = "generating"
    PLAYING = "playing"
    COMPLETED = "completed"
    ERROR = "error"


@dataclass
class PipelineConfig:
    """Pipeline configuration"""

    wake_words: List[str]
    ai_supervisor_config: Dict[str, Any]
    tts_config: Dict[str, Any]
    audio_config: Dict[str, Any]
    performance_settings: Dict[str, Any]


@dataclass
class InteractionResult:
    """Complete voice interaction result"""

    success: bool
    wake_word: str
    user_command: str
    ai_response: str
    total_time: float
    breakdown_times: Dict[str, float]
    error_message: Optional[str] = None


class VoicePipelineOrchestrator:
    """
    Voice Pipeline Orchestrator
    Coordinates the complete voice AI pipeline with proper state management
    """

    def __init__(
        self,
        audio_infrastructure: UnifiedAudioInfrastructure,
        ai_supervisor,  # Your AISupervisor instance
        config: PipelineConfig = None,
        on_interaction_complete: Callable[[InteractionResult], None] = None,
        on_state_change: Callable[[PipelineState, PipelineState], None] = None,
    ):
        """
        Initialize Voice Pipeline Orchestrator

        Args:
            audio_infrastructure: Unified audio infrastructure
            ai_supervisor: AI supervisor for processing commands
            config: Pipeline configuration
            on_interaction_complete: Callback when interaction completes
            on_state_change: Callback for state changes
        """
        self.logger = logging.getLogger(__name__)

        # Core components
        self.audio_infrastructure = audio_infrastructure
        self.ai_supervisor = ai_supervisor
        self.config = config or self._default_config()
        self.on_interaction_complete = on_interaction_complete
        self.on_state_change = on_state_change

        # Pipeline services
        self.wake_word_stt_service = None
        self.tts_engine = None

        # State management
        self.state = PipelineState.STOPPED
        self.tts_state = TTSState.IDLE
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
        }

        # Performance statistics
        self.stats = {
            "total_interactions": 0,
            "successful_interactions": 0,
            "failed_interactions": 0,
            "average_total_time": 0.0,
            "average_times": {
                "wake_word_to_stt": 0.0,
                "stt_processing": 0.0,
                "ai_processing": 0.0,
                "tts_generation": 0.0,
                "tts_playback": 0.0,
            },
            "service_start_time": 0,
        }

        # State lock for thread safety
        self.state_lock = threading.Lock()

        self.logger.info("Voice Pipeline Orchestrator initialized")

    def _default_config(self) -> PipelineConfig:
        """Create default pipeline configuration"""
        return PipelineConfig(
            wake_words=["octavia", "hey octavia", "computer"],
            ai_supervisor_config={
                "timeout": 30.0,
                "retries": 1,
            },
            tts_config={
                "model_path": "models/StyleTTS2",
                "speaker_file": None,
                "device": "auto",
            },
            audio_config={
                "sample_rate": 16000,
                "channels": 1,
            },
            performance_settings={
                "max_concurrent_interactions": 1,
                "interaction_timeout": 60.0,
                "tts_timeout": 30.0,
            },
        )

    async def initialize(self) -> bool:
        """
        Initialize all pipeline components
        """
        try:
            self.logger.info("Initializing Voice Pipeline Orchestrator...")
            self._set_state(PipelineState.INITIALIZING)

            # Initialize Wake Word + STT service
            if not await self._initialize_wake_word_stt():
                return False

            # Initialize TTS engine
            if not await self._initialize_tts():
                return False

            # Setup pipeline coordination
            if not self._setup_pipeline_coordination():
                return False

            self.is_initialized = True
            self.stats["service_start_time"] = time.time()

            self.logger.info("Voice Pipeline Orchestrator initialized successfully")
            return True

        except Exception as e:
            self.logger.error(f"Pipeline initialization failed: {e}")
            self._set_state(PipelineState.ERROR)
            return False

    async def _initialize_wake_word_stt(self) -> bool:
        """Initialize Wake Word + STT service"""
        try:
            from .wake_word_stt_service import WakeWordSTTConfig

            # Create enhanced configuration
            stt_config = WakeWordSTTConfig(
                wake_words=self.config.wake_words,
                wake_word_confidence=0.3,  # Lower threshold to handle VOSK 0.0 confidence bug
                max_recording_duration=15.0,
                silence_timeout=2.0,
                real_time_transcription=True,
                vad_enabled=True,
                cache_enabled=True,
            )

            self.wake_word_stt_service = WakeWordSTTService(
                audio_infrastructure=self.audio_infrastructure,
                config=stt_config,
                on_command_ready=self._on_voice_command_ready,
                on_state_change=self._on_wake_word_stt_state_change,
            )

            if not self.wake_word_stt_service.initialize():
                self.logger.error("Failed to initialize Wake Word + STT service")
                return False

            self.logger.info("Wake Word + STT service initialized")
            return True

        except Exception as e:
            self.logger.error(f"Wake Word + STT initialization failed: {e}")
            return False

    async def _initialize_tts(self) -> bool:
        """Initialize TTS engine"""
        try:
            # Use existing StyleTTS2 integration
            self.tts_engine = OptimizedStyleTTS2Engine(
                styletts2_path=self.config.tts_config["model_path"]
            )

            if not self.tts_engine.initialize(
                speaker_file=self.config.tts_config.get("speaker_file")
            ):
                self.logger.warning(
                    "StyleTTS2 initialization failed, using fallback TTS"
                )
                # Setup fallback TTS (pyttsx3)
                self.tts_engine = None
            else:
                self.logger.info("StyleTTS2 TTS engine initialized")

            return True  # Always return True as we have fallback

        except Exception as e:
            self.logger.warning(f"TTS initialization failed, using fallback: {e}")
            self.tts_engine = None
            return True

    def _setup_pipeline_coordination(self) -> bool:
        """Setup coordination between pipeline components"""
        try:
            # Pipeline is coordinated through callbacks and state management
            # No additional setup needed currently
            return True

        except Exception as e:
            self.logger.error(f"Pipeline coordination setup failed: {e}")
            return False

    async def start_pipeline(self) -> bool:
        """Start the voice pipeline"""
        if not self.is_initialized:
            self.logger.error("Pipeline not initialized")
            return False

        if self.is_active:
            self.logger.warning("Pipeline already active")
            return True

        try:
            # Start Wake Word + STT service
            if not self.wake_word_stt_service.start_service():
                self.logger.error("Failed to start Wake Word + STT service")
                return False

            self.is_active = True
            self._set_state(PipelineState.LISTENING)

            self.logger.info("Voice Pipeline started successfully")
            return True

        except Exception as e:
            self.logger.error(f"Failed to start pipeline: {e}")
            self._set_state(PipelineState.ERROR)
            return False

    async def stop_pipeline(self):
        """Stop the voice pipeline"""
        if not self.is_active:
            return

        try:
            self._set_state(PipelineState.SHUTDOWN)

            # Stop current TTS if playing
            if self.is_speaking:
                await self._stop_current_tts()

            # Stop Wake Word + STT service
            if self.wake_word_stt_service:
                self.wake_word_stt_service.stop_service()

            self.is_active = False
            self._set_state(PipelineState.STOPPED)

            self.logger.info("Voice Pipeline stopped")

        except Exception as e:
            self.logger.error(f"Error stopping pipeline: {e}")

    def _set_state(self, new_state: PipelineState):
        """Set pipeline state with thread safety"""
        with self.state_lock:
            if self.state != new_state:
                old_state = self.state
                self.state = new_state

                self.logger.debug(
                    f"Pipeline state: {old_state.value} → {new_state.value}"
                )

                # Record stage timing
                if hasattr(self.current_interaction, "stage_times"):
                    stage_key = f"to_{new_state.value}"
                    self.current_interaction["stage_times"][stage_key] = time.time()

                # Notify state change callback
                if self.on_state_change:
                    try:
                        self.on_state_change(old_state, new_state)
                    except Exception as e:
                        self.logger.error(f"State change callback error: {e}")

    def _on_wake_word_stt_state_change(
        self, old_state: VoiceCommandState, new_state: VoiceCommandState
    ):
        """Handle Wake Word + STT state changes"""
        # Map Wake Word + STT states to pipeline states
        state_mapping = {
            VoiceCommandState.LISTENING_FOR_WAKE_WORD: PipelineState.LISTENING,
            VoiceCommandState.WAKE_WORD_DETECTED: PipelineState.WAKE_WORD_DETECTED,
            VoiceCommandState.RECORDING_COMMAND: PipelineState.RECORDING_COMMAND,
            VoiceCommandState.PROCESSING_STT: PipelineState.PROCESSING_STT,
            VoiceCommandState.COMMAND_READY: None,  # Will be handled in callback
            VoiceCommandState.ERROR: PipelineState.ERROR,
        }

        mapped_state = state_mapping.get(new_state)
        if mapped_state:
            self._set_state(mapped_state)

        # Special handling for wake word detection
        if new_state == VoiceCommandState.WAKE_WORD_DETECTED:
            self._start_new_interaction()

    def _start_new_interaction(self):
        """Start tracking a new voice interaction"""
        self.current_interaction = {
            "start_time": time.time(),
            "wake_word": "",
            "user_command": "",
            "ai_response": "",
            "stage_times": {"start": time.time()},
        }
        self.logger.debug("Started new voice interaction")

    async def _on_voice_command_ready(self, result: VoiceCommandResult):
        """Handle when voice command is ready from STT"""
        try:
            if not result.success:
                self.logger.error(f"Voice command failed: {result.error_message}")
                await self._handle_interaction_error(result.error_message)
                return

            # Update interaction tracking
            self.current_interaction["wake_word"] = result.wake_word
            self.current_interaction["user_command"] = result.transcription
            self.current_interaction["stage_times"]["stt_complete"] = time.time()

            self.logger.info(f"Processing AI command: '{result.transcription}'")
            self._set_state(PipelineState.PROCESSING_AI)

            # Process with AI supervisor
            await self._process_with_ai_supervisor(result.transcription)

        except Exception as e:
            self.logger.error(f"Error processing voice command: {e}")
            await self._handle_interaction_error(str(e))

    async def _process_with_ai_supervisor(self, user_command: str):
        """Process command with AI supervisor"""
        try:
            ai_start_time = time.time()

            # Use voice-optimized processing
            ai_result = await self.ai_supervisor.voice_optimized_run(
                user_command,
                timeout=self.config.ai_supervisor_config["timeout"],
                retries=self.config.ai_supervisor_config["retries"],
            )

            ai_processing_time = time.time() - ai_start_time
            self.current_interaction["stage_times"]["ai_complete"] = time.time()

            if ai_result.get("timeout"):
                await self._handle_interaction_error("AI processing timeout")
                return

            # Extract AI response
            ai_response = self._extract_ai_response(ai_result)
            if not ai_response:
                await self._handle_interaction_error("No AI response generated")
                return

            self.current_interaction["ai_response"] = ai_response
            self.logger.info(
                f"AI response ready ({ai_processing_time:.2f}s): {ai_response[:100]}..."
            )

            # Generate TTS
            await self._generate_and_play_tts(ai_response)

        except Exception as e:
            self.logger.error(f"AI processing error: {e}")
            await self._handle_interaction_error(f"AI processing failed: {e}")

    def _extract_ai_response(self, ai_result: Dict[str, Any]) -> str:
        """Extract response text from AI result"""
        try:
            if "messages" in ai_result and ai_result["messages"]:
                last_message = ai_result["messages"][-1]
                if hasattr(last_message, "content"):
                    return last_message.content
                elif isinstance(last_message, dict) and "content" in last_message:
                    return last_message["content"]

            # Fallback extraction methods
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
            self._set_state(PipelineState.GENERATING_TTS)
            self.tts_state = TTSState.GENERATING

            tts_start_time = time.time()

            # Generate TTS
            if self.tts_engine and hasattr(self.tts_engine, "synthesize_speech"):
                # Use StyleTTS2
                audio_bytes = self.tts_engine.synthesize_speech(
                    response_text,
                    speaker_file=self.config.tts_config.get("speaker_file"),
                )

                if audio_bytes:
                    tts_generation_time = time.time() - tts_start_time
                    self.current_interaction["stage_times"][
                        "tts_generated"
                    ] = time.time()

                    # Play audio
                    await self._play_tts_audio(audio_bytes)
                    return

            # Fallback to pyttsx3
            await self._play_fallback_tts(response_text)

        except Exception as e:
            self.logger.error(f"TTS generation error: {e}")
            await self._play_fallback_tts(response_text)

    async def _play_tts_audio(self, audio_bytes: bytes):
        """Play TTS audio using audio infrastructure"""
        try:
            self._set_state(PipelineState.SPEAKING)
            self.tts_state = TTSState.PLAYING
            self.is_speaking = True

            playback_start = time.time()

            # Use the same audio playback method as unified_voice_system
            success = await self._play_audio_bytes_async(audio_bytes)

            playback_time = time.time() - playback_start

            if success:
                self.logger.debug(f"TTS playback completed ({playback_time:.2f}s)")
            else:
                self.logger.warning("TTS playback failed, using fallback")
                await self._play_fallback_tts(self.current_interaction["ai_response"])
                return

            await self._complete_interaction()

        except Exception as e:
            self.logger.error(f"TTS playback error: {e}")
            await self._handle_interaction_error(f"TTS playback failed: {e}")
        finally:
            self.is_speaking = False
            self.tts_state = TTSState.COMPLETED

    async def _play_audio_bytes_async(self, audio_bytes: bytes) -> bool:
        """Play audio bytes asynchronously"""
        try:
            import io
            import wave
            import pyaudio

            # Read WAV data
            with io.BytesIO(audio_bytes) as audio_buffer:
                with wave.open(audio_buffer, "rb") as wav_file:
                    frames = wav_file.getnframes()
                    sample_rate = wav_file.getframerate()
                    channels = wav_file.getnchannels()
                    sample_width = wav_file.getsampwidth()
                    audio_data = wav_file.readframes(frames)

            # Play using PyAudio
            p = pyaudio.PyAudio()

            stream = p.open(
                format=p.get_format_from_width(sample_width),
                channels=channels,
                rate=sample_rate,
                output=True,
                frames_per_buffer=1024,
            )

            # Play in chunks
            chunk_size = 1024 * sample_width * channels
            for i in range(0, len(audio_data), chunk_size):
                chunk = audio_data[i : i + chunk_size]
                stream.write(chunk)
                await asyncio.sleep(0.001)  # Allow other tasks to run

            stream.stop_stream()
            stream.close()
            p.terminate()

            return True

        except Exception as e:
            self.logger.error(f"Audio playback error: {e}")
            return False

    async def _play_fallback_tts(self, text: str):
        """Play TTS using fallback pyttsx3"""
        try:
            import pyttsx3

            self._set_state(PipelineState.SPEAKING)
            self.tts_state = TTSState.PLAYING
            self.is_speaking = True

            # Run TTS in thread to avoid blocking
            def run_tts():
                try:
                    engine = pyttsx3.init()
                    engine.setProperty("rate", 150)
                    engine.setProperty("volume", 0.8)

                    voices = engine.getProperty("voices")
                    for voice in voices:
                        if (
                            "female" in voice.name.lower()
                            or "zira" in voice.name.lower()
                        ):
                            engine.setProperty("voice", voice.id)
                            break

                    engine.say(text)
                    engine.runAndWait()
                except Exception as e:
                    self.logger.error(f"Fallback TTS error: {e}")

            # Run in thread pool
            await asyncio.get_event_loop().run_in_executor(None, run_tts)

            await self._complete_interaction()

        except Exception as e:
            self.logger.error(f"Fallback TTS error: {e}")
            await self._handle_interaction_error(f"TTS failed: {e}")
        finally:
            self.is_speaking = False
            self.tts_state = TTSState.COMPLETED

    async def _complete_interaction(self):
        """Complete the current voice interaction"""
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

            # Create result
            result = InteractionResult(
                success=True,
                wake_word=self.current_interaction["wake_word"],
                user_command=self.current_interaction["user_command"],
                ai_response=self.current_interaction["ai_response"],
                total_time=total_time,
                breakdown_times=breakdown_times,
            )

            # Update statistics
            self._update_interaction_stats(result)

            self.logger.info(f"Voice interaction completed ({total_time:.2f}s)")

            # Notify callback
            if self.on_interaction_complete:
                try:
                    self.on_interaction_complete(result)
                except Exception as e:
                    self.logger.error(f"Interaction complete callback error: {e}")

            # Return to listening state
            self._set_state(PipelineState.LISTENING)

        except Exception as e:
            self.logger.error(f"Error completing interaction: {e}")

    async def _handle_interaction_error(self, error_message: str):
        """Handle interaction error"""
        try:
            total_time = time.time() - self.current_interaction.get(
                "start_time", time.time()
            )

            result = InteractionResult(
                success=False,
                wake_word=self.current_interaction.get("wake_word", ""),
                user_command=self.current_interaction.get("user_command", ""),
                ai_response="",
                total_time=total_time,
                breakdown_times={},
                error_message=error_message,
            )

            self.stats["failed_interactions"] += 1

            self.logger.error(f"Voice interaction failed: {error_message}")

            # Notify callback
            if self.on_interaction_complete:
                try:
                    self.on_interaction_complete(result)
                except Exception as e:
                    self.logger.error(f"Error callback error: {e}")

            # Return to listening state
            self._set_state(PipelineState.LISTENING)

        except Exception as e:
            self.logger.error(f"Error handling interaction error: {e}")

    def _update_interaction_stats(self, result: InteractionResult):
        """Update interaction statistics"""
        self.stats["total_interactions"] += 1
        if result.success:
            self.stats["successful_interactions"] += 1

            # Update average times
            old_avg = self.stats["average_total_time"]
            count = self.stats["successful_interactions"]
            self.stats["average_total_time"] = (
                old_avg * (count - 1) + result.total_time
            ) / count

            # Update breakdown averages
            for stage, duration in result.breakdown_times.items():
                if stage in self.stats["average_times"]:
                    old_avg = self.stats["average_times"][stage]
                    self.stats["average_times"][stage] = (
                        old_avg * (count - 1) + duration
                    ) / count

    async def _stop_current_tts(self):
        """Stop current TTS playback"""
        if self.is_speaking:
            self.is_speaking = False
            self.tts_state = TTSState.IDLE
            # TTS stopping implementation would go here
            self.logger.info("Stopped current TTS playback")

    def get_status(self) -> Dict[str, Any]:
        """Get comprehensive pipeline status"""
        wake_word_stt_status = {}
        if self.wake_word_stt_service:
            wake_word_stt_status = self.wake_word_stt_service.get_status()

        return {
            "pipeline": {
                "state": self.state.value,
                "tts_state": self.tts_state.value,
                "initialized": self.is_initialized,
                "active": self.is_active,
                "speaking": self.is_speaking,
            },
            "wake_word_stt": wake_word_stt_status,
            "current_interaction": {
                "active": self.current_interaction.get("start_time", 0) > 0,
                "duration": time.time()
                - self.current_interaction.get("start_time", time.time()),
                "wake_word": self.current_interaction.get("wake_word", ""),
                "user_command": self.current_interaction.get("user_command", ""),
            },
            "configuration": {
                "wake_words": self.config.wake_words,
                "ai_timeout": self.config.ai_supervisor_config["timeout"],
                "tts_engine": "StyleTTS2" if self.tts_engine else "pyttsx3",
            },
            "statistics": self.stats.copy(),
        }

    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get detailed performance metrics"""
        uptime = (
            time.time() - self.stats["service_start_time"]
            if self.stats["service_start_time"]
            else 0
        )

        return {
            "uptime_seconds": uptime,
            "total_interactions": self.stats["total_interactions"],
            "successful_interactions": self.stats["successful_interactions"],
            "failed_interactions": self.stats["failed_interactions"],
            "success_rate": (
                self.stats["successful_interactions"]
                / max(self.stats["total_interactions"], 1)
            ),
            "average_total_time": self.stats["average_total_time"],
            "average_breakdown_times": self.stats["average_times"].copy(),
            "interactions_per_hour": (
                self.stats["total_interactions"] / max(uptime / 3600, 1 / 3600)
            ),
        }


# Convenience functions
def create_voice_pipeline_orchestrator(
    audio_infrastructure: UnifiedAudioInfrastructure, ai_supervisor, **kwargs
) -> VoicePipelineOrchestrator:
    """Create and initialize voice pipeline orchestrator"""
    orchestrator = VoicePipelineOrchestrator(
        audio_infrastructure=audio_infrastructure, ai_supervisor=ai_supervisor, **kwargs
    )

    return orchestrator


# Example usage and testing
if __name__ == "__main__":

    async def test_orchestrator():
        """Test the voice pipeline orchestrator"""

        def on_interaction_complete(result: InteractionResult):
            if result.success:
                print(f"  Complete interaction ({result.total_time:.2f}s):")
                print(f"   Wake word: {result.wake_word}")
                print(f"   Command: '{result.user_command}'")
                print(f"   Response: '{result.ai_response[:100]}...'")
                print(f"   Breakdown: {result.breakdown_times}")
            else:
                print(f"  Interaction failed: {result.error_message}")

        def on_state_change(old_state: PipelineState, new_state: PipelineState):
            print(f"Pipeline state: {old_state.value} -> {new_state.value}")

        try:
            from .audio_infrastructure import get_kinect_audio_infrastructure
            from ...core.supervisor import AISupervisor  # Your AI supervisor

            print("Creating audio infrastructure...")
            audio_infra = get_kinect_audio_infrastructure()

            print("Creating AI supervisor...")
            ai_supervisor = AISupervisor()  # Your configuration

            print("Creating voice pipeline orchestrator...")
            orchestrator = create_voice_pipeline_orchestrator(
                audio_infrastructure=audio_infra,
                ai_supervisor=ai_supervisor,
                on_interaction_complete=on_interaction_complete,
                on_state_change=on_state_change,
            )

            # Initialize and start
            if await orchestrator.initialize():
                print("Orchestrator initialized")

                if audio_infra.start_capture():
                    print("Audio infrastructure started")

                    if await orchestrator.start_pipeline():
                        print("Voice pipeline started")
                        print("Say your wake word and give commands...")

                        # Monitor pipeline
                        while True:
                            await asyncio.sleep(10)
                            status = orchestrator.get_status()
                            metrics = orchestrator.get_performance_metrics()
                            print(
                                f"Status: {status['pipeline']['state']} | "
                                f"Interactions: {metrics['total_interactions']} | "
                                f"Success rate: {metrics['success_rate']:.2%}"
                            )

        except KeyboardInterrupt:
            print("\n Stopping...")
        except Exception as e:
            print(f"Error: {e}")
            import traceback

            traceback.print_exc()
        finally:
            if "orchestrator" in locals():
                await orchestrator.stop_pipeline()
            if "audio_infra" in locals():
                audio_infra.shutdown()
            print("Done.")

    if __name__ == "__main__":
        asyncio.run(test_orchestrator())
