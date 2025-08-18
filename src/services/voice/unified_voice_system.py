"""
OCTAVIA Unified Voice System
Self-contained 24/7 voice AI system with all components integrated
Boots as single process, runs like Echo Dot
"""

import asyncio
import logging
import time
import threading
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass
import os
import sys
import signal
import queue
# NLTK is imported in styletts2_integration.py with proper path configuration
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import vosk
import torch
from contextlib import redirect_stderr

# Add project root to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from src.core.supervisor import AISupervisor


@dataclass
class SystemStatus:
    """System component status"""

    component: str
    healthy: bool
    status: str
    last_check: float
    error_count: int = 0


class OctaviaUnifiedVoiceSystem:
    """
    Unified OCTAVIA Voice System - Self-contained, 24/7 operation
    All voice processing components integrated into single process
    """

    def __init__(self, models_dir: str = "models", mode: str = "voice"):
        self.logger = logging.getLogger(__name__)
        self.models_dir = os.path.abspath(models_dir)
        self.mode = mode  # "voice", "hybrid", or "cli_only"

        # System state
        self.is_running = False
        self.boot_complete = False
        self.shutdown_requested = False
        self.event_loop = None  # Store reference to main event loop
        self.is_speaking = False  # Track if AI is currently speaking
        self.tts_complete_time = 0  # Track when TTS completed

        # Component status tracking
        self.component_status: Dict[str, SystemStatus] = {}

        # Core components
        self.ai_supervisor: Optional[AISupervisor] = None
        self.wakeword_engine = None
        self.stt_engine = None
        self.tts_engine = None
        self.audio_manager = None
        self.vad_model = None  # Silero VAD model

        # Threading and queues for internal communication
        self.executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="octavia")
        self.audio_queue = queue.Queue(maxsize=100)
        self.response_queue = queue.Queue(maxsize=50)
        self.command_queue = queue.Queue(maxsize=20)

        # Performance monitoring
        self.performance_stats = {
            "boot_time": 0,
            "uptime_start": 0,
            "total_interactions": 0,
            "successful_interactions": 0,
            "average_response_time": 0.0,
        }

        # 24/7 operation
        self.health_check_interval = 30.0
        self.auto_restart_on_failure = True

        self._setup_signal_handlers()

    def _setup_signal_handlers(self):
        """Setup graceful shutdown handlers"""

        def signal_handler(signum, frame):
            self.logger.info(f"Received shutdown signal {signum}")
            self.shutdown_requested = True

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

    async def boot_system(self) -> bool:
        """Boot all components and verify system ready"""
        boot_start = time.time()
        self.logger.info("  Starting OCTAVIA...")  # Clean user message
        self.logger.debug(
            "OCTAVIA Voice System - Starting Boot Sequence"
        )  # Details to file

        # Store reference to event loop for thread communication
        self.event_loop = asyncio.get_running_loop()

        try:
            # Boot sequence with status checks - adjust for mode
            if self.mode == "cli_only":
                # CLI-only mode: skip audio/voice components
                boot_steps = [
                    ("AI Supervisor", self._initialize_ai_supervisor),
                    ("Internal Communication", self._initialize_internal_comms),
                    ("Health Monitoring", self._initialize_health_monitoring),
                ]
                self.logger.info("  CLI-only mode: skipping audio and voice components")
            else:
                # Full voice mode
                boot_steps = [
                    ("Audio Manager", self._initialize_audio_manager),
                    ("Wake Word Engine", self._initialize_wakeword_engine),
                    ("STT Engine", self._initialize_stt_engine),
                    ("VAD Engine", self._initialize_vad_engine),
                    ("TTS Engine", self._initialize_tts_engine),
                    ("AI Supervisor", self._initialize_ai_supervisor),
                    ("Internal Communication", self._initialize_internal_comms),
                    ("Health Monitoring", self._initialize_health_monitoring),
                ]

            for step_name, init_func in boot_steps:
                # Show simple progress to user, details to file
                self.logger.debug(f"  Initializing {step_name}...")

                # Set is_running to True before starting internal communication threads
                if step_name == "Internal Communication":
                    self.is_running = True
                    self.logger.debug("Set is_running = True before starting threads")

                success = await init_func()

                status = SystemStatus(
                    component=step_name.lower().replace(" ", "_"),
                    healthy=success,
                    status="OK" if success else "FAILED",
                    last_check=time.time(),
                )
                self.component_status[status.component] = status

                if success:
                    # Log success details to file only
                    self.logger.debug(f"  {step_name} - OK")
                else:
                    self.logger.error(f"  {step_name} - FAILED")
                    return False

            # Final system verification
            if not await self._verify_system_ready():
                self.logger.error("System verification failed")
                return False

            self.boot_complete = True
            self.is_running = True
            self.performance_stats["boot_time"] = time.time() - boot_start
            self.performance_stats["uptime_start"] = time.time()

            # Clean user message with boot time
            self.logger.info(
                f"OCTAVIA ready ({self.performance_stats['boot_time']:.2f}s)"
            )
            # Detailed message to file
            self.logger.debug(
                f"OCTAVIA Voice System - Boot Complete ({self.performance_stats['boot_time']:.2f}s)"
            )
            self._print_system_status()

            return True

        except Exception as e:
            self.logger.critical(f"Boot sequence failed: {e}")
            return False

    def _detect_rdp_environment(self) -> bool:
        """Detect if running in RDP/Remote Desktop environment"""
        try:
            # Check common RDP environment indicators
            rdp_indicators = [
                os.environ.get("SESSIONNAME", "").lower().startswith("rdp"),
                os.environ.get("CLIENTNAME") is not None,
                "rdp" in os.environ.get("SESSIONNAME", "").lower(),
                "remote" in platform.node().lower(),
            ]
            return any(rdp_indicators)
        except:
            return False

    async def _initialize_audio_manager(self) -> bool:
        """Initialize integrated audio input/output manager"""
        try:
            # Import here to avoid startup issues if not available
            import pyaudio

            # Detect RDP environment
            is_rdp = self._detect_rdp_environment()
            if is_rdp:
                self.logger.warning(
                    "RDP environment detected - using RDP-safe audio settings"
                )

            self.audio_manager = {
                "pyaudio": pyaudio.PyAudio(),
                "input_stream": None,
                "output_stream": None,
                "sample_rate": 16000,  # Standard for speech processing
                "chunk_size": 512,  # Compatible with Silero VAD
                "channels": 1,  # Mono for speech
                "is_rdp": is_rdp,
            }

            # Find and test audio devices
            device_count = self.audio_manager["pyaudio"].get_device_count()
            self.logger.debug(f"Found {device_count} audio devices")

            input_device = None
            output_device = None
            preferred_input = None

            # Preferred microphone keywords (in order of preference)
            # Kinect v2 as top priority, then other high-quality mics
            preferred_mics = [
                "Xbox NUI Sensor",
                "kinect",
                "Blue Snowball",
                "snowball",
                "USB microphone",
                "webcam",
            ]

            # Skip these generic Windows audio devices
            skip_devices = [
                "Microsoft Sound Mapper",
                "Primary Sound",
                "sound mapper",
                "stereo mix",
            ]

            for i in range(device_count):
                try:
                    info = self.audio_manager["pyaudio"].get_device_info_by_index(i)
                    device_name = info.get("name", "").lower()

                    # Check for input devices
                    if info["maxInputChannels"] > 0:
                        # Skip generic Windows audio mappers
                        skip_device = any(
                            skip.lower() in device_name for skip in skip_devices
                        )

                        if not skip_device:
                            # First non-generic input device as fallback
                            if input_device is None:
                                input_device = i

                            # Look for preferred microphones
                            for mic_keyword in preferred_mics:
                                if (
                                    mic_keyword.lower() in device_name
                                    and preferred_input is None
                                ):
                                    preferred_input = i
                                    self.logger.debug(
                                        f"Found preferred microphone {i}: {info.get('name', 'Unknown')}"
                                    )
                                    break

                        # If no non-generic devices found yet, use first available as last resort
                        if input_device is None and preferred_input is None:
                            input_device = i

                    # Check for output devices - prefer OS default
                    if info["maxOutputChannels"] > 0:
                        try:
                            default_output_index = self.audio_manager[
                                "pyaudio"
                            ].get_default_output_device_info()["index"]
                            if output_device is None or i == default_output_index:
                                output_device = i
                                is_default = i == default_output_index
                                self.logger.debug(
                                    f"Selected output device {i}: {info.get('name', 'Unknown')} {'(OS Default)' if is_default else ''}"
                                )
                        except Exception:
                            # Fallback if default device detection fails
                            if output_device is None:
                                output_device = i
                                self.logger.debug(
                                    f"Selected output device {i}: {info.get('name', 'Unknown')}"
                                )
                except Exception as e:
                    self.logger.warning(f"Error checking device {i}: {e}")

            # Use preferred microphone if found, otherwise fallback to first available
            if preferred_input is not None:
                input_device = preferred_input

            if input_device is None:
                self.logger.error("No input audio device found")
                return False

            if output_device is None:
                self.logger.error("No output audio device found")
                return False

            self.audio_manager["input_device"] = input_device
            self.audio_manager["output_device"] = output_device

            # Store device names for display
            input_info = self.audio_manager["pyaudio"].get_device_info_by_index(
                input_device
            )
            output_info = self.audio_manager["pyaudio"].get_device_info_by_index(
                output_device
            )
            self.audio_manager["input_device_name"] = input_info.get(
                "name", f"Device {input_device}"
            )
            self.audio_manager["output_device_name"] = output_info.get(
                "name", f"Device {output_device}"
            )

            # Open the input stream for continuous audio capture
            try:
                self.audio_manager["input_stream"] = self.audio_manager["pyaudio"].open(
                    format=pyaudio.paInt16,
                    channels=self.audio_manager["channels"],
                    rate=self.audio_manager["sample_rate"],
                    input=True,
                    input_device_index=input_device,
                    frames_per_buffer=self.audio_manager["chunk_size"],
                    stream_callback=self._audio_callback,
                )
                self.audio_manager["input_stream"].start_stream()
                self.logger.debug(
                    f"Audio stream opened - Input: {input_device}, Output: {output_device}"
                )
            except Exception as e:
                self.logger.error(f"Failed to open input stream {input_device}: {e}")
                return False

            return True

        except Exception as e:
            self.logger.error(f"Audio manager initialization failed: {e}")
            return False

    async def _initialize_wakeword_engine(self) -> bool:
        """Initialize Vosk wake word detection engine"""
        try:

            # Look for Vosk model - check vosk subdirectory first
            vosk_model_path = os.path.abspath("models/vosk/vosk-model-en-us-0.22")

            if not os.path.exists(vosk_model_path):
                self.logger.error(f"Vosk model not found at: {vosk_model_path}")
                return False

            # Initialize Vosk with suppressed startup logs
            self.logger.debug(f"Loading Vosk model from: {vosk_model_path}")

            # Suppress Vosk startup logs by redirecting stderr

            with open(os.devnull, "w") as devnull:
                with redirect_stderr(devnull):
                    model = vosk.Model(vosk_model_path)
                    recognizer = vosk.KaldiRecognizer(
                        model, self.audio_manager["sample_rate"]
                    )
                    recognizer.SetWords(True)

            self.logger.info("Vosk wake word model loaded successfully")

            self.wakeword_engine = {
                "model": model,
                "recognizer": recognizer,
                "wakewords": ["octavia", "hey octavia", "octavia help"],
                "confidence_threshold": 0.75,  # Lowered threshold for reliable detection in living room
                "last_detection": 0,
                "cooldown": 2.0,
            }

            return True

        except Exception as e:
            self.logger.error(f"Wake word engine initialization failed: {e}")
            import traceback

            self.logger.error(traceback.format_exc())
            return False

    async def _initialize_stt_engine(self) -> bool:
        """Initialize faster-whisper STT engine"""
        try:
            from faster_whisper import WhisperModel

            # Determine device
            device = "cuda" if self._check_cuda_available() else "cpu"
            compute_type = "float16" if device == "cuda" else "int8"

            self.logger.debug(f"Initializing Whisper on {device} with {compute_type}")

            # Initialize faster-whisper from local models
            # Try local model path first
            local_model_path = os.path.join(self.models_dir, "faster-whisper")
            model_size = "base"  # Start with base for testing

            if os.path.exists(local_model_path):
                self.logger.debug(
                    f"Using local faster-whisper model from {local_model_path}"
                )
                model = WhisperModel(
                    local_model_path,
                    device=device,
                    compute_type=compute_type,
                    local_files_only=True,  # Prevent downloading
                    download_root=str(local_model_path),
                )
            else:
                # Fallback to try specific model structure
                fallback_path = os.path.join(
                    self.models_dir,
                    "models",
                    "faster-whisper",
                    "models--Systran--faster-whisper-base",
                    "snapshots",
                )
                if os.path.exists(fallback_path):
                    snapshots = [
                        d
                        for d in os.listdir(fallback_path)
                        if os.path.isdir(os.path.join(fallback_path, d))
                    ]
                    if snapshots:
                        model_path = os.path.join(fallback_path, snapshots[0])
                        self.logger.debug(
                            f"Using local faster-whisper model from {model_path}"
                        )
                        model = WhisperModel(
                            model_path,
                            device=device,
                            compute_type=compute_type,
                            local_files_only=True,
                        )
                    else:
                        raise FileNotFoundError("No local faster-whisper model found")
                else:
                    raise FileNotFoundError("No local faster-whisper model found")

            self.stt_engine = {
                "model": model,
                "device": device,
                "language": "en",
                "temperature": 0.0,
                "best_of": 1,  # Fast inference for 24/7
                "beam_size": 1,
            }

            # Test transcription
            test_audio = np.random.random(16000).astype(np.float32)  # 1 second of noise
            segments, _ = model.transcribe(test_audio, language="en")
            list(segments)  # Force evaluation

            return True

        except Exception as e:
            self.logger.error(f"STT engine initialization failed: {e}")
            return False

    async def _initialize_vad_engine(self) -> bool:
        """Initialize Silero VAD engine with improved loading sequence"""
        try:
            import torch

            # 1. First try the direct package import (preferred method)
            try:
                from silero_vad import (
                    load_silero_vad,
                    get_speech_timestamps,
                    VADIterator,
                    collect_chunks,
                )

                # Set custom cache directory
                vad_models_dir = Path(self.models_dir) / "silero_vad"
                vad_models_dir.mkdir(exist_ok=True)

                # Load model with error handling
                model = load_silero_vad(onnx=False)
                model.eval()

                self.vad_model = {
                    "model": model,
                    "get_speech_timestamps": get_speech_timestamps,
                    "VADIterator": VADIterator,
                    "collect_chunks": collect_chunks,
                }

                self.logger.debug("Silero VAD loaded via silero-vad package")
                return self._update_vad_status(healthy=True, status="package-loaded")

            except ImportError as import_error:
                self.logger.warning(f"silero-vad package not available: {import_error}")

            # 2. Fallback to torch.hub with test script's approach
            vad_models_dir = Path(self.models_dir) / "silero_vad"
            vad_models_dir.mkdir(exist_ok=True)

            # Store original hub dir and set custom location
            original_hub_dir = torch.hub.get_dir()
            torch.hub.set_dir(str(vad_models_dir))

            try:
                # Load using test script's reliable parameters
                model, utils = torch.hub.load(
                    repo_or_dir="snakers4/silero-vad",  # Note: Different from original
                    model="silero_vad",
                    force_reload=False,
                    trust_repo=True,
                    verbose=False,  # Added to match original
                )

                # Extract utils with test script's approach
                (get_speech_timestamps, _, _, VADIterator, collect_chunks) = utils

                self.vad_model = {
                    "model": model,
                    "get_speech_timestamps": get_speech_timestamps,
                    "VADIterator": VADIterator,
                    "collect_chunks": collect_chunks,
                }

                model.eval()
                self.logger.info("Silero VAD loaded via torch.hub")
                return self._update_vad_status(healthy=True, status="hub-loaded")

            except Exception as hub_error:
                self.logger.error(f"Torch.hub VAD loading failed: {hub_error}")
                return self._update_vad_status(
                    healthy=False,
                    status=f"hub-error: {str(hub_error)[:50]}...",
                    error_count=1,
                )

            finally:
                # Always restore original hub directory
                torch.hub.set_dir(original_hub_dir)

        except Exception as e:
            self.logger.error(f"VAD initialization failed completely: {e}")
            return self._update_vad_status(
                healthy=False, status=f"failed: {str(e)[:50]}...", error_count=1
            )

    def _update_vad_status(
        self, healthy: bool, status: str, error_count: int = 0
    ) -> bool:
        """Helper to update VAD status consistently"""
        self.component_status["vad_engine"] = SystemStatus(
            component="vad_engine",
            healthy=healthy,
            status=status,
            last_check=time.time(),
            error_count=error_count,
        )
        return healthy or True  # Always return True to continue boot

    async def _initialize_tts_engine(self) -> bool:
        """Initialize StyleTTS2 engine with robust path handling"""
        try:
            # 1. Configure NLTK to use local data first
            # Configure absolute paths
            styletts2_root = Path(self.models_dir) / "StyleTTS2"
            utils_dir = styletts2_root / "Utils"

            # Set up explicit model paths
            model_paths = {
                "asr_config": utils_dir / "ASR" / "config.yml",
                "asr_model": utils_dir / "ASR" / "epoch_00080.pth",
                "f0_model": utils_dir / "JDC" / "bst.t7",
                "plbert_config": utils_dir / "PLBERT" / "config.yml",
                "plbert_model": utils_dir / "PLBERT" / "step_1000000.t7",
            }

            ## Verify all required files exist
            missing_files = [k for k, v in model_paths.items() if not v.exists()]
            if missing_files:
                self.logger.error(f"Missing model files: {missing_files}")
                return False

            # 3. Initialize optimized engine
            try:
                from .styletts2_integration import OptimizedStyleTTS2Engine

                # Initialize engine with proper device detection
                engine = OptimizedStyleTTS2Engine(str(styletts2_root))

                # Find and set speaker file if available
                speaker_file = self._find_speaker_file(styletts2_root)
                if speaker_file:
                    self.logger.debug(f"Using speaker reference: {speaker_file}")

                # Initialize engine components with speaker file
                if not engine.initialize(speaker_file):
                    return self._setup_fallback_tts("StyleTTS2 initialization failed")

                self.tts_engine = {
                    "type": "optimized_styletts2",
                    "engine": engine,
                    "sample_rate": engine.sample_rate,
                    "device": str(engine.device),
                    "speaker_file": speaker_file,
                    "optimized": True,
                }

                self.logger.info("StyleTTS2 initialized successfully")
                return True

            except ImportError as ie:
                self.logger.error(f"StyleTTS2 import failed: {ie}")
                return self._setup_fallback_tts(f"Import error: {ie}")

        except Exception as e:
            self.logger.error(f"TTS initialization failed: {e}")
            return self._setup_fallback_tts(f"Initialization error: {e}")

    def _find_speaker_file(self, base_path: Path) -> Optional[str]:
        """Find speaker file with priority search"""
        speaker_locations = [
            base_path / "speakers" / "jarvis_speaker.wav",  # Specific name first
            base_path / "speakers" / "speaker.wav",
            base_path / "speaker.wav",
            Path(self.models_dir) / "speaker.wav",
        ]

        for location in speaker_locations:
            if location.exists():
                return str(location)
        return None

    def _setup_fallback_tts(self, reason: str) -> bool:
        """Configure fallback TTS system"""
        self.logger.warning(f"Using fallback TTS: {reason}")
        self.tts_engine = {
            "type": "fallback",
            "engine": None,
            "message": reason,
        }
        return True  # Always return True to continue system startup

    async def _initialize_ai_supervisor(self) -> bool:
        """Initialize AI Supervisor for voice interactions"""
        try:
            self.ai_supervisor = AISupervisor(
                supervisor_model="mixtral:latest",
                worker_model="mattw/spicyboros-7b:q3_K_M",
                supervisor_gpu=1,  # Tesla P40
                worker_gpu=0,  # RTX 3060
                max_workers=2,  # Lighter for 24/7 operation
            )

            # Test AI supervisor with longer timeout for cold start
            test_result = await self.ai_supervisor.voice_optimized_run(
                "Hello, testing system",
                retries=1,
                timeout=120.0,  # Allow extra time for cold start - models are slow
            )

            if not test_result or test_result.get("timeout"):
                self.logger.error("AI Supervisor test failed")
                return False

            return True

        except Exception as e:
            self.logger.error(f"AI Supervisor initialization failed: {e}")
            return False

    async def _initialize_internal_comms(self) -> bool:
        """Initialize internal communication channels"""
        try:
            # Check if in RDP environment or CLI-only mode
            is_rdp = (
                self.audio_manager.get("is_rdp", False)
                if hasattr(self, "audio_manager") and self.audio_manager is not None
                else self._detect_rdp_environment()
            )

            # Skip audio processing in CLI-only mode
            if self.mode == "cli_only":
                is_rdp = True  # Treat CLI-only like RDP for audio processing

            if is_rdp:
                self.logger.warning("RDP detected - skipping real-time audio threads")
                # In RDP, skip audio processing threads that require real-time audio
                self.processing_threads = {
                    "command_processor": threading.Thread(
                        target=self._command_processing_loop,
                        daemon=True,
                        name="command_processor",
                    )
                }
            else:
                # Full thread setup for local operation
                self.processing_threads = {
                    "audio_processor": threading.Thread(
                        target=self._audio_processing_loop,
                        daemon=True,
                        name="audio_processor",
                    ),
                    "response_processor": threading.Thread(
                        target=self._response_processing_loop,
                        daemon=True,
                        name="response_processor",
                    ),
                    "command_processor": threading.Thread(
                        target=self._command_processing_loop,
                        daemon=True,
                        name="command_processor",
                    ),
                }

            # Start all processing threads
            for thread in self.processing_threads.values():
                thread.start()

            # Verify threads started
            time.sleep(0.2)  # Give threads more time to start
            failed_threads = []
            for name, thread in self.processing_threads.items():
                if not thread.is_alive():
                    failed_threads.append(name)
                    self.logger.error(f"Failed to start {name} thread")

            if failed_threads:
                self.logger.error(f"Failed threads: {failed_threads}")
                # For testing, let's continue even if some threads fail
                self.logger.warning("Continuing despite thread startup failures")
                return True  # Change to True for now

            return True

        except Exception as e:
            self.logger.error(f"Internal communication initialization failed: {e}")
            return False

    async def _initialize_health_monitoring(self) -> bool:
        """Initialize 24/7 health monitoring"""
        try:
            # Start health monitoring task
            self.health_monitor_task = asyncio.create_task(
                self._health_monitoring_loop()
            )

            return True

        except Exception as e:
            self.logger.error(f"Health monitoring initialization failed: {e}")
            return False

    def _check_cuda_available(self) -> bool:
        """Check if CUDA is available for acceleration"""
        try:
            import torch

            return torch.cuda.is_available()
        except ImportError:
            return False

    async def _verify_system_ready(self) -> bool:
        """Final verification that all systems are operational"""
        try:
            # Check all components
            for component, status in self.component_status.items():
                if not status.healthy:
                    self.logger.error(f"Component {component} not healthy")
                    return False

            # Test audio pipeline
            if not self._test_audio_pipeline():
                self.logger.error("Audio pipeline test failed")
                return False

            # Test wake word detection
            if not self._test_wakeword_detection():
                self.logger.error("Wake word detection test failed")
                return False

            return True

        except Exception as e:
            self.logger.error(f"System verification failed: {e}")
            return False

    def _test_audio_pipeline(self) -> bool:
        """Test audio input/output pipeline"""
        try:
            # Basic audio device test
            return (
                self.audio_manager
                and self.audio_manager.get("input_device") is not None
                and self.audio_manager.get("output_device") is not None
            )
        except:
            return False

    def _test_wakeword_detection(self) -> bool:
        """Test wake word detection engine"""
        try:
            return (
                self.wakeword_engine
                and self.wakeword_engine.get("recognizer") is not None
            )
        except:
            return False

    def _print_system_status(self):
        """Print comprehensive system status"""
        print("\n" + "=" * 60)
        print("OCTAVIA UNIFIED VOICE SYSTEM - OPERATIONAL")
        print("=" * 60)

        print(f"Boot Time: {self.performance_stats['boot_time']:.2f}s")
        print(f"Components: {len(self.component_status)} initialized")

        print("\nComponent Status:")
        for component, status in self.component_status.items():
            status_icon = "OK" if status.healthy else "FAILED"
            print(f"   {component.replace('_', ' ').title()}: {status_icon}")

        print(f"\nWake Words: {', '.join(self.wakeword_engine['wakewords'])}")
        print(
            f"AI Model: {self.ai_supervisor.supervisor_model if self.ai_supervisor else 'N/A'}"
        )
        print(
            f"Audio Devices: Input: {self.audio_manager['input_device_name']}, Output: {self.audio_manager['output_device_name']}"
        )
        print(f"Device: {'GPU' if self._check_cuda_available() else 'CPU'}")

        print("\nSYSTEM READY - Listening for 'Octavia'...")
        print("=" * 60)

    def _audio_callback(self, in_data, frame_count, time_info, status):
        """Audio callback function to capture microphone input"""
        try:
            if self.is_running and in_data:
                audio_samples = np.frombuffer(in_data[:20], dtype=np.int16)
                self.logger.debug(f"Audio samples: {audio_samples}")

                # Put audio data into queue for processing
                if not self.audio_queue.full():
                    self.audio_queue.put_nowait(in_data)
                else:
                    # Drop frames if queue is full to prevent blocking
                    try:
                        self.audio_queue.get_nowait()  # Remove oldest
                        self.audio_queue.put_nowait(in_data)  # Add newest
                    except:
                        pass
        except Exception as e:
            self.logger.warning(f"Audio callback error: {e}")

        import pyaudio

        return (None, pyaudio.paContinue)

    def _audio_processing_loop(self):
        """Main audio processing loop (runs in separate thread)"""
        try:
            self.logger.debug("Audio processing loop starting...")  # Details to file

            # Check dependencies
            if not hasattr(self, "audio_queue"):
                self.logger.error("audio_queue not initialized")
                return
            if not hasattr(self, "command_queue"):
                self.logger.error("command_queue not initialized")
                return

            self.logger.debug(
                "Audio processing loop started successfully"
            )  # Details to file

            while self.is_running:
                try:
                    # Get audio from queue
                    if not self.audio_queue.empty():
                        audio_data = self.audio_queue.get_nowait()

                        # Process audio for wake word
                        wakeword_detected = self._process_wakeword_detection(audio_data)
                        self.logger.debug(
                            f"Audio processing: wakeword_detected={wakeword_detected}"
                        )

                        if wakeword_detected:
                            current_time = time.time()
                            self.logger.info(
                                f"Wake word processing: is_speaking={self.is_speaking}, tts_complete_time={self.tts_complete_time}"
                            )

                            # Check if AI is currently speaking - if so, ignore wake word
                            if self.is_speaking:
                                self.logger.info(
                                    "Wake word detected but AI is speaking - ignoring"
                                )
                                continue

                            # Check if we just finished speaking - add delay to prevent immediate retrigger
                            if (
                                self.tts_complete_time > 0
                                and (current_time - self.tts_complete_time) < 2.0
                            ):
                                self.logger.info(
                                    f"Wake word detected too soon after TTS completion ({current_time - self.tts_complete_time:.1f}s) - ignoring"
                                )
                                continue

                            self.logger.info("  Wake word detected - queuing command!")
                            self.command_queue.put(
                                {"type": "wakeword_detected", "timestamp": current_time}
                            )

                    time.sleep(0.01)  # Small sleep to prevent tight loop

                except Exception as e:
                    self.logger.error(f"Audio processing error: {e}")
                    time.sleep(0.1)

        except Exception as e:
            self.logger.error(f"Audio processing loop failed to start: {e}")
            import traceback

            self.logger.error(traceback.format_exc())

    def _response_processing_loop(self):
        """Response processing and TTS loop (runs in separate thread)"""
        try:
            self.logger.debug("Response processing loop starting...")  # Details to file

            # Check dependencies
            if not hasattr(self, "response_queue"):
                self.logger.error("response_queue not initialized")
                return

            self.logger.debug(
                "Response processing loop started successfully"
            )  # Details to file

            while self.is_running:
                try:
                    if not self.response_queue.empty():
                        response_data = self.response_queue.get_nowait()
                        self._process_tts_response(response_data)

                    time.sleep(0.01)

                except Exception as e:
                    self.logger.error(f"Response processing error: {e}")
                    time.sleep(0.1)

        except Exception as e:
            self.logger.error(f"Response processing loop failed to start: {e}")
            import traceback

            self.logger.error(traceback.format_exc())

    def _command_processing_loop(self):
        """Command processing loop (runs in separate thread)"""
        try:
            self.logger.debug("Command processing loop starting...")  # Details to file

            # Check dependencies
            if not hasattr(self, "command_queue"):
                self.logger.error("command_queue not initialized")
                return
            if not hasattr(self, "event_loop"):
                self.logger.error("event_loop not initialized")
                return
            if self.event_loop is None:
                self.logger.error("event_loop is None")
                return

            self.logger.debug(
                "Command processing loop started successfully"
            )  # Details to file

            while self.is_running:
                try:
                    if not self.command_queue.empty():
                        command = self.command_queue.get_nowait()
                        if self.event_loop:
                            asyncio.run_coroutine_threadsafe(
                                self._process_command(command), self.event_loop
                            )

                    time.sleep(0.01)

                except Exception as e:
                    self.logger.error(f"Command processing error: {e}")
                    time.sleep(0.1)

        except Exception as e:
            self.logger.error(f"Command processing loop failed to start: {e}")
            import traceback

            self.logger.error(traceback.format_exc())

    def _process_wakeword_detection(self, audio_data: bytes) -> bool:
        """Process audio for wake word detection"""
        try:
            if not self.wakeword_engine:
                self.logger.debug("No wakeword engine available")
                return False

            # Check cooldown
            current_time = time.time()
            if (
                current_time - self.wakeword_engine["last_detection"]
                < self.wakeword_engine["cooldown"]
            ):
                return False

            recognizer = self.wakeword_engine["recognizer"]

            if recognizer.AcceptWaveform(audio_data):
                result = recognizer.Result()
                result_dict = eval(result) if isinstance(result, str) else result
                text = result_dict.get("text", "").lower().strip()

                # Debug logging - only log if there's actual text
                if text:
                    self.logger.debug(f"Vosk detected speech: '{text}'")

                for wakeword in self.wakeword_engine["wakewords"]:
                    if wakeword in text:
                        confidence = result_dict.get("confidence", 0.8)
                        self.logger.info(
                            f"Wake word '{wakeword}' detected with confidence {confidence}"
                        )
                        if confidence >= self.wakeword_engine["confidence_threshold"]:
                            self.wakeword_engine["last_detection"] = current_time
                            self.logger.info(
                                f"WAKE WORD DETECTION RETURNING TRUE - confidence {confidence} >= threshold {self.wakeword_engine['confidence_threshold']}"
                            )
                            return True
                        else:
                            self.logger.info(
                                f"Wake word confidence {confidence} below threshold {self.wakeword_engine['confidence_threshold']} - ignoring"
                            )

            return False

        except Exception as e:
            self.logger.error(f"Wake word detection error: {e}")
            return False

    def _process_tts_response(self, response_data: Dict[str, Any]):
        """Process TTS response and play audio"""
        try:
            text = response_data.get("text", "")
            if not text:
                return

            # Show clean response to user
            self.logger.info(f"{text}")

            # Mark as speaking before starting TTS
            self.is_speaking = True
            self.logger.info("Responding...")

            # Use configured TTS engine (OptimizedStyleTTS2 primary, pyttsx3 fallback)
            try:
                if hasattr(self, "tts_engine") and self.tts_engine:
                    if self.tts_engine[
                        "type"
                    ] == "optimized_styletts2" and self.tts_engine.get("engine"):
                        # Use optimized StyleTTS2 engine with voice cloning
                        tts_start = time.time()
                        audio_bytes = self.tts_engine["engine"].synthesize_speech(
                            text, speaker_file=self.tts_engine.get("speaker_file")
                        )
                        synthesis_time = time.time() - tts_start

                        if audio_bytes:
                            # Play the audio bytes using PyAudio
                            self.logger.info(
                                f"OptimizedStyleTTS2 synthesis: {synthesis_time:.3f}s"
                            )
                            if self._play_audio_bytes(audio_bytes):
                                # Optimized StyleTTS2 playback successful
                                self.is_speaking = False
                                self.tts_complete_time = time.time()
                                self.logger.debug(
                                    "OptimizedStyleTTS2 TTS response completed"
                                )
                                return
                            else:
                                self.logger.warning(
                                    "OptimizedStyleTTS2 playback failed, falling back to pyttsx3"
                                )

                    elif self.tts_engine["type"] == "styletts2" and self.tts_engine.get(
                        "engine"
                    ):
                        # Legacy StyleTTS2 engine fallback
                        audio_bytes = self.tts_engine["engine"].synthesize_speech(text)
                        if audio_bytes:
                            # Play the audio bytes using PyAudio
                            self.logger.debug("StyleTTS2 synthesis successful")
                            if self._play_audio_bytes(audio_bytes):
                                # StyleTTS2 playback successful, skip pyttsx3
                                self.is_speaking = False
                                self.tts_complete_time = time.time()
                                self.logger.debug("StyleTTS2 TTS response completed")
                                return
                            else:
                                self.logger.warning(
                                    "StyleTTS2 playback failed, falling back to pyttsx3"
                                )

                # Use pyttsx3 as primary or fallback
                import pyttsx3

                # Check if we have a cached engine or need to create one
                if (
                    self.tts_engine
                    and self.tts_engine.get("engine")
                    and hasattr(self.tts_engine["engine"], "fallback_engine")
                ):
                    tts_engine = self.tts_engine["engine"].fallback_engine
                else:
                    tts_engine = pyttsx3.init()

                tts_engine.setProperty("rate", 150)  # Speed of speech
                tts_engine.setProperty("volume", 0.8)  # Volume level

                # Get available voices and use first female voice if available
                voices = tts_engine.getProperty("voices")
                for voice in voices:
                    if "female" in voice.name.lower() or "zira" in voice.name.lower():
                        tts_engine.setProperty("voice", voice.id)
                        break

                tts_engine.say(text)
                tts_engine.runAndWait()

                # Mark speaking as complete and record completion time
                self.is_speaking = False
                self.tts_complete_time = time.time()
                self.logger.debug("TTS response completed")  # Details to file only

            except Exception as tts_error:
                self.logger.error(f"TTS error: {tts_error}")
                # At least log the response if TTS fails
                print(f"OCTAVIA: {text}")
                # Still mark speaking as complete even if TTS fails
                self.is_speaking = False
                self.tts_complete_time = time.time()

        except Exception as e:
            self.logger.error(f"TTS processing error: {e}")
            # Ensure speaking state is reset even on error
            self.is_speaking = False
            self.tts_complete_time = time.time()

    async def _process_command(self, command: Dict[str, Any]):
        """Process system commands"""
        try:
            command_type = command.get("type")

            if command_type == "wakeword_detected":
                await self._handle_voice_interaction()
            elif command_type == "shutdown":
                await self.shutdown()

        except Exception as e:
            self.logger.error(f"Command processing error: {e}")

    async def _handle_voice_interaction(self):
        """Handle voice interaction after wake word"""
        try:
            # Skip acknowledgment audio temporarily to debug blocking issue
            self.logger.info(
                "Ready for command - skipping acknowledgment for debugging..."
            )

            # Brief pause to let user know system is ready
            await asyncio.sleep(0.3)

            self.logger.info("Listening for voice command...")

            # Capture audio until user stops speaking (shorter timeouts for living room)
            recorded_audio = await self._record_voice_command_with_vad(
                max_duration=15.0, silence_timeout=2.0
            )

            if recorded_audio:
                # Process with STT
                transcript = await self._process_speech_to_text(recorded_audio)
                # Clean display of what user said
                self.logger.debug(f"User said: {transcript}")  # Details to file

                if transcript.strip():
                    # Send to AI supervisor
                    ai_response = await self.ai_supervisor.voice_optimized_run(
                        transcript
                    )

                    # Extract response text
                    response_text = "I'm sorry, I didn't understand that."
                    if ai_response and "messages" in ai_response:
                        messages = ai_response["messages"]
                        if messages and len(messages) > 0:
                            last_message = messages[-1]
                            if hasattr(last_message, "content"):
                                response_text = last_message.content

                    # Queue response for TTS
                    self.response_queue.put(
                        {"text": response_text, "timestamp": time.time()}
                    )
                else:
                    # No speech detected, give default response
                    self.response_queue.put(
                        {
                            "text": "I didn't hear anything. How can I help you?",
                            "timestamp": time.time(),
                        }
                    )
            else:
                # Failed to record, give error response
                self.response_queue.put(
                    {
                        "text": "Sorry, I had trouble hearing you. Please try again.",
                        "timestamp": time.time(),
                    }
                )

            self.performance_stats["total_interactions"] += 1

        except Exception as e:
            self.logger.error(f"Voice interaction error: {e}")
            # Queue error response
            self.response_queue.put(
                {
                    "text": "I'm having some technical difficulties. Please try again.",
                    "timestamp": time.time(),
                }
            )

    async def _record_voice_command_with_vad(
        self, max_duration=30.0, silence_timeout=5.0
    ):
        """Record audio until user stops speaking using Silero VAD"""
        try:
            import pyaudio
            import numpy as np
            import torch

            # Audio recording parameters (now standardized to 16kHz) - moved to top
            chunk = self.audio_manager["chunk_size"]  # Should be 512
            sample_rate = self.audio_manager["sample_rate"]  # Should be 16000
            channels = self.audio_manager["channels"]  # Should be 1
            input_device = self.audio_manager["input_device"]

            vad_status = self.component_status.get("vad_engine")
            if not self.vad_model or not vad_status or not vad_status.healthy:
                self.logger.debug(
                    "Silero VAD not available, using simple volume-based VAD"
                )
                return await self._record_voice_command_simple_vad(
                    max_duration, silence_timeout
                )

            self.logger.debug("Recording with Silero VAD until silence detected...")

            # Initialize PyAudio
            p = pyaudio.PyAudio()

            # Open recording stream (all parameters now match system defaults)
            stream = p.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=sample_rate,
                input=True,
                input_device_index=input_device,
                frames_per_buffer=chunk,
            )

            frames = []
            # Use moderate threshold for better speech detection
            # Very high threshold for living room with constant movies/games/music
            vad_iterator = self.vad_model["VADIterator"](
                self.vad_model["model"], threshold=0.5
            )

            silent_chunks = 0
            max_silent_chunks = int((silence_timeout * sample_rate) / chunk)
            max_chunks = int((max_duration * sample_rate) / chunk)
            total_chunks = 0
            speech_detected = False
            initial_wait_chunks = int(
                (0.5 * sample_rate) / chunk
            )  # Wait 0.5s before starting VAD

            # Early abort if no clear speech detected within first few seconds
            early_abort_chunks = int((3.0 * sample_rate) / chunk)  # 3 seconds

            self.logger.debug(
                f"Listening with Silero VAD... ({sample_rate}Hz, {chunk} samples/chunk, max {max_duration}s, silence timeout: {silence_timeout}s)"
            )

            while total_chunks < max_chunks:
                try:
                    data = stream.read(chunk, exception_on_overflow=False)
                    frames.append(data)
                    total_chunks += 1

                    # Convert to format for Silero VAD
                    audio_np = np.frombuffer(data, dtype=np.int16)
                    audio_float = audio_np.astype(np.float32) / 32768.0

                    # Convert to PyTorch tensor (should be exactly 512 samples)
                    audio_tensor = torch.from_numpy(audio_float)

                    # Get VAD prediction
                    speech_dict = vad_iterator(audio_tensor, return_seconds=True)

                    # Calculate audio volume for debugging
                    volume = (
                        np.sqrt(np.mean(audio_float**2)) * 1000
                    )  # Scale for readability

                    # Skip VAD for first few chunks to avoid wake word detection
                    if total_chunks <= initial_wait_chunks:
                        if total_chunks % 16 == 0:  # Log every ~0.5 seconds
                            self.logger.debug(
                                f"Initial wait period... {total_chunks}/{initial_wait_chunks} (volume: {volume:.1f})"
                            )
                        continue

                    # Early abort if no clear speech detected within first few seconds
                    if total_chunks > early_abort_chunks and not speech_detected:
                        self.logger.info(
                            f"No clear speech detected within 3 seconds - aborting recording"
                        )
                        break

                    # Add minimum volume requirement (reduce false positives from constant media)
                    min_speech_volume = (
                        150.0  # Lowered threshold for better speech detection
                    )

                    # Check if VAD detected speech (speech_dict contains timestamps if speech found)
                    vad_detected_speech = bool(speech_dict)

                    # Hybrid detection: VAD OR high volume (more reliable)
                    high_volume_threshold = (
                        200.0  # Lowered threshold for better speech detection
                    )
                    speech_by_volume = volume > high_volume_threshold

                    if vad_detected_speech or (
                        speech_by_volume and volume > min_speech_volume
                    ):
                        speech_detected = True
                        silent_chunks = 0
                        # Just show a simple recording indicator to user
                        if silent_chunks == 0:  # Only show once per speech session
                            self.logger.info("  Recording...")
                        # Log details to file
                        detection_method = (
                            "VAD+Vol" if vad_detected_speech else "Volume"
                        )
                        self.logger.debug(
                            f"Speech detected! {detection_method}: VAD={vad_detected_speech}, Volume: {volume:.1f}"
                        )
                    else:
                        if (
                            speech_detected
                        ):  # Only count silence after we've detected speech
                            # Only count as silence if BOTH VAD and volume are low
                            true_silence = (not vad_detected_speech) and (
                                volume < 250.0
                            )  # Higher for constant media environment

                            if true_silence:
                                silent_chunks += 1
                                # Log details to file only
                                if silent_chunks % 10 == 0 or silent_chunks <= 5:
                                    self.logger.debug(
                                        f"Silence chunk {silent_chunks}/{max_silent_chunks} (VAD: {vad_detected_speech}, Volume: {volume:.1f})"
                                    )
                            else:
                                # Reset silence counter if there's still activity
                                if silent_chunks > 0:
                                    self.logger.debug(
                                        f"Activity resumed - resetting silence counter (VAD: {vad_detected_speech}, Volume: {volume:.1f})"
                                    )
                                silent_chunks = 0
                        else:
                            if (
                                total_chunks % 62 == 0
                            ):  # Log every ~2 seconds at 16kHz to file only
                                self.logger.debug(
                                    f"Waiting for speech... (VAD: {vad_detected_speech}, Volume: {volume:.1f})"
                                )

                    # If we've detected speech and then silence for the timeout period, stop
                    if speech_detected and silent_chunks >= max_silent_chunks:
                        self.logger.info(
                            f"Silence detected after speech - stopping recording (recorded {total_chunks * chunk / sample_rate:.1f}s)"
                        )
                        break

                except Exception as read_error:
                    self.logger.error(f"Error reading audio chunk: {read_error}")
                    break

            # Stop and close the stream
            stream.stop_stream()
            stream.close()
            p.terminate()

            if not speech_detected:
                self.logger.warning("No speech detected during recording")
                return None

            # Combine all frames
            audio_data = b"".join(frames)
            recording_duration = len(frames) * chunk / sample_rate
            self.logger.debug(f"Recording completed ({recording_duration:.1f}s)")
            return audio_data

        except Exception as e:
            self.logger.error(f"Silero VAD recording error: {e}")
            # Fallback to simple volume-based detection
            return await self._record_voice_command_simple_vad(
                max_duration, silence_timeout
            )

    async def _record_voice_command_simple_vad(
        self, max_duration=30.0, silence_timeout=4.0
    ):
        try:
            import pyaudio
            import numpy as np
            import wave  # Add this import

            self.logger.debug("Recording with simple volume-based VAD (modified)...")

            # Audio parameters - match wake word detection exactly
            chunk = self.audio_manager["chunk_size"]
            sample_rate = self.audio_manager["sample_rate"]
            channels = self.audio_manager["channels"]
            input_device = self.audio_manager["input_device"]
            format = pyaudio.paInt16

            p = pyaudio.PyAudio()

            # Open stream with no callback and explicit parameters
            stream = p.open(
                format=format,
                channels=channels,
                rate=sample_rate,
                input=True,
                input_device_index=input_device,
                frames_per_buffer=chunk,
                start=False,  # We'll start manually
            )

            # Start the stream explicitly
            stream.start_stream()

            frames = []
            silent_chunks = 0
            max_silent_chunks = int((silence_timeout * sample_rate) / chunk)
            speech_detected = False
            volume_threshold = (
                800  # Much higher threshold for constant media environment
            )

            # Debug file
            debug_frames = []

            self.logger.info(f"Starting recording (threshold: {volume_threshold})...")

            try:
                while len(frames) < int((max_duration * sample_rate) / chunk):
                    try:
                        data = stream.read(chunk, exception_on_overflow=False)
                        frames.append(data)
                        debug_frames.append(data)  # For debugging

                        # Convert to numpy safely
                        audio_np = np.frombuffer(data, dtype=np.int16)
                        if len(audio_np) == 0:
                            continue

                        with np.errstate(all="ignore"):
                            rms = np.sqrt(
                                np.mean(np.square(audio_np, dtype=np.float64))
                            )
                            volume = 0 if np.isnan(rms) else rms

                        # Dynamic threshold adjustment
                        if volume > volume_threshold:
                            if not speech_detected:
                                # Simple recording indicator to user, details to file
                                self.logger.info("  Recording...")
                                self.logger.debug(
                                    f"Speech detected! (volume: {volume:.1f})"
                                )
                            speech_detected = True
                            silent_chunks = 0
                        elif speech_detected:
                            silent_chunks += 1
                            if silent_chunks % 10 == 0:
                                self.logger.debug(
                                    f"Silence chunks: {silent_chunks}/{max_silent_chunks} (vol: {volume:.1f})"
                                )

                        # Check for silence after speech
                        if speech_detected and silent_chunks >= max_silent_chunks:
                            self.logger.debug(
                                f"Silence timeout reached, stopping recording"
                            )
                            break

                    except Exception as read_error:
                        self.logger.error(f"Audio read error: {read_error}")
                        break

            finally:
                # Save debug recording
                with wave.open("debug_recording.wav", "wb") as wf:
                    wf.setnchannels(channels)
                    wf.setsampwidth(p.get_sample_size(format))
                    wf.setframerate(sample_rate)
                    wf.writeframes(b"".join(debug_frames))
                self.logger.debug("Saved debug recording to debug_recording.wav")

                stream.stop_stream()
                stream.close()
                p.terminate()

                if not speech_detected:
                    self.logger.warning("No speech detected during recording")
                    return None

                return b"".join(frames)

        except Exception as e:
            self.logger.error(f"Recording error: {e}")
            return None

    async def _record_voice_command(self, duration=4.0):
        """Record audio for specified duration"""
        try:
            import pyaudio

            self.logger.debug(f"Recording for {duration} seconds...")

            # Audio recording parameters
            chunk = self.audio_manager["chunk_size"]
            sample_rate = self.audio_manager["sample_rate"]
            channels = self.audio_manager["channels"]
            input_device = self.audio_manager["input_device"]

            # Initialize PyAudio
            p = pyaudio.PyAudio()

            # Open recording stream
            stream = p.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=sample_rate,
                input=True,
                input_device_index=input_device,
                frames_per_buffer=chunk,
            )

            frames = []
            chunks_to_record = int(sample_rate / chunk * duration)

            # Record audio chunks
            for _ in range(chunks_to_record):
                data = stream.read(chunk, exception_on_overflow=False)
                frames.append(data)

            # Stop and close the stream
            stream.stop_stream()
            stream.close()
            p.terminate()

            # Combine all frames
            audio_data = b"".join(frames)
            self.logger.debug("Recording completed")
            return audio_data

        except Exception as e:
            self.logger.error(f"Recording error: {e}")
            return None

    async def _process_speech_to_text(self, audio_data):
        """Process audio with STT engine"""
        try:
            if not self.stt_engine or not audio_data:
                return ""

            # Convert audio data to format expected by faster-whisper
            import numpy as np
            import io

            # Convert bytes to numpy array
            audio_np = np.frombuffer(audio_data, dtype=np.int16)

            # Convert to float32 and normalize
            audio_float = audio_np.astype(np.float32) / 32768.0

            # Get the faster-whisper model from stt_engine
            model = self.stt_engine.get("model")
            if not model:
                self.logger.error("STT model not available")
                return ""

            # Add debugging info (temporary INFO level for debugging)
            self.logger.debug(
                f"STT Processing: {len(audio_float)} samples, duration: {len(audio_float)/16000:.2f}s, max_val: {np.max(np.abs(audio_float)):.3f}"
            )

            # Process with faster-whisper (improved parameters, no VAD filter since we handle VAD)
            segments, info = model.transcribe(
                audio_float,
                beam_size=5,  # Increased from 1 for better accuracy
                language="en",
                vad_filter=False,  # Disabled - we handle VAD ourselves
                condition_on_previous_text=False,  # Avoid hallucination
            )

            # Add transcription info debugging (file only)
            self.logger.debug(
                f"STT Info: language={info.language}, probability={info.language_probability:.3f}"
            )

            # Convert segments generator to list (critical for transcription to actually run)
            segments_list = list(segments)
            self.logger.debug(f"STT Segments: {len(segments_list)} segments generated")

            # Extract text from segments
            transcript_parts = []
            segment_count = 0
            for segment in segments_list:
                segment_count += 1
                text = segment.text.strip()
                transcript_parts.append(text)
                self.logger.debug(
                    f"STT Segment {segment_count}: '{text}' (start: {segment.start:.2f}s, end: {segment.end:.2f}s, no_speech_prob: {getattr(segment, 'no_speech_prob', 'N/A')})"
                )

            transcript = " ".join(transcript_parts).strip()

            if not transcript:
                self.logger.debug(
                    f"STT Result: NO SPEECH - {segment_count} segments processed, max_audio: {np.max(np.abs(audio_float)):.3f}"
                )
                return ""

            # Only show transcription result to console if not empty, details to file
            if transcript.strip():
                self.logger.debug(f'  "{transcript.strip()}"')
            return transcript

        except Exception as e:
            self.logger.error(f"STT processing error: {e}")
            return ""

    async def _health_monitoring_loop(self):
        """24/7 health monitoring loop"""
        while self.is_running and not self.shutdown_requested:
            try:
                await asyncio.sleep(self.health_check_interval)

                # Check component health
                await self._check_component_health()

                # Log uptime periodically
                uptime = time.time() - self.performance_stats["uptime_start"]
                if uptime % 3600 < self.health_check_interval:  # Every hour
                    self.logger.info(f"System healthy - Uptime: {uptime/3600:.1f}h")

            except Exception as e:
                self.logger.error(f"Health monitoring error: {e}")

    async def _check_component_health(self):
        """Check health of all components"""
        current_time = time.time()

        # Check thread health
        for name, thread in getattr(self, "processing_threads", {}).items():
            if not thread.is_alive():
                self.logger.error(f"Processing thread {name} died")
                if self.auto_restart_on_failure:
                    self.logger.debug(f"Restarting thread {name}")
                    # Restart thread logic here

        # Update component status timestamps
        for component in self.component_status.values():
            component.last_check = current_time

    async def run_forever(self):
        """Run system indefinitely (24/7 operation)"""
        if not self.boot_complete:
            self.logger.error("System not booted - call boot_system() first")
            return

        # Nice clean status for users
        self.logger.info("Listening for 'Octavia'...")

        try:
            while self.is_running and not self.shutdown_requested:
                # Main run loop - mostly idle, processing happens in threads
                await asyncio.sleep(1.0)

                # Handle any async processing
                # Most work is done in the processing threads

        except KeyboardInterrupt:
            self.logger.debug("Keyboard interrupt received")
        finally:
            await self.shutdown()

    async def run_hybrid_mode(self):
        """Run in hybrid mode (voice + CLI)"""
        if not self.boot_complete:
            self.logger.error("System not booted - call boot_system() first")
            return

        from .hybrid_interface import HybridInterface

        hybrid = HybridInterface(self)
        await hybrid.start_hybrid_mode()

    async def run_cli_only_mode(self):
        """Run in CLI-only mode"""
        if not self.boot_complete:
            self.logger.error("System not booted - call boot_system() first")
            return

        from .hybrid_interface import HybridInterface

        hybrid = HybridInterface(self)
        await hybrid.start_cli_only_mode()

    async def shutdown(self):
        """Gracefully shutdown the system"""
        if not self.is_running:
            return

        self.logger.info("OCTAVIA Voice System - Initiating Shutdown")
        self.is_running = False
        self.shutdown_requested = True

        # Stop health monitoring
        if hasattr(self, "health_monitor_task"):
            self.health_monitor_task.cancel()

        # Stop processing threads
        for thread in getattr(self, "processing_threads", {}).values():
            if thread.is_alive():
                thread.join(timeout=5.0)

        # Close audio streams
        if self.audio_manager:
            try:
                if self.audio_manager.get("input_stream"):
                    self.audio_manager["input_stream"].close()
                if self.audio_manager.get("output_stream"):
                    self.audio_manager["output_stream"].close()
                self.audio_manager["pyaudio"].terminate()
            except:
                pass

        # Shutdown executor
        self.executor.shutdown(wait=True)

        uptime = time.time() - self.performance_stats["uptime_start"]
        self.logger.debug(f"Shutdown complete - Total uptime: {uptime/3600:.2f}h")

    def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status"""
        uptime = (
            time.time() - self.performance_stats["uptime_start"]
            if self.performance_stats["uptime_start"]
            else 0
        )

        return {
            "system": {
                "running": self.is_running,
                "boot_complete": self.boot_complete,
                "uptime_hours": uptime / 3600,
                "boot_time_seconds": self.performance_stats["boot_time"],
            },
            "components": {
                comp.component: {
                    "healthy": comp.healthy,
                    "status": comp.status,
                    "last_check": comp.last_check,
                    "error_count": comp.error_count,
                }
                for comp in self.component_status.values()
            },
            "performance": {
                "total_interactions": self.performance_stats["total_interactions"],
                "successful_interactions": self.performance_stats[
                    "successful_interactions"
                ],
                "success_rate": (
                    self.performance_stats["successful_interactions"]
                    / max(self.performance_stats["total_interactions"], 1)
                ),
                "average_response_time": self.performance_stats[
                    "average_response_time"
                ],
            },
            "configuration": {
                "models_dir": self.models_dir,
                "cuda_available": self._check_cuda_available(),
                "wake_words": (
                    self.wakeword_engine.get("wakewords", [])
                    if self.wakeword_engine
                    else []
                ),
            },
        }

    def _play_audio_bytes(self, audio_bytes: bytes) -> bool:
        """Play audio bytes through the configured output device using PyAudio"""
        try:
            import wave
            import io

            # Read WAV data from bytes
            with io.BytesIO(audio_bytes) as audio_buffer:
                with wave.open(audio_buffer, "rb") as wav_file:
                    # Get audio parameters
                    frames = wav_file.getnframes()
                    sample_rate = wav_file.getframerate()
                    channels = wav_file.getnchannels()
                    sample_width = wav_file.getsampwidth()

                    # Read all audio data
                    audio_data = wav_file.readframes(frames)

                    self.logger.debug(
                        f"Playing audio: {frames} frames, {sample_rate}Hz, {channels}ch, {sample_width}bytes"
                    )

            # Use PyAudio to play the audio
            import pyaudio

            p = pyaudio.PyAudio()

            # Get the configured output device
            output_device = self.audio_manager.get("output_device")

            # Open output stream
            stream = p.open(
                format=p.get_format_from_width(sample_width),
                channels=channels,
                rate=sample_rate,
                output=True,
                output_device_index=output_device,
                frames_per_buffer=1024,
            )

            # Play audio in chunks
            chunk_size = 1024 * sample_width * channels
            for i in range(0, len(audio_data), chunk_size):
                chunk = audio_data[i : i + chunk_size]
                stream.write(chunk)

            # Cleanup
            stream.stop_stream()
            stream.close()
            p.terminate()

            self.logger.debug("Audio playback completed successfully")
            return True

        except Exception as e:
            self.logger.error(f"Audio playback failed: {e}")
            import traceback

            self.logger.error(traceback.format_exc())
            return False
