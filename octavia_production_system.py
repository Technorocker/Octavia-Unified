#!/usr/bin/env python3
"""
OCTAVIA Production Voice AI System
Enterprise-grade 24/7 voice assistant with:
- AI Engine with hot model loading for sub-3 second responses
- Enhanced voice orchestrator with beamforming and confidence scoring
- Kinect audio infrastructure with room optimization
- Professional dashboard with real-time monitoring
- GPU optimization for Tesla P40 + RTX 3060 architecture
"""

import asyncio
import logging
import time
import sys
import os
import signal
from typing import Dict, Any
from dataclasses import dataclass
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from src.core.config_utils import get_confidence_threshold

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Clear problematic cached environment variables and load from .env
if "HOME_ASSISTANT_URL" in os.environ and os.environ["HOME_ASSISTANT_URL"].startswith(
    "http://"
):
    del os.environ["HOME_ASSISTANT_URL"]
load_dotenv()

# Set AI Engine configuration
os.environ.setdefault(
    "OCTAVIA_SUPERVISOR_MODEL", "deepseek-coder-v2:16b-lite-instruct-q5_K_M"
)
os.environ.setdefault("OCTAVIA_MAX_RESPONSE_TIME", "5.0")  # Target 5 seconds max
os.environ.setdefault("OCTAVIA_ENABLE_PRELOAD", "true")

# CRITICAL: Set NLTK data path BEFORE any imports that might use NLTK
nltk_data_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "models", "StyleTTS2", "nltk_data")
)
if os.path.exists(nltk_data_path):
    os.environ["NLTK_DATA"] = nltk_data_path
    print(f"[NLTK] Set NLTK_DATA environment variable to: {nltk_data_path}")
else:
    print(f"[NLTK] Warning: NLTK data path not found: {nltk_data_path}")

# Import all voice system components
from src.services.voice.audio_infrastructure import get_kinect_audio_infrastructure
from src.services.voice.enhanced_voice_orchestrator import (
    create_enhanced_voice_orchestrator,
)
from src.frontend.voice_dashboard import create_voice_dashboard
from src.services.ai.ai_engine import create_ai_engine
from src.services.performance.gpu_optimizer import (
    create_gpu_optimizer,
    get_rtx3060_config,
)
from src.services.reliability.error_recovery import create_error_recovery_system

# Setup enterprise-grade logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("octavia_production.log"),
        logging.FileHandler("octavia_errors.log", encoding="utf-8"),
    ],
)

# Enable debug logging for wake word detection to troubleshoot
logging.getLogger("src.services.voice.wakeword_integration").setLevel(logging.DEBUG)

# Specialized loggers
system_logger = logging.getLogger("OCTAVIA.System")
audio_logger = logging.getLogger("OCTAVIA.Audio")
voice_logger = logging.getLogger("OCTAVIA.Voice")
dashboard_logger = logging.getLogger("OCTAVIA.Dashboard")


@dataclass
class ProductionConfig:
    """Production system configuration"""

    # Audio settings optimized for high-end hardware (64GB RAM, NVMe, Ryzen 9 5850x)
    audio_sample_rate: int = 16000
    audio_channels: int = 1
    audio_chunk_size: int = (
        4000  # 250ms for faster wake word detection (like simple system)
    )
    audio_buffer_duration: float = 30.0  # Larger buffer for high-end system

    # Wake word settings (your proven values - match simple system)
    wake_words: list = None
    wake_word_confidence: float = None  # Use centralized config
    wake_word_timeout: float = 5.0

    # STT settings with caching
    stt_model: str = "large-v3-turbo"
    max_recording_duration: float = 15.0
    silence_timeout: float = 2.0
    cache_enabled: bool = True
    vad_enabled: bool = True

    # Dashboard settings
    dashboard_enabled: bool = False  # Toggle dashboard on/off
    dashboard_port: int = 4007
    dashboard_host: str = "localhost"
    auto_open_browser: bool = False

    # Performance settings optimized for Ryzen 9 5850x (16 cores)
    max_workers: int = 12  # Utilize more CPU cores
    health_check_interval: float = 15.0  # More frequent monitoring
    auto_recovery_enabled: bool = True

    def __post_init__(self):
        if self.wake_words is None:
            self.wake_words = ["octavia"]
        if self.wake_word_confidence is None:
            self.wake_word_confidence = get_confidence_threshold()


class ProductionVoiceSystem:
    """
    Enterprise-grade OCTAVIA Voice AI System
    Combines all phases into production-ready 24/7 operation
    """

    def __init__(self, config: ProductionConfig = None):
        """Initialize production voice system"""
        self.config = config or ProductionConfig()
        self.system_logger = system_logger

        # Core components
        self.ai_engine = None
        self.pipeline_orchestrator = None
        self.voice_dashboard = None

        # Enterprise components
        self.gpu_optimizer = None
        self.error_recovery = None

        # System state
        self.is_running = False
        self.is_healthy = True
        self.start_time = 0
        self.shutdown_requested = False

        # Performance tracking
        self.stats = {
            "total_interactions": 0,
            "successful_interactions": 0,
            "failed_interactions": 0,
            "system_restarts": 0,
            "uptime_seconds": 0,
            "last_health_check": 0,
        }

        # Thread pool for background tasks
        self.executor = ThreadPoolExecutor(
            max_workers=self.config.max_workers, thread_name_prefix="octavia_prod"
        )

        # Health monitoring
        self.health_monitor_task = None

        self.system_logger.info("OCTAVIA Production System initialized")

    async def initialize_system(self) -> bool:
        """Initialize all system components"""
        try:
            self.system_logger.info("=" * 60)
            self.system_logger.info("OCTAVIA PRODUCTION VOICE AI SYSTEM")
            self.system_logger.info("Initializing enterprise-grade 24/7 operation...")
            self.system_logger.info("=" * 60)

            # 0. Initialize Enterprise Systems (highest priority)
            if not await self._initialize_enterprise_systems():
                return False

            # 1. Initialize AI Engine
            if not await self._initialize_ai_engine():
                return False

            # 2. Initialize Enhanced Voice Pipeline (includes audio infrastructure)
            if not await self._initialize_voice_pipeline():
                return False

            # 3. Setup health monitoring
            if not self._setup_health_monitoring():
                return False

            # 4. Initialize Dashboard LAST - after everything else is running
            if self.config.dashboard_enabled:
                if not await self._initialize_dashboard():
                    return False

            self.system_logger.info("All systems initialized successfully")
            return True

        except Exception as e:
            self.system_logger.error(f"System initialization failed: {e}")
            import traceback

            traceback.print_exc()
            return False

    async def _initialize_enterprise_systems(self) -> bool:
        """Initialize enterprise-grade error recovery and GPU optimization"""
        try:
            system_logger.info("Initializing enterprise systems...")

            # 1. Initialize Error Recovery System
            system_logger.info("Setting up enterprise error recovery...")
            self.error_recovery = create_error_recovery_system()

            # Register system components for monitoring
            def audio_recovery():
                orchestrator_audio = getattr(
                    self.pipeline_orchestrator, "audio_infrastructure", None
                )
                if orchestrator_audio:
                    orchestrator_audio.stop_capture()
                    time.sleep(2)
                    return orchestrator_audio.start_capture()
                return False

            async def pipeline_recovery():
                if self.pipeline_orchestrator:
                    await self.pipeline_orchestrator.stop_pipeline()
                    await asyncio.sleep(2)
                    return await self.pipeline_orchestrator.start_pipeline()
                return False

            self.error_recovery.register_component(
                "audio_infrastructure", recovery_callback=audio_recovery
            )
            self.error_recovery.register_component(
                "voice_pipeline", recovery_callback=pipeline_recovery
            )

            system_logger.info("Error recovery system initialized")

            # 2. Initialize GPU Optimizer for RTX 3060
            system_logger.info("Setting up RTX 3060 GPU optimization...")
            gpu_config = get_rtx3060_config()
            self.gpu_optimizer = create_gpu_optimizer(gpu_config)

            if self.gpu_optimizer.gpu_available:
                system_logger.info("RTX 3060 GPU optimization enabled")
                gpu_metrics = self.gpu_optimizer.get_gpu_metrics()
                system_logger.info(
                    f"GPU Memory: {gpu_metrics['memory_total'] / 1024**3:.1f} GB"
                )
                system_logger.info(
                    f"Optimal Device: {self.gpu_optimizer.get_optimal_device()}"
                )
            else:
                system_logger.warning("GPU optimization not available - running on CPU")

            system_logger.info("Enterprise systems initialized successfully")
            return True

        except Exception as e:
            system_logger.error(f"Enterprise systems initialization failed: {e}")
            return False

    # Audio infrastructure now handled by enhanced voice orchestrator

    async def _initialize_ai_engine(self) -> bool:
        """Initialize AI Engine for enterprise-grade AI processing"""
        try:
            voice_logger.info("Initializing AI Engine...")

            # Create AI Engine with hot model loading
            self.ai_engine = await create_ai_engine()

            # Get status
            status = self.ai_engine.get_health_status()
            model_name = status["config"]["supervisor_model"]
            voice_logger.info(
                f"AI Engine initialized successfully with model: {model_name}"
            )
            voice_logger.info(f"AI Engine object: {self.ai_engine is not None}")
            return True

        except Exception as e:
            voice_logger.error(f"AI Engine initialization failed: {e}")
            import traceback

            traceback.print_exc()
            voice_logger.warning(
                "Voice system will attempt to create AI Engine on-demand"
            )
            # Set ai_engine to None explicitly when it fails
            self.ai_engine = None
            return True  # Continue without AI Engine - will be created on first use

    async def _initialize_voice_pipeline(self) -> bool:
        """Initialize complete voice pipeline orchestrator"""
        try:
            voice_logger.info("Initializing voice pipeline orchestrator...")

            # Create enhanced pipeline orchestrator
            voice_logger.info(
                f"Passing AI Engine to orchestrator: {self.ai_engine is not None}"
            )
            self.pipeline_orchestrator = create_enhanced_voice_orchestrator(
                ai_engine=self.ai_engine,
            )

            # Initialize pipeline
            if not await self.pipeline_orchestrator.initialize():
                voice_logger.error("Pipeline orchestrator initialization failed")
                return False

            voice_logger.info("Voice pipeline orchestrator initialized")
            return True

        except Exception as e:
            voice_logger.error(f"Voice pipeline initialization failed: {e}")
            return False

    async def _initialize_dashboard(self) -> bool:
        """Initialize professional dashboard interface - LAST after all systems running"""
        try:
            dashboard_logger.info("Initializing professional dashboard (final step)...")

            # Ensure pipeline is fully initialized before starting dashboard
            if (
                not self.pipeline_orchestrator
                or not self.pipeline_orchestrator.is_initialized
            ):
                dashboard_logger.error(
                    "Cannot initialize dashboard - pipeline not ready"
                )
                return False

            # Get audio infrastructure from enhanced orchestrator
            orchestrator_audio = getattr(
                self.pipeline_orchestrator, "audio_infrastructure", None
            )

            if not orchestrator_audio:
                dashboard_logger.error(
                    "Audio infrastructure not available from orchestrator - dashboard needs this"
                )
                return False

            dashboard_logger.info(
                "Pipeline and audio infrastructure confirmed ready for dashboard"
            )

            # Create dashboard
            self.voice_dashboard = create_voice_dashboard(
                audio_infrastructure=orchestrator_audio,
                pipeline_orchestrator=self.pipeline_orchestrator,
                port=self.config.dashboard_port,
            )

            # Start dashboard
            if not await self.voice_dashboard.start_dashboard():
                dashboard_logger.error("Dashboard failed to start")
                return False

            dashboard_logger.info(
                f"Dashboard started on port {self.config.dashboard_port}"
            )
            dashboard_logger.info(
                f"Dashboard URL: http://{self.config.dashboard_host}:{self.config.dashboard_port + 1}"
            )

            return True

        except Exception as e:
            dashboard_logger.error(f"Dashboard initialization failed: {e}")
            return False

    def _setup_health_monitoring(self) -> bool:
        """Setup health monitoring for 24/7 operation"""
        try:
            self.system_logger.info("Setting up health monitoring...")

            # Health monitoring will run in background
            self.health_monitor_task = asyncio.create_task(self._health_monitor_loop())

            self.system_logger.info("Health monitoring enabled")
            return True

        except Exception as e:
            self.system_logger.error(f"Health monitoring setup failed: {e}")
            return False

    async def start_production_system(self) -> bool:
        """Start the complete production system"""
        try:
            if self.is_running:
                self.system_logger.warning("System already running")
                return True

            # Start audio capture
            orchestrator_audio = getattr(
                self.pipeline_orchestrator, "audio_infrastructure", None
            )
            if orchestrator_audio and not orchestrator_audio.start_capture():
                self.system_logger.error("Failed to start audio capture")
                return False

            # Start voice pipeline
            if not await self.pipeline_orchestrator.start_pipeline():
                self.system_logger.error("Failed to start voice pipeline")
                return False

            self.is_running = True
            self.start_time = time.time()

            # Open browser if configured
            if self.config.auto_open_browser:
                try:
                    dashboard_url = f"http://{self.config.dashboard_host}:{self.config.dashboard_port + 1}"
                    webbrowser.open(dashboard_url)
                    self.system_logger.info(
                        f"Dashboard opened in browser: {dashboard_url}"
                    )
                except Exception as e:
                    self.system_logger.warning(f"Failed to open browser: {e}")

            self.system_logger.info("OCTAVIA Production System is now ONLINE")
            self.system_logger.info("=" * 60)
            self.system_logger.info("SYSTEM STATUS:")
            orchestrator_audio = getattr(
                self.pipeline_orchestrator, "audio_infrastructure", None
            )
            if orchestrator_audio:
                self.system_logger.info(
                    f"  Audio Device: {orchestrator_audio.selected_device.name}"
                )
            else:
                self.system_logger.info("  Audio Device: Managed by orchestrator")
            self.system_logger.info(f"  Wake Words: {self.config.wake_words}")
            self.system_logger.info(f"  STT Model: {self.config.stt_model}")
            self.system_logger.info(
                f"  Dashboard: http://{self.config.dashboard_host}:{self.config.dashboard_port + 1}"
            )
            self.system_logger.info("=" * 60)
            self.system_logger.info("Say your wake word and give voice commands...")

            return True

        except Exception as e:
            self.system_logger.error(f"Failed to start production system: {e}")
            return False

    async def _health_monitor_loop(self):
        """Health monitoring loop for 24/7 operation"""
        while not self.shutdown_requested:
            try:
                await asyncio.sleep(self.config.health_check_interval)

                if not self.is_running:
                    continue

                # Update uptime
                self.stats["uptime_seconds"] = time.time() - self.start_time
                self.stats["last_health_check"] = time.time()

                # Check system health
                health_status = await self._check_system_health()

                if not health_status["healthy"] and self.config.auto_recovery_enabled:
                    self.system_logger.warning(
                        "System health check failed - attempting recovery"
                    )
                    await self._attempt_system_recovery(health_status)

                # Log health status every 5 minutes
                if int(self.stats["uptime_seconds"]) % 300 == 0:
                    self._log_system_status()

            except Exception as e:
                self.system_logger.error(f"Health monitor error: {e}")
                await asyncio.sleep(10)  # Back off on error

    async def _check_system_health(self) -> Dict[str, Any]:
        """Check health of all system components"""
        health_status = {
            "healthy": True,
            "issues": [],
            "audio_ok": False,
            "pipeline_ok": False,
            "dashboard_ok": False,
        }

        try:
            # Check audio infrastructure
            orchestrator_audio = getattr(
                self.pipeline_orchestrator, "audio_infrastructure", None
            )
            if orchestrator_audio:
                audio_stats = orchestrator_audio.get_statistics()
                health_status["audio_ok"] = audio_stats["state"] == "running"
                if not health_status["audio_ok"]:
                    health_status["issues"].append(
                        f"Audio state: {audio_stats['state']}"
                    )

            # Check pipeline
            if self.pipeline_orchestrator:
                pipeline_status = self.pipeline_orchestrator.get_status()
                health_status["pipeline_ok"] = pipeline_status["pipeline"]["active"]
                if not health_status["pipeline_ok"]:
                    health_status["issues"].append("Pipeline inactive")

            # Check dashboard (optional - may be disabled for testing)
            if self.voice_dashboard:
                dashboard_status = self.voice_dashboard.get_dashboard_status()
                health_status["dashboard_ok"] = dashboard_status["state"] != "error"
                if not health_status["dashboard_ok"]:
                    health_status["issues"].append(
                        f"Dashboard state: {dashboard_status['state']}"
                    )
            else:
                # Dashboard disabled - skip this check
                health_status["dashboard_ok"] = True

            # Overall health
            health_status["healthy"] = (
                health_status["audio_ok"]
                and health_status["pipeline_ok"]
                and health_status["dashboard_ok"]
            )

        except Exception as e:
            health_status["healthy"] = False
            health_status["issues"].append(f"Health check error: {e}")

        return health_status

    async def _attempt_system_recovery(self, health_status: Dict[str, Any]):
        """Attempt to recover from system issues"""
        try:
            self.system_logger.info("Attempting system recovery...")
            self.stats["system_restarts"] += 1

            # Recovery strategies based on issues
            for issue in health_status["issues"]:
                if "Audio" in issue:
                    self.system_logger.info("Attempting audio recovery...")
                    orchestrator_audio = getattr(
                        self.pipeline_orchestrator, "audio_infrastructure", None
                    )
                    if orchestrator_audio:
                        orchestrator_audio.stop_capture()
                        await asyncio.sleep(2)
                        if orchestrator_audio.start_capture():
                            self.system_logger.info("Audio recovery successful")

                elif "Pipeline" in issue:
                    self.system_logger.info("Attempting pipeline recovery...")
                    await self.pipeline_orchestrator.stop_pipeline()
                    await asyncio.sleep(2)
                    if await self.pipeline_orchestrator.start_pipeline():
                        self.system_logger.info("Pipeline recovery successful")

            self.system_logger.info("System recovery completed")

        except Exception as e:
            self.system_logger.error(f"System recovery failed: {e}")

    def _log_system_status(self):
        """Log comprehensive system status"""
        uptime_hours = self.stats["uptime_seconds"] / 3600

        self.system_logger.info("=" * 50)
        self.system_logger.info("SYSTEM STATUS REPORT")
        self.system_logger.info(f"Uptime: {uptime_hours:.1f} hours")
        self.system_logger.info(
            f"Total Interactions: {self.stats['total_interactions']}"
        )
        self.system_logger.info(f"Success Rate: {self._calculate_success_rate():.1%}")
        self.system_logger.info(f"System Restarts: {self.stats['system_restarts']}")

        # Component status
        orchestrator_audio = getattr(
            self.pipeline_orchestrator, "audio_infrastructure", None
        )
        if orchestrator_audio:
            audio_stats = orchestrator_audio.get_statistics()
            self.system_logger.info(
                f"Audio Frames: {audio_stats['frames_processed']:,}"
            )

        if self.pipeline_orchestrator:
            pipeline_metrics = self.pipeline_orchestrator.get_performance_metrics()
            self.system_logger.info(
                f"Pipeline Success Rate: {pipeline_metrics.get('success_rate', 0):.1%}"
            )

        if self.voice_dashboard:
            dashboard_status = self.voice_dashboard.get_dashboard_status()
            self.system_logger.info(
                f"Dashboard Clients: {dashboard_status['connected_clients']}"
            )

        self.system_logger.info("=" * 50)

    def _calculate_success_rate(self) -> float:
        """Calculate overall system success rate"""
        total = self.stats["total_interactions"]
        if total == 0:
            return 1.0
        return self.stats["successful_interactions"] / total

    async def shutdown_system(self):
        """Graceful shutdown of the production system"""
        try:
            self.system_logger.info("Initiating graceful shutdown...")
            self.shutdown_requested = True
            self.is_running = False

            # Stop health monitoring
            if self.health_monitor_task:
                self.health_monitor_task.cancel()

            # Stop pipeline
            if self.pipeline_orchestrator:
                await self.pipeline_orchestrator.stop_pipeline()

            # Stop audio
            orchestrator_audio = getattr(
                self.pipeline_orchestrator, "audio_infrastructure", None
            )
            if orchestrator_audio:
                orchestrator_audio.shutdown()

            # Stop dashboard
            if self.voice_dashboard:
                self.voice_dashboard.stop_dashboard()

            # Shutdown enterprise systems
            if self.gpu_optimizer:
                self.gpu_optimizer.shutdown()

            if self.error_recovery:
                self.error_recovery.shutdown()

            # Shutdown executor
            self.executor.shutdown(wait=True)

            # Final status log
            self._log_final_statistics()

            self.system_logger.info("OCTAVIA Production System shutdown complete")

        except Exception as e:
            self.system_logger.error(f"Error during shutdown: {e}")

    def _log_final_statistics(self):
        """Log final system statistics"""
        total_uptime = time.time() - self.start_time if self.start_time else 0

        self.system_logger.info("=" * 60)
        self.system_logger.info("FINAL SYSTEM STATISTICS")
        self.system_logger.info(f"Total Uptime: {total_uptime/3600:.2f} hours")
        self.system_logger.info(
            f"Total Interactions: {self.stats['total_interactions']}"
        )
        self.system_logger.info(
            f"Successful Interactions: {self.stats['successful_interactions']}"
        )
        self.system_logger.info(
            f"Failed Interactions: {self.stats['failed_interactions']}"
        )
        self.system_logger.info(
            f"Overall Success Rate: {self._calculate_success_rate():.1%}"
        )
        self.system_logger.info(f"System Restarts: {self.stats['system_restarts']}")
        self.system_logger.info("=" * 60)


# MockAISupervisor removed - AI Engine handles fallbacks gracefully


async def main():
    """Main production system entry point"""
    production_system = None

    def signal_handler(signum, frame):
        """Handle shutdown signals gracefully"""
        system_logger.info(f"Received signal {signum} - initiating shutdown")
        if production_system:
            asyncio.create_task(production_system.shutdown_system())

    # Setup signal handlers for graceful shutdown
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        # Create production configuration
        config = ProductionConfig()

        # Create and initialize production system
        production_system = ProductionVoiceSystem(config)

        if not await production_system.initialize_system():
            system_logger.error("System initialization failed")
            return 1

        # Start production system
        if not await production_system.start_production_system():
            system_logger.error("System startup failed")
            return 1

        # Run until shutdown
        try:
            while (
                production_system.is_running
                and not production_system.shutdown_requested
            ):
                await asyncio.sleep(1)
        except KeyboardInterrupt:
            system_logger.info("Keyboard interrupt received")

    except Exception as e:
        system_logger.error(f"Production system error: {e}")
        import traceback

        traceback.print_exc()
        return 1

    finally:
        if production_system:
            await production_system.shutdown_system()

    return 0


if __name__ == "__main__":
    # Run the production system
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
