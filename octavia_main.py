#!/usr/bin/env python3
"""
OCTAVIA - Unified Voice AI System
Enterprise-grade voice assistant that boots as single process
Integrates wake word, STT, TTS, and AI processing in one unified system

Run as: python octavia_main.py
"""

import asyncio
import logging
import sys
import os
import argparse
import time
from typing import Optional

# Set NLTK data path IMMEDIATELY before any other imports
project_root = os.path.dirname(os.path.abspath(__file__))
nltk_data_path = os.path.join(project_root, "models", "nltk_data")
if os.path.exists(nltk_data_path):
    # Set environment variable FIRST - this is what NLTK actually checks
    os.environ["NLTK_DATA"] = nltk_data_path
    print(f"Set NLTK_DATA to: {nltk_data_path}")

import nltk

if os.path.exists(nltk_data_path):
    nltk.data.path.clear()
    nltk.data.path.insert(0, nltk_data_path)
    print(f"Configured NLTK to use local data: {nltk_data_path}")

# Load environment variables from .env file
from dotenv import load_dotenv

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# Load .env file
load_dotenv(os.path.join(project_root, ".env"))

from src.services.voice.unified_voice_system import OctaviaUnifiedVoiceSystem


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None):
    """Setup comprehensive logging for OCTAVIA"""

    # Create logs directory if it doesn't exist
    log_dir = os.path.join(project_root, "logs")
    os.makedirs(log_dir, exist_ok=True)

    # Default log file if none specified
    if log_file is None:
        log_file = os.path.join(log_dir, "octavia.log")

    # Configure logging formats
    detailed_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    console_format = "%(message)s"  # Clean console output
    date_format = "%Y-%m-%d %H:%M:%S"

    # Setup root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper()))

    # Console handler - clean output for users
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)  # Only show INFO+ on console
    console_formatter = logging.Formatter(console_format)
    console_handler.setFormatter(console_formatter)

    # File handler - detailed output for debugging
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)  # Log everything to file
    file_formatter = logging.Formatter(detailed_format, date_format)
    file_handler.setFormatter(file_formatter)

    # Add handlers
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    # Reduce noise from verbose libraries
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("requests").setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.WARNING)
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)
    logging.getLogger("torch").setLevel(logging.WARNING)

    return log_file


def print_banner():
    """Print OCTAVIA startup banner"""
    banner = """
===============================================================================

   ######   ######  #######   #####  ##     ## ####   #####               
  ##    ## ##    ##    ##    ##   ##  ##   ##   ##   ##   ##              
  ##    ## ##          ##    #######   ## ##    ##   #######              
  ##    ## ##          ##    ##   ##    ###     ##   ##   ##              
   ######   ######     ##    ##   ##     #     ####  ##   ##              
                                                                          
                      UNIFIED VOICE AI SYSTEM                            
                                                                          
  Wake Word Detection  |  Speech-to-Text       |  Text-to-Speech        
  AI Processing        |  Home Integration     |  Media Control         
  Tool Execution       |  Conversation         |  24/7 Operation        
                                                                          
===============================================================================
"""
    print(banner)


def check_system_requirements():
    """Check system requirements and dependencies"""
    print("Checking System Requirements...")

    requirements = {
        "Python Version": sys.version_info >= (3, 8),
        "Models Directory": os.path.exists("models"),
        "StyleTTS2": os.path.exists("models/styletts2"),
        "PyTorch": True,  # Will check below
        "PyAudio": True,  # Will check below
        "Vosk": True,  # Will check below
        "faster-whisper": True,  # Will check below
    }

    # Check PyTorch
    try:
        import torch

        requirements["PyTorch"] = True
        cuda_available = torch.cuda.is_available()
        print(f"   [OK] PyTorch - {'GPU' if cuda_available else 'CPU'} mode")
    except ImportError:
        requirements["PyTorch"] = False
        print("   [FAIL] PyTorch - Not installed")

    # Check PyAudio
    try:
        import pyaudio

        requirements["PyAudio"] = True
    except ImportError:
        requirements["PyAudio"] = False
        print("   [FAIL] PyAudio - Audio I/O not available")

    # Check Vosk
    try:
        import vosk

        requirements["Vosk"] = True
    except ImportError:
        requirements["Vosk"] = False
        print("   [FAIL] Vosk - Wake word detection not available")

    # Check faster-whisper
    try:
        import faster_whisper

        requirements["faster-whisper"] = True
    except ImportError:
        requirements["faster-whisper"] = False
        print("   [FAIL] faster-whisper - Speech-to-text not available")

    # Report overall status
    critical_missing = []
    if not requirements["PyAudio"]:
        critical_missing.append("PyAudio")
    if not requirements["Vosk"]:
        critical_missing.append("Vosk")
    if not requirements["faster-whisper"]:
        critical_missing.append("faster-whisper")

    if critical_missing:
        print(
            f"\n[WARNING] Critical dependencies missing: {', '.join(critical_missing)}"
        )
        print("   Install with: pip install -r requirements_unified.txt")
        return False

    if not requirements["Models Directory"]:
        print(f"\n[WARNING] Models directory not found - creating...")
        os.makedirs("models", exist_ok=True)

    if not requirements["StyleTTS2"]:
        print(f"\n[WARNING] StyleTTS2 not found at models/styletts2")
        print(
            "   Clone StyleTTS2 repo: git clone https://github.com/yl4579/StyleTTS2 models/styletts2"
        )

    print("[OK] System requirements check complete")
    return True


def setup_models_directory():
    """Setup models directory and check for required models"""
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)

    print("Setting up models directory...")

    # Check for Vosk model
    vosk_paths = [
        "models/vosk/vosk-model-en-us-0.22",
        "models/vosk/vosk-model-small-en-us-0.15",
    ]

    vosk_found = any(os.path.exists(path) for path in vosk_paths)
    if not vosk_found:
        print("   [WARNING] Vosk model not found")

    # Check for StyleTTS2 (try both common variations)
    styletts2_paths = ["models/StyleTTS2"]
    styletts2_path = None
    for path in styletts2_paths:
        if os.path.exists(path):
            styletts2_path = path
            break

    if styletts2_path:
        print("   [OK] StyleTTS2 found")

        # Check for model files in the correct locations
        model_files = [
            "Configs/config.yml",  # Main config
            "Configs/config_ft.yml",  # Fine-tuning config
            "Utils/ASR/epoch_00080.pth",  # ASR checkpoint
            "Utils/JDC/bst.t7",  # JDC checkpoint
            "Utils/PLBERT/step_1000000.t7",  # PLBERT checkpoint
            "text_utils.py",  # Text processing utilities
            "models.py",  # Model definitions
        ]
        model_found = any(
            os.path.exists(os.path.join(styletts2_path, f)) for f in model_files
        )

        if model_found:
            print("   [OK] StyleTTS2 model files found")
        else:
            print("   [WARNING] StyleTTS2 model files not found")
            print("   Follow StyleTTS2 setup instructions")
    else:
        print("   [WARNING] StyleTTS2 not found")
        print(
            "   Clone: git clone https://github.com/yl4579/StyleTTS2 models/styletts2"
        )

    return True


async def run_system_test():
    """Run comprehensive system test"""
    print("\nRunning System Test...")

    try:
        # Create test voice system
        voice_system = OctaviaUnifiedVoiceSystem()

        # Test initialization
        print("   Testing component initialization...")
        boot_success = await voice_system.boot_system()

        if not boot_success:
            print("   [FAIL] System test failed - boot sequence failed")
            return False

        # Get system status
        status = voice_system.get_system_status()
        print(f"   [OK] Boot successful ({status['system']['boot_time_seconds']:.2f}s)")

        # Test components
        healthy_components = sum(
            1 for comp in status["components"].values() if comp["healthy"]
        )
        total_components = len(status["components"])

        # Quick shutdown
        await voice_system.shutdown()

        print("   [OK] System test completed successfully")
        return True

    except Exception as e:
        print(f"   [FAIL] System test failed: {e}")
        return False


async def main():
    """Main entry point for OCTAVIA voice system"""

    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="OCTAVIA - Unified Voice AI System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python octavia_main.py                    # Start with defaults
  python octavia_main.py --test            # Run system test only
  python octavia_main.py --log-level DEBUG # Enable debug logging
  python octavia_main.py --models-dir /path/to/models  # Custom models directory
        """,
    )

    parser.add_argument(
        "--log-level",
        "-l",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level (default: INFO)",
    )

    parser.add_argument("--log-file", help="Log file path (default: logs/octavia.log)")

    parser.add_argument(
        "--models-dir", default="models", help="Models directory path (default: models)"
    )

    parser.add_argument("--test", action="store_true", help="Run system test and exit")

    parser.add_argument(
        "--check-requirements",
        action="store_true",
        help="Check system requirements and exit",
    )

    parser.add_argument(
        "--daemon", action="store_true", help="Run as daemon (background process)"
    )

    parser.add_argument(
        "--hybrid", action="store_true", help="Run in hybrid mode (voice + CLI)"
    )

    parser.add_argument(
        "--cli-only", action="store_true", help="Run in CLI-only mode (no voice)"
    )

    args = parser.parse_args()

    # Setup logging
    log_file = setup_logging(args.log_level, args.log_file)
    logger = logging.getLogger(__name__)

    # Print banner
    print_banner()
    print(f"Starting OCTAVIA Voice System")
    print()

    # Check requirements if requested
    if args.check_requirements:
        if check_system_requirements():
            print("\n[OK] All requirements satisfied")
            return 0
        else:
            print("\n[FAIL] Requirements check failed")
            return 1

    # Basic system checks
    if not check_system_requirements():
        print("\n[FAIL] System requirements not met - exiting")
        return 1

    setup_models_directory()

    # Run test if requested
    if args.test:
        success = await run_system_test()
        return 0 if success else 1

    # Initialize and run voice system
    try:
        logger.info("Initializing OCTAVIA Unified Voice System")

        # Create voice system with appropriate mode
        if args.cli_only:
            voice_system = OctaviaUnifiedVoiceSystem(
                models_dir=args.models_dir, mode="cli_only"
            )
        elif args.hybrid:
            voice_system = OctaviaUnifiedVoiceSystem(
                models_dir=args.models_dir, mode="hybrid"
            )
        else:
            voice_system = OctaviaUnifiedVoiceSystem(
                models_dir=args.models_dir, mode="voice"
            )

        # Boot system
        boot_success = await voice_system.boot_system()

        if not boot_success:
            print("[FAIL] Boot sequence failed - check logs for details")
            return 1

        # Determine run mode based on arguments
        if args.hybrid:
            print("\nStarting OCTAVIA in HYBRID mode (Voice + CLI)...")
            print("You can use voice commands OR type in the CLI")
            print("Press Ctrl+C to shutdown\n")

            logger.info("Starting hybrid mode")
            await voice_system.run_hybrid_mode()

        elif args.cli_only:
            print("\nStarting OCTAVIA in CLI-ONLY mode...")
            print("Voice disabled - CLI interface only")
            print("Press Ctrl+C to shutdown\n")

            logger.info("Starting CLI-only mode")
            await voice_system.run_cli_only_mode()

        else:
            # Default 24/7 voice operation
            print("\nOCTAVIA is now listening...")
            print("Say 'Octavia' or 'Hey Octavia' to interact")
            print("Press Ctrl+C to shutdown\n")

            await voice_system.run_forever()

        return 0

    except KeyboardInterrupt:
        logger.debug("Shutdown requested via keyboard interrupt")
        return 0

    except Exception as e:
        print(f"\nFatal error: {e}")
        logger.critical(f"Fatal error: {e}", exc_info=True)
        return 1

    finally:
        if "voice_system" in locals():
            try:
                await voice_system.shutdown()
            except:
                pass


def run_octavia():
    """Entry point wrapper for setup.py console scripts"""
    try:
        return asyncio.run(main())
    except KeyboardInterrupt:
        print("\nShutdown requested")
        return 0
    except Exception as e:
        print(f"\nFatal error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(run_octavia())
