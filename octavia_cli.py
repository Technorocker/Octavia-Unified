#!/usr/bin/env python3
"""
OCTAVIA CLI - Clean Command Line Interface
Enterprise-grade AI assistant with polished CLI experience
"""

import asyncio
import logging
import sys
import os
from typing import Optional

# Load environment variables from .env file
from dotenv import load_dotenv

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# Load .env file
load_dotenv(os.path.join(project_root, '.env'))

from src.services.voice.unified_voice_system import OctaviaUnifiedVoiceSystem


def setup_clean_logging():
    """Setup minimal logging for CLI mode"""
    # Create logs directory
    log_dir = os.path.join(project_root, "logs")
    os.makedirs(log_dir, exist_ok=True)
    
    # Setup file logging only (no console spam)
    log_file = os.path.join(log_dir, f"octavia_cli.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),  # File only - no console output
        ]
    )
    
    # Suppress noisy libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)
    
    return log_file


def print_clean_banner():
    """Print clean startup banner"""
    print("="*60)
    print("    OCTAVIA - AI Voice Assistant")
    print("    CLI Mode - Perfect for Development & RDP")
    print("="*60)


def print_boot_progress(stage: str, success: bool = True):
    """Print clean boot progress"""
    status = "[OK]" if success else "[FAIL]"
    print(f"  {status} {stage}")


async def main():
    """Clean CLI main entry point"""
    try:
        # Setup clean logging
        log_file = setup_clean_logging()
        
        # Print banner
        print_clean_banner()
        print(f"Logs: {log_file}")
        print("")
        
        # Boot system with clean progress
        print("Booting OCTAVIA...")
        
        # Suppress console output during boot
        import logging
        from io import StringIO
        
        # Redirect stdout during boot to hide debug messages
        original_stdout = sys.stdout
        boot_capture = StringIO()
        
        try:
            sys.stdout = boot_capture
            
            # Create and boot voice system
            voice_system = OctaviaUnifiedVoiceSystem()
            boot_success = await voice_system.boot_system()
            
        finally:
            # Always restore stdout
            sys.stdout = original_stdout
        
        if not boot_success:
            print_boot_progress("System Boot", False)
            print("Boot failed - check log file for details")
            return 1
        
        print_boot_progress("System Boot", True)
        print_boot_progress("AI Models Loaded", True) 
        print_boot_progress("CLI Interface Ready", True)
        print("")
        
        # Start clean CLI interface
        print("="*60)
        print("OCTAVIA CLI - Ready for Conversation")
        print("="*60)
        print("")
        print("Type your messages and press Enter")
        print("Special commands:")
        print("   :help    - Show all commands")
        print("   :status  - System status") 
        print("   :history - Conversation history")
        print("   :clear   - Clear screen")
        print("   :quit    - Exit")
        print("")
        print("Ready...")
        print("-"*60)
        
        # Start CLI mode
        await voice_system.run_cli_only_mode()
        
        return 0
        
    except KeyboardInterrupt:
        print("\n\nGoodbye!")
        return 0
        
    except Exception as e:
        print(f"\nFatal error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))