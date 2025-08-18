#!/usr/bin/env python3
"""
Simple test for Enhanced Wake Word + STT System
Focuses on core functionality testing
"""

import asyncio
import logging
import time
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.services.voice.audio_infrastructure import get_kinect_audio_infrastructure
from src.services.voice.wake_word_stt_service import (
    WakeWordSTTService, 
    WakeWordSTTConfig, 
    VoiceCommandResult, 
    VoiceCommandState
)

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


async def test_enhanced_stt_system():
    """Test the Enhanced Wake Word + STT system"""
    
    print("Enhanced Wake Word + STT Integration Test")
    print("="*50)
    
    # Statistics
    stats = {
        'wake_words': 0,
        'successful_transcriptions': 0,
        'failed_transcriptions': 0
    }
    
    def on_command_ready(result: VoiceCommandResult):
        if result.success:
            stats['successful_transcriptions'] += 1
            print(f"\nSUCCESS: '{result.transcription}'")
            print(f"Confidence: {result.confidence:.1%}, Time: {result.processing_time:.2f}s")
        else:
            stats['failed_transcriptions'] += 1
            print(f"\nFAILED: {result.error_message}")
    
    def on_state_change(old_state: VoiceCommandState, new_state: VoiceCommandState):
        if new_state == VoiceCommandState.WAKE_WORD_DETECTED:
            stats['wake_words'] += 1
            print(f"\nWake word detected! (#{stats['wake_words']})")
        elif new_state == VoiceCommandState.RECORDING_COMMAND:
            print("Recording command...")
        elif new_state == VoiceCommandState.PROCESSING_STT:
            print("Processing speech...")
        elif new_state == VoiceCommandState.LISTENING_FOR_WAKE_WORD:
            print("Listening for wake word...")
    
    # Create system
    try:
        print("Initializing system...")
        
        # Audio infrastructure
        audio_infra = get_kinect_audio_infrastructure()
        
        # Configuration
        config = WakeWordSTTConfig(
            wake_words=["octavia", "computer"],
            wake_word_confidence=0.75,
            max_recording_duration=10.0,
            cache_enabled=True,
            vad_enabled=True
        )
        
        # Service
        service = WakeWordSTTService(
            audio_infrastructure=audio_infra,
            config=config,
            on_command_ready=on_command_ready,
            on_state_change=on_state_change
        )
        
        # Initialize
        if not service.initialize():
            print("Service initialization failed!")
            return
        
        # Start audio
        if not audio_infra.start_capture():
            print("Audio capture failed!")
            return
            
        # Start service
        if not service.start_service():
            print("Service start failed!")
            return
        
        print("System ready!")
        print("\nSay 'octavia' or 'computer' then speak a command...")
        print("Press Ctrl+C to stop")
        
        # Run for testing
        start_time = time.time()
        try:
            while True:
                await asyncio.sleep(10)
                elapsed = time.time() - start_time
                print(f"\nStats after {elapsed:.0f}s: {stats['wake_words']} wake words, "
                      f"{stats['successful_transcriptions']} successful, "
                      f"{stats['failed_transcriptions']} failed")
                
        except KeyboardInterrupt:
            print("\nStopping...")
    
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        try:
            if 'service' in locals():
                service.stop_service()
            if 'audio_infra' in locals():
                audio_infra.shutdown()
        except:
            pass
        
        print("\nFinal stats:", stats)
        print("Test completed")


if __name__ == "__main__":
    asyncio.run(test_enhanced_stt_system())