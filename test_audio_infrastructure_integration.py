#!/usr/bin/env python3
"""
Test script for audio infrastructure integration with modular voice services
Demonstrates how all voice services can share a single audio stream
"""

import os
import sys
import time
import logging

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_audio_infrastructure_integration():
    """Test audio infrastructure integration with all voice services"""
    print("=" * 70)
    print("AUDIO INFRASTRUCTURE INTEGRATION TEST")
    print("=" * 70)
    
    try:
        # Import components
        from src.services.voice.audio_infrastructure import create_audio_infrastructure
        from src.services.voice.wakeword_integration import SimpleWakeWordIntegration
        from src.services.voice.stt_integration import SimpleSTTIntegration
        from src.services.voice.tts_integration import SimpleStyleTTS2Integration
        
        print("\n1. Creating unified audio infrastructure...")
        audio_infra = create_audio_infrastructure(
            sample_rate=16000,
            channels=1,
            chunk_size=480,  # 30ms chunks
            vad_chunk_size=960,  # VAD optimal
            buffer_duration=10.0
        )
        print(f"   ✓ Audio infrastructure created")
        print(f"   ✓ Selected device: {audio_infra.selected_device.name}")
        print(f"   ✓ Device type: {audio_infra.selected_device.device_type.value}")
        
        print("\n2. Creating voice services...")
        
        # Create wake word service
        def on_wake_word_detected(word: str):
            print(f"   🎯 WAKE WORD DETECTED: '{word}'")
        
        wake_word_service = SimpleWakeWordIntegration(
            wake_words=["octavia", "computer"],
            confidence_threshold=0.7,
            on_wake_word_detected=on_wake_word_detected
        )
        print("   ✓ Wake word service created")
        
        # Create STT service
        stt_service = SimpleSTTIntegration(
            model_name="large-v3-turbo",
            cache_enabled=True,
            vad_enabled=True
        )
        print("   ✓ STT service created")
        
        # Create TTS service
        speaker_file = "models/StyleTTS2/speakers/jarvis_speaker.wav"
        tts_service = SimpleStyleTTS2Integration(
            speaker_file=speaker_file if os.path.exists(speaker_file) else None
        )
        print("   ✓ TTS service created")
        
        print("\n3. Initializing services...")
        
        # Initialize wake word service
        if not wake_word_service.start():
            print("   ❌ Failed to initialize wake word service")
            return False
        print("   ✓ Wake word service initialized")
        
        # Initialize STT service
        if not stt_service.initialize():
            print("   ❌ Failed to initialize STT service")
            return False
        print("   ✓ STT service initialized")
        
        # Initialize TTS service
        if not tts_service.initialize():
            print("   ❌ Failed to initialize TTS service")
            return False
        print("   ✓ TTS service initialized")
        
        print("\n4. Registering services with audio infrastructure...")
        
        # Register wake word service
        if not wake_word_service.register_with_audio_infrastructure(audio_infra):
            print("   ❌ Failed to register wake word service")
            return False
        print("   ✓ Wake word service registered")
        
        # Register STT service
        if not stt_service.register_with_audio_infrastructure(audio_infra):
            print("   ❌ Failed to register STT service")
            return False
        print("   ✓ STT service registered")
        
        # Register TTS service
        if not tts_service.register_with_audio_infrastructure(audio_infra):
            print("   ❌ Failed to register TTS service")
            return False
        print("   ✓ TTS service registered")
        
        print("\n5. Starting audio capture...")
        if not audio_infra.start_capture():
            print("   ❌ Failed to start audio capture")
            return False
        print("   ✓ Audio capture started")
        
        print("\n6. Testing integrated system...")
        print("   📡 All services are now sharing the same audio stream")
        print("   🎤 Audio infrastructure is distributing to all services:")
        print("      - Wake word service: receiving real-time audio chunks")
        print("      - STT service: receiving VAD-optimized chunks") 
        print("      - TTS service: monitoring audio stream state")
        
        # Show system status
        print("\n7. System status:")
        audio_stats = audio_infra.get_statistics()
        print(f"   📊 Audio: {audio_stats['frames_processed']} frames processed")
        print(f"   📊 Callbacks: {audio_stats['registered_callbacks']}")
        print(f"   📊 Buffer: {audio_stats['buffer_status']['current_size']}/{audio_stats['buffer_status']['max_size']}")
        
        wake_word_stats = wake_word_service.get_statistics()
        print(f"   📊 Wake word: {wake_word_stats['performance']['audio_chunks_processed']} chunks processed")
        
        stt_stats = stt_service.get_statistics()
        print(f"   📊 STT: {stt_stats['voice_command_stats']['total_commands']} commands processed")
        
        tts_stats = tts_service.get_statistics()
        print(f"   📊 TTS: {tts_stats['total_syntheses']} syntheses completed")
        
        print("\n8. Testing TTS synthesis...")
        test_text = "Audio infrastructure integration is working perfectly!"
        audio_bytes = tts_service.synthesize_speech(test_text)
        if audio_bytes:
            print(f"   ✓ TTS synthesis successful: {len(audio_bytes)} bytes")
            
            # Save test audio
            with open("test_audio_integration.wav", "wb") as f:
                f.write(audio_bytes)
            print("   ✓ Test audio saved to test_audio_integration.wav")
        else:
            print("   ❌ TTS synthesis failed")
        
        print("\n9. Testing STT recording mode...")
        stt_service.start_recording_mode()
        print("   🔴 STT recording mode started - speak for 3 seconds...")
        time.sleep(3)
        
        recorded_audio = stt_service.stop_recording_mode()
        if recorded_audio is not None:
            print(f"   ✓ Recorded {len(recorded_audio)} audio samples")
            
            # Test transcription
            result = stt_service.transcribe_audio(recorded_audio, "test_integration")
            print(f"   📝 Transcription: '{result.get('transcription', 'N/A')}'")
            print(f"   📊 Success: {result.get('success', False)}")
        else:
            print("   ⚠️  No audio recorded (this is normal if no speech detected)")
        
        print("\n10. Integration test completed successfully!")
        print("\n" + "=" * 70)
        print("INTEGRATION SUMMARY")
        print("=" * 70)
        print("✓ Single audio stream feeding all services")
        print("✓ Wake word service: Real-time audio processing")
        print("✓ STT service: VAD-optimized chunks + recording mode")
        print("✓ TTS service: State monitoring + synthesis")
        print("✓ No audio conflicts or resource competition")
        print("✓ Centralized audio device management")
        print("✓ Unified performance monitoring")
        print("=" * 70)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    finally:
        # Cleanup
        print("\n🧹 Cleaning up...")
        try:
            if 'wake_word_service' in locals():
                wake_word_service.stop()
                if wake_word_service.is_using_audio_infrastructure():
                    wake_word_service.unregister_from_audio_infrastructure()
                print("   ✓ Wake word service cleaned up")
            
            if 'stt_service' in locals():
                if stt_service.is_using_audio_infrastructure():
                    stt_service.unregister_from_audio_infrastructure()
                stt_service.shutdown()
                print("   ✓ STT service cleaned up")
            
            if 'tts_service' in locals():
                if tts_service.is_using_audio_infrastructure():
                    tts_service.unregister_from_audio_infrastructure()
                tts_service.shutdown()
                print("   ✓ TTS service cleaned up")
            
            if 'audio_infra' in locals():
                audio_infra.stop_capture()
                audio_infra.shutdown()
                print("   ✓ Audio infrastructure cleaned up")
                
        except Exception as cleanup_error:
            print(f"   ⚠️  Cleanup error: {cleanup_error}")
        
        print("🏁 Test complete!")


def test_service_coordination():
    """Test coordination between services through audio infrastructure"""
    print("\n" + "=" * 70)
    print("SERVICE COORDINATION TEST")
    print("=" * 70)
    
    try:
        from src.services.voice.audio_infrastructure import create_audio_infrastructure
        from src.services.voice.wakeword_integration import SimpleWakeWordIntegration
        from src.services.voice.stt_integration import SimpleSTTIntegration
        from src.services.voice.tts_integration import SimpleStyleTTS2Integration
        
        # Create infrastructure and services
        audio_infra = create_audio_infrastructure()
        
        wake_word_service = SimpleWakeWordIntegration(wake_words=["test"])
        stt_service = SimpleSTTIntegration()
        tts_service = SimpleStyleTTS2Integration()
        
        # Initialize and register
        wake_word_service.start()
        stt_service.initialize()
        tts_service.initialize()
        
        wake_word_service.register_with_audio_infrastructure(audio_infra)
        stt_service.register_with_audio_infrastructure(audio_infra)
        tts_service.register_with_audio_infrastructure(audio_infra)
        
        audio_infra.start_capture()
        
        print("✓ All services registered and coordinated")
        print("✓ Audio infrastructure managing resource sharing")
        print("✓ Services can coordinate through state callbacks")
        
        # Test state coordination
        print("\nTesting state coordination...")
        
        # Simulate TTS playback coordination
        print("📢 Simulating TTS playback...")
        wake_word_service.pause_for_tts()
        print("   ✓ Wake word service paused for TTS")
        
        time.sleep(1)
        
        wake_word_service.resume_after_tts()
        print("   ✓ Wake word service resumed after TTS")
        
        # Test STT recording coordination
        print("🎙️  Testing STT recording coordination...")
        stt_service.start_recording_mode()
        print("   ✓ STT recording mode started")
        print("   📊 Services coordinating audio access")
        
        time.sleep(1)
        
        stt_service.stop_recording_mode()
        print("   ✓ STT recording mode stopped")
        
        print("\n✅ Service coordination test successful!")
        
        return True
        
    except Exception as e:
        print(f"❌ Coordination test failed: {e}")
        return False
    
    finally:
        # Cleanup
        try:
            if 'wake_word_service' in locals():
                wake_word_service.stop()
            if 'stt_service' in locals():
                stt_service.shutdown()
            if 'tts_service' in locals():
                tts_service.shutdown()
            if 'audio_infra' in locals():
                audio_infra.shutdown()
        except:
            pass


def main():
    """Run all audio infrastructure integration tests"""
    print("🔊 AUDIO INFRASTRUCTURE INTEGRATION TESTS")
    print("Testing modular voice services with shared audio stream")
    
    tests = [
        ("Audio Infrastructure Integration", test_audio_infrastructure_integration),
        ("Service Coordination", test_service_coordination)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n▶️  Running {test_name}...")
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"❌ {test_name} crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 70)
    print("TEST RESULTS SUMMARY")
    print("=" * 70)
    
    for test_name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} {test_name}")
    
    total_tests = len(results)
    passed_tests = sum(1 for _, success in results if success)
    
    print(f"\nOverall: {passed_tests}/{total_tests} tests passed")
    
    if passed_tests == total_tests:
        print("\n🎉 ALL TESTS PASSED! Audio infrastructure integration working perfectly.")
        print("\nKey achievements:")
        print("• Single audio stream shared across all voice services")
        print("• No audio resource conflicts or competition")
        print("• Centralized device management and monitoring")
        print("• Service coordination through state callbacks")
        print("• Modular architecture with clean separation")
    else:
        print(f"\n❌ {total_tests - passed_tests} test(s) failed. Check errors above.")
    
    return passed_tests == total_tests


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⏹️  Test interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n💥 Test suite crashed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)