#!/usr/bin/env python3
"""
Test script for the new modular StyleTTS2 architecture
Tests both the core engine and integration wrapper
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.services.voice.styletts2_engine import StyleTTS2Engine, StyleTTS2Config
from src.services.voice.styletts2_integration import SimpleStyleTTS2Integration


def test_core_engine():
    """Test the core StyleTTS2 engine"""
    print("=" * 60)
    print("TESTING CORE STYLETTS2 ENGINE")
    print("=" * 60)
    
    try:
        # Create engine with optimized config
        config = StyleTTS2Config(
            WARMUP_ENABLED=True,
            PRELOAD_SPEAKERS=True,
            DIFFUSION_STEPS=5
        )
        
        engine = StyleTTS2Engine(config)
        
        # Initialize with speaker file
        speaker_file = "models/StyleTTS2/speakers/jarvis_speaker.wav"
        if os.path.exists(speaker_file):
            print(f"Using speaker file: {speaker_file}")
        else:
            print("No speaker file found, using default voice")
            speaker_file = None
        
        print("Initializing core engine...")
        if not engine.initialize(speaker_file):
            print("[FAIL] Core engine initialization failed")
            return False
        
        print("[OK] Core engine initialized")
        
        # Test synthesis
        test_text = "Testing the core StyleTTS2 engine with enterprise features."
        print(f"Synthesizing: '{test_text}'")
        
        audio_bytes = engine.synthesize_speech(test_text)
        
        if audio_bytes:
            print(f"[OK] Core synthesis successful: {len(audio_bytes)} bytes")
            
            # Save test output
            with open("test_core_engine.wav", "wb") as f:
                f.write(audio_bytes)
            print("[OK] Audio saved to test_core_engine.wav")
        else:
            print("[FAIL] Core synthesis failed")
            return False
        
        # Get statistics
        stats = engine.get_statistics()
        print(f"[OK] Success rate: {stats['success_rate']:.2%}")
        print(f"[OK] Average synthesis time: {stats['recent_avg_synthesis_time']:.3f}s")
        print(f"[OK] Warmup completed: {stats['warmup_completed']}")
        
        # Get health status
        health = engine.get_health_status()
        print(f"[OK] Health status: {health['status']}")
        
        engine.shutdown()
        print("[OK] Core engine test completed successfully")
        return True
        
    except Exception as e:
        print(f"[FAIL] Core engine test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_integration_wrapper():
    """Test the integration wrapper"""
    print("=" * 60)
    print("TESTING STYLETTS2 INTEGRATION WRAPPER")
    print("=" * 60)
    
    try:
        # Create integration
        speaker_file = "models/StyleTTS2/speakers/jarvis_speaker.wav"
        integration = SimpleStyleTTS2Integration(
            styletts2_path="models/styletts2",
            speaker_file=speaker_file if os.path.exists(speaker_file) else None
        )
        
        print("Initializing integration wrapper...")
        if not integration.initialize():
            print("[FAIL] Integration initialization failed")
            return False
        
        print("[OK] Integration wrapper initialized")
        
        # Test synthesis using simple interface
        test_text = "Testing the integration wrapper with simplified interface."
        print(f"Synthesizing: '{test_text}'")
        
        audio_bytes = integration.synthesize_speech(test_text)
        
        if audio_bytes:
            print(f"[OK] Integration synthesis successful: {len(audio_bytes)} bytes")
            
            # Save test output
            with open("test_integration.wav", "wb") as f:
                f.write(audio_bytes)
            print("[OK] Audio saved to test_integration.wav")
        else:
            print("[FAIL] Integration synthesis failed")
            return False
        
        # Test simple interface methods
        voices = integration.list_voices()
        print(f"[OK] Available voices: {len(voices)}")
        
        stats = integration.get_performance_stats()
        print(f"[OK] Performance - Success rate: {stats['success_rate']:.2%}")
        print(f"[OK] Performance - Avg time: {stats['avg_synthesis_time']:.3f}s")
        
        health = integration.get_health_status()
        print(f"[OK] Health status: {health['status']}")
        print(f"[OK] Warmup completed: {health['warmup_completed']}")
        
        integration.shutdown()
        print("[OK] Integration wrapper test completed successfully")
        return True
        
    except Exception as e:
        print(f"[FAIL] Integration wrapper test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_legacy_compatibility():
    """Test legacy compatibility"""
    print("=" * 60)
    print("TESTING LEGACY COMPATIBILITY")
    print("=" * 60)
    
    try:
        # Import legacy class
        from src.services.voice.styletts2_integration import OptimizedStyleTTS2Engine
        
        # Create using old interface
        engine = OptimizedStyleTTS2Engine("models/styletts2")
        
        print("Initializing legacy compatibility wrapper...")
        speaker_file = "models/StyleTTS2/speakers/jarvis_speaker.wav"
        if not engine.initialize(speaker_file if os.path.exists(speaker_file) else None):
            print("[FAIL] Legacy wrapper initialization failed")
            return False
        
        print("[OK] Legacy wrapper initialized")
        
        # Test synthesis using old interface
        test_text = "Testing legacy compatibility with old interface."
        audio_bytes = engine.synthesize_speech(test_text)
        
        if audio_bytes:
            print(f"[OK] Legacy synthesis successful: {len(audio_bytes)} bytes")
            
            # Save test output
            with open("test_legacy.wav", "wb") as f:
                f.write(audio_bytes)
            print("[OK] Audio saved to test_legacy.wav")
        else:
            print("[FAIL] Legacy synthesis failed")
            return False
        
        # Test old interface methods still work
        stats = engine.get_performance_stats()
        print(f"[OK] Legacy interface - Success rate: {stats['success_rate']:.2%}")
        
        health = engine.get_health_status()
        print(f"[OK] Legacy interface - Health: {health['status']}")
        
        engine.shutdown()
        print("[OK] Legacy compatibility test completed successfully")
        return True
        
    except Exception as e:
        print(f"[FAIL] Legacy compatibility test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("\n" + "=" * 60)
    print("STYLETTS2 MODULAR ARCHITECTURE TEST SUITE")
    print("=" * 60)
    
    tests = [
        ("Core Engine", test_core_engine),
        ("Integration Wrapper", test_integration_wrapper),
        ("Legacy Compatibility", test_legacy_compatibility)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{test_name}...")
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"[FAIL] {test_name} crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST RESULTS SUMMARY")
    print("=" * 60)
    
    for test_name, success in results:
        status = "[PASS]" if success else "[FAIL]"
        print(f"{status} {test_name}")
    
    total_tests = len(results)
    passed_tests = sum(1 for _, success in results if success)
    
    print(f"\nOverall: {passed_tests}/{total_tests} tests passed")
    
    if passed_tests == total_tests:
        print("\n*** ALL TESTS PASSED! Modular StyleTTS2 architecture is working correctly. ***")
        print("\nThe system now has:")
        print("- Separate core engine (styletts2_engine.py) with enterprise features")
        print("- Simple integration wrapper (styletts2_integration.py) for easy use")
        print("- Legacy compatibility for existing code")
        print("- Consistent architecture with wake word and STT services")
    else:
        print(f"\n*** {total_tests - passed_tests} test(s) failed. Please check the errors above. ***")
    
    return passed_tests == total_tests


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nTest suite crashed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)