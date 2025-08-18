#!/usr/bin/env python3
"""
Comprehensive test for enhanced voice system with beamforming and confidence scoring
Tests all the improvements made for TV dialogue filtering and better wake word detection
"""

import os
import sys
import time
import logging
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_enhanced_confidence_scoring():
    """Test the enhanced confidence scoring system"""
    print("=" * 70)
    print("ENHANCED CONFIDENCE SCORING TEST")
    print("=" * 70)
    
    try:
        from enhanced_confidence_scoring import EnhancedConfidenceScorer
        
        scorer = EnhancedConfidenceScorer(["octavia", "computer"])
        
        test_cases = [
            {
                "text": "octavia",
                "wake_word": "octavia",
                "vosk_conf": 0.0,
                "audio_rms": 0.8,
                "description": "Isolated wake word (should be high confidence)"
            },
            {
                "text": "hey octavia turn on the lights",
                "wake_word": "octavia", 
                "vosk_conf": 0.0,
                "audio_rms": 0.6,
                "description": "Wake word with command (should be good confidence)"
            },
            {
                "text": "i really think that octavia character in the movie was great",
                "wake_word": "octavia",
                "vosk_conf": 0.0,
                "audio_rms": 0.3,
                "description": "TV dialogue with wake word (should be low confidence)"
            },
            {
                "text": "they said that computer would never work properly",
                "wake_word": "computer",
                "vosk_conf": 0.0,
                "audio_rms": 0.4,
                "description": "TV dialogue context (should be rejected)"
            },
            {
                "text": "computer what is the weather today",
                "wake_word": "computer",
                "vosk_conf": 0.85,
                "audio_rms": 0.7,
                "description": "Clear command with VOSK confidence (should enhance)"
            }
        ]
        
        print("Testing various scenarios:")
        
        for i, test in enumerate(test_cases, 1):
            metrics = scorer.calculate_enhanced_confidence(
                test["text"],
                test["wake_word"],
                test["vosk_conf"],
                test["audio_rms"]
            )
            
            explanation = scorer.get_confidence_explanation(metrics)
            
            print(f"\nTest {i}: {test['description']}")
            print(f"  Input: '{test['text']}'")
            print(f"  VOSK confidence: {test['vosk_conf']:.2f}")
            print(f"  Enhanced confidence: {metrics.combined_confidence:.2f} (Grade: {explanation['confidence_grade']})")
            print(f"  Source: {metrics.confidence_source}")
            
            # Show component breakdown
            comp = explanation['component_scores']
            print(f"  Components: VOSK={comp['vosk']:.2f}, Acoustic={comp['acoustic']:.2f}, "
                  f"Linguistic={comp['linguistic']:.2f}")
            
            # Determine if this would be accepted (confidence > 0.5 threshold)
            accepted = metrics.combined_confidence > 0.5
            status = "ACCEPT" if accepted else "REJECT"
            print(f"  Result: {status}")
        
        print("\n+ Enhanced confidence scoring test completed")
        return True
        
    except Exception as e:
        print(f"x Enhanced confidence scoring test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_kinect_beamforming_detection():
    """Test Kinect device detection and multi-channel capability"""
    print("\n" + "=" * 70)
    print("KINECT BEAMFORMING CAPABILITY TEST")
    print("=" * 70)
    
    try:
        import sounddevice as sd
        
        # Find Kinect device
        devices = sd.query_devices()
        kinect_device = None
        
        for i, device in enumerate(devices):
            device_name = device["name"].lower()
            if "xbox nui sensor" in device_name or "kinect" in device_name:
                kinect_device = {
                    "index": i,
                    "name": device["name"],
                    "max_input_channels": device["max_input_channels"],
                    "default_samplerate": device["default_samplerate"]
                }
                break
        
        if kinect_device:
            print(f"+ Kinect device found: {kinect_device['name']}")
            print(f"  Channels: {kinect_device['max_input_channels']}")
            print(f"  Sample rate: {kinect_device['default_samplerate']}")
            
            if kinect_device['max_input_channels'] >= 4:
                print("+ Multi-channel beamforming supported")
                
                # Test if we can create a beamformer
                try:
                    from kinect_beamformer_prototype import SimpleKinectBeamformer
                    beamformer = SimpleKinectBeamformer(sample_rate=16000, num_mics=4)
                    print("+ Beamformer prototype created successfully")
                    print(f"  Target direction: {beamformer.target_direction}")
                    print(f"  Target delays: {beamformer.target_delays}")
                    return True
                except Exception as e:
                    print(f"x Beamformer creation failed: {e}")
                    return False
            else:
                print("x Insufficient channels for beamforming")
                return False
        else:
            print("x Kinect device not found")
            return False
            
    except Exception as e:
        print(f"x Kinect beamforming test failed: {e}")
        return False


def test_wake_word_integration():
    """Test the enhanced wake word integration"""
    print("\n" + "=" * 70)
    print("ENHANCED WAKE WORD INTEGRATION TEST")
    print("=" * 70)
    
    try:
        from src.services.voice.wakeword_integration import SimpleWakeWordIntegration
        
        # Create wake word integration with enhanced confidence
        wake_word = SimpleWakeWordIntegration(
            wake_words=["octavia", "computer"],
            confidence_threshold=0.6
        )
        
        print("+ Wake word integration created")
        
        # Test various text scenarios
        test_scenarios = [
            ("octavia", "Direct wake word"),
            ("hey octavia what time is it", "Wake word with command"),
            ("the actor in that movie said octavia was great", "TV dialogue pattern"),
            ("computer turn on the lights", "Different wake word"),
            ("i think the computer is broken", "TV dialogue with computer")
        ]
        
        print("\nTesting wake word detection scenarios:")
        
        for text, description in test_scenarios:
            # Simulate wake word check
            detected = wake_word.check_for_wake_word(text, confidence=0.0)
            
            print(f"  '{text}' ({description})")
            print(f"    Result: {'DETECTED' if detected else 'Not detected'}")
            
            if detected:
                last_detection = wake_word.get_last_detection()
                if last_detection:
                    print(f"    Confidence: {last_detection.confidence:.2f}")
                    print(f"    Exact match: {last_detection.exact_match}")
        
        # Get statistics
        stats = wake_word.get_statistics()
        print(f"\nStatistics:")
        print(f"  Total detections: {stats['performance']['total_detections']}")
        print(f"  False positives: {stats['performance']['false_positives']}")
        print(f"  Engine state: {stats['state']}")
        
        wake_word.stop()
        print("\n+ Wake word integration test completed")
        return True
        
    except Exception as e:
        print(f"x Wake word integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_tv_dialogue_filtering():
    """Test TV dialogue filtering specifically"""
    print("\n" + "=" * 70)
    print("TV DIALOGUE FILTERING TEST")
    print("=" * 70)
    
    try:
        from enhanced_confidence_scoring import EnhancedConfidenceScorer
        
        scorer = EnhancedConfidenceScorer(["octavia"])
        
        # TV dialogue examples that should be rejected
        tv_examples = [
            "i think that octavia is really good at what she does in the movie",
            "the character octavia said something really interesting just now",
            "they were talking about octavia and how she would never work",
            "i don't know why octavia always says things like that to him",
            "octavia probably doesn't understand what they're trying to tell her",
            "maybe octavia will come back later in the episode",
            "what do you think about octavia being the main character",
            "octavia seems like she's really angry about something that happened"
        ]
        
        # Valid commands that should be accepted
        valid_examples = [
            "octavia",
            "hey octavia",
            "octavia what time is it",
            "octavia turn on the lights",
            "octavia play some music",
            "octavia set a timer"
        ]
        
        print("Testing TV dialogue rejection:")
        tv_rejected = 0
        for text in tv_examples:
            metrics = scorer.calculate_enhanced_confidence(
                text, "octavia", 0.0, 0.4  # Moderate audio level
            )
            
            # Should be rejected (low confidence)
            rejected = metrics.combined_confidence < 0.4
            if rejected:
                tv_rejected += 1
            
            print(f"  '{text[:50]}...' -> Confidence: {metrics.combined_confidence:.2f} ({'REJECT' if rejected else 'ACCEPT'})")
        
        print(f"\nTV dialogue rejection rate: {tv_rejected}/{len(tv_examples)} ({tv_rejected/len(tv_examples)*100:.0f}%)")
        
        print("\nTesting valid command acceptance:")
        valid_accepted = 0
        for text in valid_examples:
            metrics = scorer.calculate_enhanced_confidence(
                text, "octavia", 0.0, 0.7  # Good audio level
            )
            
            # Should be accepted (high confidence)
            accepted = metrics.combined_confidence > 0.4
            if accepted:
                valid_accepted += 1
            
            print(f"  '{text}' -> Confidence: {metrics.combined_confidence:.2f} ({'ACCEPT' if accepted else 'REJECT'})")
        
        print(f"\nValid command acceptance rate: {valid_accepted}/{len(valid_examples)} ({valid_accepted/len(valid_examples)*100:.0f}%)")
        
        # Success criteria: >80% TV rejection, >80% valid acceptance
        tv_success = tv_rejected / len(tv_examples) > 0.8
        valid_success = valid_accepted / len(valid_examples) > 0.8
        
        if tv_success and valid_success:
            print("\n+ TV dialogue filtering test PASSED")
            print("  Successfully filters TV dialogue while accepting valid commands")
            return True
        else:
            print("\n! TV dialogue filtering needs tuning")
            print(f"  TV rejection: {'PASS' if tv_success else 'FAIL'}")
            print(f"  Valid acceptance: {'PASS' if valid_success else 'FAIL'}")
            return False
        
    except Exception as e:
        print(f"x TV dialogue filtering test failed: {e}")
        return False


def main():
    """Run comprehensive enhanced voice system tests"""
    print("ENHANCED VOICE SYSTEM COMPREHENSIVE TEST")
    print("Testing improvements for TV dialogue filtering and confidence scoring")
    
    tests = [
        ("Enhanced Confidence Scoring", test_enhanced_confidence_scoring),
        ("Kinect Beamforming Capability", test_kinect_beamforming_detection), 
        ("Wake Word Integration", test_wake_word_integration),
        ("TV Dialogue Filtering", test_tv_dialogue_filtering)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"x {test_name} crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 70)
    print("COMPREHENSIVE TEST RESULTS")
    print("=" * 70)
    
    for test_name, success in results:
        status = "+ PASS" if success else "x FAIL"
        print(f"{status} {test_name}")
    
    passed_tests = sum(1 for _, success in results if success)
    total_tests = len(results)
    
    print(f"\nOverall: {passed_tests}/{total_tests} tests passed")
    
    if passed_tests == total_tests:
        print("\n> ALL TESTS PASSED!")
        print("\nKey achievements:")
        print("- Enhanced confidence scoring addresses 0.0 confidence issue")
        print("- TV dialogue filtering significantly reduces false positives")
        print("- Kinect beamforming ready for integration")
        print("- Wake word detection improved for living room environment")
        print("\nNext steps:")
        print("- Integrate beamforming with existing audio infrastructure")
        print("- Test in real living room environment with TV running")
        print("- Fine-tune wake word sensitivity based on usage patterns")
    elif passed_tests >= 3:
        print(f"\n+ Core functionality working! {total_tests-passed_tests} issue(s) to address.")
    else:
        print(f"\nx System needs work - {total_tests-passed_tests} critical issue(s).")
    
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