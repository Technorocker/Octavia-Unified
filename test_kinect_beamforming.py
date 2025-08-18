#!/usr/bin/env python3
"""
Test script for Kinect beamforming implementation
Tests multi-channel access and basic beamforming functionality
"""

import os
import sys
import time
import logging
import numpy as np
import sounddevice as sd
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def find_kinect_device():
    """Find Kinect audio device in the system"""
    try:
        devices = sd.query_devices()
        kinect_device = None
        
        for i, device in enumerate(devices):
            device_name = device["name"].lower()
            if "xbox nui sensor" in device_name or "kinect" in device_name:
                kinect_device = {
                    "index": i,
                    "name": device["name"],
                    "max_input_channels": device["max_input_channels"],
                    "default_samplerate": device["default_samplerate"],
                    "device_info": device
                }
                break
        
        return kinect_device
    except Exception as e:
        logger.error(f"Error finding Kinect device: {e}")
        return None


def test_multi_channel_recording():
    """Test if we can record multi-channel audio from Kinect"""
    print("=" * 60)
    print("KINECT MULTI-CHANNEL RECORDING TEST")
    print("=" * 60)
    
    # Find Kinect device
    kinect_device = find_kinect_device()
    if not kinect_device:
        print("x Kinect device not found")
        return False
    
    print(f"+ Found Kinect: {kinect_device['name']}")
    print(f"   Max channels: {kinect_device['max_input_channels']}")
    print(f"   Sample rate: {kinect_device['default_samplerate']}")
    
    if kinect_device['max_input_channels'] < 4:
        print("x Insufficient channels for beamforming")
        return False
    
    print("\n> Testing 4-channel recording for 3 seconds...")
    
    try:
        # Record 3 seconds of 4-channel audio
        duration = 3.0
        sample_rate = 16000
        channels = 4
        
        recording = sd.rec(
            int(duration * sample_rate),
            samplerate=sample_rate,
            channels=channels,
            device=kinect_device['index'],
            dtype='float32'
        )
        sd.wait()  # Wait until recording is finished
        
        print(f"+ Recorded {recording.shape[0]} samples across {recording.shape[1]} channels")
        
        # Analyze channel data
        for i in range(channels):
            channel_rms = np.sqrt(np.mean(recording[:, i]**2))
            channel_peak = np.max(np.abs(recording[:, i]))
            print(f"   Channel {i+1}: RMS={channel_rms:.4f}, Peak={channel_peak:.4f}")
        
        # Save test recording
        test_file = "test_kinect_4channel.wav"
        sd.default.samplerate = sample_rate
        sd.default.channels = channels
        
        # Convert to int16 for WAV saving
        recording_int16 = (recording * 32767).astype(np.int16)
        
        try:
            import scipy.io.wavfile as wavfile
            wavfile.write(test_file, sample_rate, recording_int16)
            print(f"+ Test recording saved to {test_file}")
        except ImportError:
            print("!  scipy not available - skipping WAV file save")
        
        return recording
        
    except Exception as e:
        print(f"x Multi-channel recording failed: {e}")
        return False


def test_beamforming(multi_channel_audio):
    """Test basic beamforming on recorded audio"""
    if multi_channel_audio is False or multi_channel_audio is None:
        print("x No multi-channel audio available for beamforming test")
        return False
    
    print("\n" + "=" * 60)
    print("BEAMFORMING TEST")
    print("=" * 60)
    
    try:
        # Import the beamformer
        from kinect_beamformer_prototype import SimpleKinectBeamformer
        
        # Create beamformer
        beamformer = SimpleKinectBeamformer(sample_rate=16000, num_mics=4)
        
        print("+ Beamformer initialized")
        print(f"   Target direction: {beamformer.target_direction}")
        print(f"   Target delays (samples): {beamformer.target_delays}")
        
        # Apply beamforming
        start_time = time.time()
        beamformed_audio = beamformer.apply_beamforming(multi_channel_audio)
        processing_time = time.time() - start_time
        
        print(f"+ Beamforming completed in {processing_time:.3f}s")
        print(f"   Input shape: {multi_channel_audio.shape}")
        print(f"   Output shape: {beamformed_audio.shape}")
        
        # Analyze results
        original_rms = np.sqrt(np.mean(multi_channel_audio**2))
        beamformed_rms = np.sqrt(np.mean(beamformed_audio**2))
        
        print(f"   Original RMS: {original_rms:.4f}")
        print(f"   Beamformed RMS: {beamformed_rms:.4f}")
        print(f"   RMS ratio: {beamformed_rms/original_rms:.2f}")
        
        # Save beamformed audio
        try:
            import scipy.io.wavfile as wavfile
            beamformed_int16 = (beamformed_audio * 32767).astype(np.int16)
            wavfile.write("test_beamformed_output.wav", 16000, beamformed_int16)
            print("+ Beamformed audio saved to test_beamformed_output.wav")
        except ImportError:
            print("!  scipy not available - skipping beamformed WAV save")
        
        return beamformed_audio
        
    except Exception as e:
        print(f"x Beamforming test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_real_time_beamforming():
    """Test real-time beamforming with live audio"""
    print("\n" + "=" * 60)
    print("REAL-TIME BEAMFORMING TEST")
    print("=" * 60)
    
    # Find Kinect device
    kinect_device = find_kinect_device()
    if not kinect_device:
        print("x Kinect device not found")
        return False
    
    try:
        from kinect_beamformer_prototype import SimpleKinectBeamformer
        
        # Create beamformer
        beamformer = SimpleKinectBeamformer(sample_rate=16000, num_mics=4)
        print("+ Real-time beamformer initialized")
        
        # Real-time processing variables
        processed_chunks = 0
        total_processing_time = 0.0
        
        def audio_callback(indata, frames, time, status):
            nonlocal processed_chunks, total_processing_time
            
            if status:
                print(f"Audio status: {status}")
            
            try:
                start_time = time.time()
                
                # Apply beamforming to incoming audio
                if indata.shape[1] >= 4:
                    beamformed = beamformer.apply_beamforming(indata[:, :4])
                    processing_time = time.time() - start_time
                    
                    processed_chunks += 1
                    total_processing_time += processing_time
                    
                    # Print stats every 50 chunks (roughly every 1.5 seconds at 480 samples/chunk)
                    if processed_chunks % 50 == 0:
                        avg_time = total_processing_time / processed_chunks
                        rms = np.sqrt(np.mean(beamformed**2))
                        print(f"   Processed {processed_chunks} chunks, "
                              f"avg time: {avg_time*1000:.1f}ms, "
                              f"RMS: {rms:.4f}")
                
            except Exception as e:
                print(f"Real-time processing error: {e}")
        
        print("> Starting real-time beamforming (speak for 10 seconds)...")
        print("   This will process live audio and show performance stats")
        
        # Start real-time audio stream
        with sd.RawInputStream(
            samplerate=16000,
            blocksize=480,  # 30ms chunks
            channels=4,
            device=kinect_device['index'],
            dtype='float32',
            callback=audio_callback
        ):
            # Run for 10 seconds
            time.sleep(10.0)
        
        if processed_chunks > 0:
            avg_processing_time = total_processing_time / processed_chunks
            print(f"+ Real-time test completed")
            print(f"   Processed {processed_chunks} audio chunks")
            print(f"   Average processing time: {avg_processing_time*1000:.1f}ms per chunk")
            print(f"   Real-time factor: {(480/16000) / avg_processing_time:.1f}x")
            
            if avg_processing_time < 0.030:  # 30ms chunks
                print("+ Real-time performance achieved!")
            else:
                print("!  Processing too slow for real-time use")
        
        return True
        
    except Exception as e:
        print(f"x Real-time beamforming test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all Kinect beamforming tests"""
    print("KINECT BEAMFORMING IMPLEMENTATION TEST")
    print("Testing multi-channel access and beamforming functionality")
    
    # Test 1: Multi-channel recording
    print("\n>  Test 1: Multi-channel audio access")
    multi_channel_audio = test_multi_channel_recording()
    
    # Test 2: Offline beamforming
    if multi_channel_audio is not False:
        print("\n>  Test 2: Offline beamforming")
        beamformed_audio = test_beamforming(multi_channel_audio)
    else:
        beamformed_audio = False
    
    # Test 3: Real-time beamforming
    print("\n>  Test 3: Real-time beamforming")
    real_time_success = test_real_time_beamforming()
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST RESULTS SUMMARY")
    print("=" * 60)
    
    tests = [
        ("Multi-channel Access", multi_channel_audio is not False),
        ("Offline Beamforming", beamformed_audio is not False),
        ("Real-time Processing", real_time_success)
    ]
    
    for test_name, success in tests:
        status = "+ PASS" if success else "x FAIL"
        print(f"{status} {test_name}")
    
    passed_tests = sum(1 for _, success in tests if success)
    total_tests = len(tests)
    
    print(f"\nOverall: {passed_tests}/{total_tests} tests passed")
    
    if passed_tests == total_tests:
        print("\n> ALL TESTS PASSED! Kinect beamforming is ready for integration!")
        print("\nNext steps:")
        print("- Integrate beamforming with existing audio infrastructure")
        print("- Add beamforming option to voice system configuration")
        print("- Test with actual TV dialogue interference")
        print("- Optimize parameters for your specific room layout")
    elif passed_tests >= 2:
        print(f"\n+ Core functionality working! {total_tests-passed_tests} issue(s) to resolve.")
    else:
        print(f"\nx Beamforming not ready - {total_tests-passed_tests} critical issue(s).")
    
    return passed_tests == total_tests


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n>  Test interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nTest suite crashed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)