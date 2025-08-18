"""
Simple Wake Word Detection Test
Just listens for wake words and prints when detected
Uses the proven sounddevice approach from working code
"""

import logging
import time
import sys
import json
import queue
import threading
import sounddevice as sd
from vosk import Model, KaldiRecognizer

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SimpleWakeWordTest:
    def __init__(self):
        self.running = False
        self.audio_queue = queue.Queue(maxsize=100)
        self.wake_words = ["octavia", "computer"]
        self.detected_count = 0
        self.stream = None
        
        # Load VOSK model
        self.model = None
        self.recognizer = None
        self._load_vosk_model()
        
    def _load_vosk_model(self):
        """Load VOSK model"""
        model_path = "models/vosk/vosk-model-en-us-0.22"
        try:
            print(f"[INIT] Loading VOSK model from: {model_path}")
            self.model = Model(model_path)
            self.recognizer = KaldiRecognizer(self.model, 16000)
            self.recognizer.SetWords(True)
            print(f"[INIT] VOSK model loaded successfully")
        except Exception as e:
            print(f"[ERROR] Failed to load VOSK model: {e}")
            sys.exit(1)
    
    def audio_callback(self, indata, frames, time_info, status):
        """Audio callback using sounddevice - proven approach"""
        if not self.running:
            return
            
        try:
            if status:
                print(f"[AUDIO STATUS] {status}")
                
            # Add audio to queue
            if not self.audio_queue.full():
                self.audio_queue.put_nowait(bytes(indata))
            else:
                # Drop oldest if queue full
                try:
                    self.audio_queue.get_nowait()
                    self.audio_queue.put_nowait(bytes(indata))
                except queue.Empty:
                    pass
        except Exception as e:
            logger.error(f"Audio callback error: {e}")
    
    def check_for_wake_words(self, text: str, confidence: float, is_partial: bool = False):
        """Check if text contains wake words"""
        text = text.lower().strip()
        
        for wake_word in self.wake_words:
            if wake_word in text:
                # For partials, use lower threshold since confidence isn't reliable
                min_confidence = 0.3 if is_partial else 0.4
                
                if confidence >= min_confidence:
                    # Only count final results to avoid duplicates
                    if not is_partial:
                        self.detected_count += 1
                        print(f"\n*** WAKE WORD DETECTED #{self.detected_count} ***")
                        print(f"    Word: '{wake_word}' in '{text}'")
                        print(f"    Confidence: {confidence:.2f}")
                        print(f"    Type: {'PARTIAL' if is_partial else 'FINAL'}")
                        print(f"****************************************\n")
                        return True
                    else:
                        print(f"[WAKE WORD PARTIAL] '{wake_word}' in '{text}' (conf: {confidence:.2f})")
                        # For partials with good confidence, also trigger detection
                        if confidence >= 0.7:
                            self.detected_count += 1
                            print(f"\n*** WAKE WORD DETECTED FROM PARTIAL #{self.detected_count} ***")
                            print(f"    Word: '{wake_word}' in '{text}'")
                            print(f"    Confidence: {confidence:.2f}")
                            print(f"    Type: PARTIAL")
                            print(f"****************************************\n")
                            return True
                    return True
                else:
                    print(f"[LOW CONFIDENCE] '{wake_word}' in '{text}' (conf: {confidence:.2f})")
        return False
    
    def processing_loop(self):
        """Process audio chunks with VOSK"""
        print("[PROCESSING] Audio processing loop started")
        chunks_processed = 0
        
        while self.running:
            try:
                # Get audio data
                try:
                    audio_data = self.audio_queue.get(timeout=0.5)
                    chunks_processed += 1
                except queue.Empty:
                    continue
                
                # No complex filtering - let VOSK handle it
                
                # Log audio chunks periodically
                if chunks_processed % 200 == 1:
                    print(f"[AUDIO] Processed {chunks_processed} chunks")
                
                # Process with VOSK
                if self.recognizer.AcceptWaveform(audio_data):
                    # Final result
                    result = json.loads(self.recognizer.Result())
                    text = result.get("text", "").strip()
                    confidence = result.get("confidence", 0.0)
                    
                    if text and text != "the":  # Filter out the bogus "the" detections
                        print(f"[FINAL] '{text}' (confidence: {confidence:.2f})")
                        self.check_for_wake_words(text, confidence, is_partial=False)
                else:
                    # Partial result
                    partial_result = json.loads(self.recognizer.PartialResult())
                    partial = partial_result.get("partial", "").strip()
                    
                    if partial and len(partial.split()) >= 1 and partial != "the":  # Filter out "the"
                        print(f"[PARTIAL] '{partial}'")
                        # Check partials but don't count them for stats
                        self.check_for_wake_words(partial, 0.8, is_partial=True)
                        
            except Exception as e:
                logger.error(f"Processing error: {e}")
                if not self.running:
                    break
                    
        print("[PROCESSING] Audio processing loop stopped")
    
    def run_test(self):
        """Run the simple wake word test"""
        try:
            print("=" * 60)
            print("SIMPLE WAKE WORD DETECTION TEST")
            print("=" * 60)
            print("This test just listens for wake words and prints when detected")
            print(f"Wake words: {self.wake_words}")
            print("Say the wake words clearly and loudly")
            print("=" * 60)
            print()
            
            # Start audio stream using sounddevice (proven approach)
            print("[INIT] Starting audio stream with sounddevice...")
            self.stream = sd.RawInputStream(
                samplerate=16000,
                blocksize=2048,
                dtype="int16",
                channels=1,
                callback=self.audio_callback,
                device=None,
            )
            self.stream.start()
            print("[INIT] Audio stream started")
            
            # Start processing thread
            self.running = True
            processing_thread = threading.Thread(target=self.processing_loop, daemon=True)
            processing_thread.start()
            
            print("\n[READY] Listening for wake words...")
            print("Say 'octavia' or 'computer' clearly")
            print("Press Ctrl+C to stop\n")
            
            # Monitor for 90 seconds
            start_time = time.time()
            while time.time() - start_time < 90:
                time.sleep(5)
                
                elapsed = int(time.time() - start_time)
                print(f"[STATUS] Running for {elapsed}s - Wake words detected: {self.detected_count}")
                
            print(f"\n[DONE] Test completed. Total wake words detected: {self.detected_count}")
            
        except KeyboardInterrupt:
            print("\n[STOP] Test interrupted by user")
        except Exception as e:
            print(f"[ERROR] Test failed: {e}")
            import traceback
            traceback.print_exc()
            return 1
        finally:
            self.running = False
            if self.stream:
                try:
                    self.stream.stop()
                    self.stream.close()
                    print("[CLEANUP] Audio stream stopped")
                except Exception as e:
                    print(f"[ERROR] Error stopping stream: {e}")
            print("[CLEANUP] Test cleanup complete")
            
        return 0

def main():
    test = SimpleWakeWordTest()
    return test.run_test()

if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\nTest interrupted")
        sys.exit(0)
    except Exception as e:
        print(f"Fatal error: {e}")
        sys.exit(1)