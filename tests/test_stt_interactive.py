#!/usr/bin/env python3
"""
Interactive STT Testing Script for OCTAVIA
Tests Speech-to-Text service for 24/7 optimization
"""

import os
import sys
import re
import time
import numpy as np
import pyaudio
import logging
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Set NLTK data path
import nltk

nltk_data_path = str(project_root / "models" / "nltk_data")
if os.path.exists(nltk_data_path):
    nltk.data.path.insert(0, nltk_data_path)

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class InteractiveSTT:
    def __init__(self):
        self.stt_model = None
        self.audio_config = {
            "format": pyaudio.paInt16,
            "channels": 1,
            "rate": 16000,
            "chunk": 1024,
        }
        self.vad_model = None
        self.vad_utils = None
        self.preferred_devices = [
            ("kinect", re.compile(r"xbox nui", re.I)),  # Kinect devices
            ("oculus", re.compile(r"oculus", re.I)),  # VR headsets
            ("realtek", re.compile(r"realtek", re.I)),  # Common sound cards
            (
                "default",
                re.compile(r"microsoft sound mapper|primary", re.I),
            ),  # Fallbacks
        ]

    def initialize(self):
        """Initialize STT and VAD models for 24/7 operation"""
        print("Initializing STT and VAD models...")

        # Initialize faster-whisper
        try:
            from faster_whisper import WhisperModel

            models_dir = Path("models/faster-whisper")
            model_size = "base"  # Start with base for testing

            print(f"Loading faster-whisper {model_size} model...")
            self.stt_model = WhisperModel(
                model_size,
                device="cuda" if self._check_cuda() else "cpu",
                compute_type="float16" if self._check_cuda() else "float32",
                download_root=str(models_dir),
            )
            print(f"[OK] faster-whisper {model_size} model loaded")

        except Exception as e:
            print(f"[ERROR] Failed to load faster-whisper: {e}")
            return False

        # Initialize Silero VAD
        try:
            import torch

            print("Loading Silero VAD model...")
            vad_models_dir = Path("models/silero_vad")
            vad_models_dir.mkdir(exist_ok=True)

            # Set torch hub directory to our models folder
            original_hub_dir = torch.hub.get_dir()
            torch.hub.set_dir(str(vad_models_dir))

            try:
                # Load Silero VAD model
                model, utils = torch.hub.load(
                    repo_or_dir="snakers4/silero-vad",
                    model="silero_vad",
                    force_reload=False,
                    trust_repo=True,
                )

                self.vad_model = model
                (
                    get_speech_timestamps,
                    save_audio,
                    read_audio,
                    VADIterator,
                    collect_chunks,
                ) = utils
                self.vad_utils = {
                    "get_speech_timestamps": get_speech_timestamps,
                    "save_audio": save_audio,
                    "read_audio": read_audio,
                    "VADIterator": VADIterator,
                    "collect_chunks": collect_chunks,
                }

                model.eval()
                print("[OK] Silero VAD model loaded")

            finally:
                torch.hub.set_dir(original_hub_dir)

        except Exception as e:
            print(f"[WARNING] Failed to load Silero VAD: {e}")
            print("Will use simple volume-based VAD as fallback")

        return True

    def _check_cuda(self):
        """Check if CUDA is available"""
        try:
            import torch

            return torch.cuda.is_available()
        except:
            return False

    def test_audio_devices(self):
        """Select audio device with priority to Kinect and other preferred devices"""
        print("\nSelecting audio input device...")

        p = pyaudio.PyAudio()
        device_count = p.get_device_count()

        # Categorize devices
        categorized = {name: [] for name, _ in self.preferred_devices}
        categorized["other"] = []

        for i in range(device_count):
            try:
                info = p.get_device_info_by_index(i)
                if info["maxInputChannels"] > 0:  # Only input devices
                    device_name = info["name"]
                    matched = False

                    # Check against preferred devices
                    for category, pattern in self.preferred_devices:
                        if pattern.search(device_name):
                            categorized[category].append((i, info))
                            matched = True
                            break

                    if not matched:
                        categorized["other"].append((i, info))

            except:
                continue

        # Print categorized devices
        print("\nAvailable Audio Devices (Categorized):")
        print("=" * 60)

        selected_device = None

        # Try to select from preferred categories in order
        for category, _ in self.preferred_devices:
            if categorized[category]:
                print(f"\n{category.upper()} DEVICES:")
                for idx, (i, info) in enumerate(categorized[category]):
                    print(
                        f"[{i}] {info['name']} ({info['maxInputChannels']} ch, {info['defaultSampleRate']}Hz)"
                    )

                # Auto-select the first device in highest priority category
                selected_device = categorized[category][0][0]
                print(
                    f"\nAuto-selected: [{selected_device}] {categorized[category][0][1]['name']}"
                )
                break

        # Fallback to other devices if no preferred found
        if selected_device is None and categorized["other"]:
            print("\nOTHER DEVICES:")
            for idx, (i, info) in enumerate(categorized["other"]):
                print(
                    f"[{i}] {info['name']} ({info['maxInputChannels']} ch, {info['defaultSampleRate']}Hz)"
                )

            selected_device = categorized["other"][0][0]
            print(
                f"\nAuto-selected: [{selected_device}] {categorized['other'][0][1]['name']}"
            )

        p.terminate()
        return selected_device

    def record_with_vad(self, max_duration=10.0, silence_timeout=3.0):
        """Record audio using VAD to detect speech"""
        print(
            f"\nRecording with VAD (max {max_duration}s, silence timeout {silence_timeout}s)..."
        )
        print("Start speaking now...")

        device_id = self.test_audio_devices()
        if device_id is None:
            print("No suitable input device found!")
            return None

        p = pyaudio.PyAudio()
        stream = p.open(
            format=self.audio_config["format"],
            channels=self.audio_config["channels"],
            rate=self.audio_config["rate"],
            input=True,
            input_device_index=device_id,
            frames_per_buffer=self.audio_config["chunk"],
        )

        audio_frames = []
        start_time = time.time()
        speech_detected = False
        last_speech_time = start_time

        try:
            while True:
                current_time = time.time()
                elapsed = current_time - start_time

                if elapsed > max_duration:
                    print("Maximum duration reached")
                    break

                # Read audio chunk
                data = stream.read(
                    self.audio_config["chunk"], exception_on_overflow=False
                )
                audio_frames.append(data)

                # Simple volume-based VAD if Silero VAD not available
                if self.vad_model is None:
                    audio_chunk = np.frombuffer(data, dtype=np.int16)
                    volume = np.sqrt(np.mean(audio_chunk**2))

                    if volume > 100:  # Adjust threshold as needed
                        speech_detected = True
                        last_speech_time = current_time
                        print(".", end="", flush=True)
                    else:
                        if (
                            speech_detected
                            and (current_time - last_speech_time) > silence_timeout
                        ):
                            print("\nSilence detected - stopping recording")
                            break

                # TODO: Add Silero VAD processing for more accurate detection

        except KeyboardInterrupt:
            print("\nRecording interrupted by user")

        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()

        if not audio_frames:
            print("No audio recorded")
            return None

        # Combine all audio frames
        audio_data = b"".join(audio_frames)
        duration = len(audio_data) / (
            self.audio_config["rate"] * 2
        )  # 2 bytes per sample
        print(f"\nRecorded {duration:.2f}s of audio ({len(audio_data)} bytes)")

        return audio_data

    def transcribe_audio(self, audio_data):
        """Transcribe audio using faster-whisper"""
        if not self.stt_model or not audio_data:
            return ""

        print("Transcribing audio...")

        try:
            # Convert bytes to numpy array
            audio_np = np.frombuffer(audio_data, dtype=np.int16)
            audio_float = audio_np.astype(np.float32) / 32768.0

            print(
                f"Audio stats: {len(audio_float)} samples, max: {np.max(np.abs(audio_float)):.3f}"
            )

            # Transcribe with optimized parameters
            start_time = time.time()
            segments, info = self.stt_model.transcribe(
                audio_float,
                beam_size=5,
                language="en",
                vad_filter=False,  # We handle VAD ourselves
                condition_on_previous_text=False,
            )

            # Extract text
            segments_list = list(segments)
            transcript_parts = []

            for i, segment in enumerate(segments_list):
                text = segment.text.strip()
                transcript_parts.append(text)
                print(
                    f"Segment {i+1}: '{text}' ({segment.start:.2f}s - {segment.end:.2f}s)"
                )

            transcript = " ".join(transcript_parts).strip()
            transcription_time = time.time() - start_time

            print(f"\nTranscription completed in {transcription_time:.3f}s")
            print(
                f"Language: {info.language} (confidence: {info.language_probability:.3f})"
            )

            return transcript

        except Exception as e:
            print(f"Transcription error: {e}")
            return ""

    def save_audio_sample(self, audio_data, filename="test_audio.wav"):
        """Save audio data to WAV file for analysis"""
        try:
            import wave

            with wave.open(filename, "wb") as wav_file:
                wav_file.setnchannels(self.audio_config["channels"])
                wav_file.setsampwidth(2)  # 16-bit
                wav_file.setframerate(self.audio_config["rate"])
                wav_file.writeframes(audio_data)

            print(f"Audio saved to {filename}")

        except Exception as e:
            print(f"Failed to save audio: {e}")

    def run_interactive_test(self):
        """Run interactive STT testing"""
        print("=" * 60)
        print("OCTAVIA STT Interactive Testing")
        print("=" * 60)

        if not self.initialize():
            print("Failed to initialize STT system")
            return

        print("\nSTT system ready!")
        print("Commands:")
        print("  'record' - Record and transcribe speech")
        print("  'test' - Run quick transcription test")
        print("  'devices' - List audio devices")
        print("  'quit' - Exit")

        while True:
            try:
                command = input("\n>>> ").strip().lower()

                if command == "quit":
                    break
                elif command == "record":
                    audio_data = self.record_with_vad()
                    if audio_data:
                        # Save audio for analysis
                        timestamp = int(time.time())
                        filename = f"stt_test_{timestamp}.wav"
                        self.save_audio_sample(audio_data, filename)

                        # Transcribe
                        transcript = self.transcribe_audio(audio_data)
                        if transcript:
                            print(f"\n>>> TRANSCRIPTION: '{transcript}'")
                        else:
                            print("\n>>> NO SPEECH DETECTED")
                elif command == "test":
                    print("Running quick test with recorded audio...")
                    # You can add pre-recorded test audio here
                elif command == "devices":
                    self.test_audio_devices()
                elif command == "":
                    continue
                else:
                    print(f"Unknown command: {command}")

            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"Error: {e}")

        print("\nSTT testing complete!")


if __name__ == "__main__":
    stt_tester = InteractiveSTT()
    stt_tester.run_interactive_test()
