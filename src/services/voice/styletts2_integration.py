"""
Optimized StyleTTS2 Integration for 24/7 Operation
Pre-loads models and speaker embeddings for fastest response times
"""

import os
import sys
import logging
import time
import torch
import numpy as np
from typing import Optional, Dict, Any, List
import soundfile as sf
import io
import gc
import contextlib

# Set NLTK data path to local models directory BEFORE any NLTK usage
import nltk

nltk_data_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "models", "nltk_data")
)
if os.path.exists(nltk_data_path):
    # Clear existing paths and set our local path first
    nltk.data.path.clear()
    nltk.data.path.insert(0, nltk_data_path)
    # Set environment variable to ensure all NLTK operations use local data
    os.environ["NLTK_DATA"] = nltk_data_path


class OptimizedStyleTTS2Engine:
    """
    Optimized StyleTTS2 integration for 24/7 operation
    Pre-loads models and speaker embeddings for minimal latency
    """

    def __init__(self, styletts2_path: str = "models/styletts2"):
        self.logger = logging.getLogger(__name__)
        self.styletts2_path = os.path.abspath(styletts2_path)

        # Use styletts2 library for optimized performance
        self.use_library = True
        self.tts_engine = None

        # Voice cloning settings optimized for quality
        self.alpha = 0.3  # Timbre similarity (lower = more like reference)
        self.beta = 0.7  # Prosody similarity (higher = more like reference)

        # Performance settings for RTX 3060 12GB
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.sample_rate = 24000

        # Pre-loaded components for fastest response
        self.speaker_embeddings = {}
        self.model_ready = False
        self.warmup_completed = False

        # Performance tracking
        self.synthesis_times = []
        self.last_synthesis_time = 0

        # Default speaker for voice cloning
        self.default_speaker_file = None

        self.logger.info(
            f"OptimizedStyleTTS2Engine initialized for device: {self.device}"
        )

    def initialize(self, speaker_file: Optional[str] = None) -> bool:
        """Initialize optimized StyleTTS2 engine with pre-loading"""
        try:
            self.logger.debug(
                "Initializing optimized StyleTTS2 engine for 24/7 operation..."
            )

            # Try using styletts2 library first (faster and more stable)
            if self._initialize_with_library():

                # Set default speaker for voice cloning
                if speaker_file:
                    self.default_speaker_file = speaker_file
                    self.logger.info(f"Default speaker set: {speaker_file}")

                # Pre-load speaker embeddings if available
                self._preload_speaker_embeddings()

                # Warm up the model with a test synthesis
                self._warmup_model()

                self.model_ready = True
                return True

            self.logger.error("Failed to initialize StyleTTS2 with library")
            return False

        except Exception as e:
            self.logger.error(f"StyleTTS2 initialization failed: {e}")
            import traceback

            self.logger.error(traceback.format_exc())
            return False

    def _initialize_with_library(self) -> bool:
        """Initialize using styletts2 library"""
        try:
            # Patch torch.load first (needed for StyleTTS2)
            original_torch_load = torch.load

            def patched_torch_load(*args, **kwargs):
                kwargs.setdefault("weights_only", False)
                return original_torch_load(*args, **kwargs)

            torch.load = patched_torch_load

            # Suppress phonetic output that causes encoding issues
            import sys
            import io

            original_stdout = sys.stdout
            sys.stdout = io.StringIO()  # Temporarily capture stdout

            try:
                from styletts2 import tts
            finally:
                # Restore stdout after import
                captured_output = sys.stdout.getvalue()
                sys.stdout = original_stdout
                # Only log non-phonetic output
                if captured_output and not any(
                    char in captured_output for char in ["ɹ", "ˈ", "ɪ", "ŋ", "ɔ", "ʌ"]
                ):
                    self.logger.debug(
                        f"StyleTTS2 import output: {captured_output.strip()}"
                    )

            # Patch cached_path function to use local files
            utils_path = os.path.join(self.styletts2_path, "Utils")
            if os.path.exists(utils_path):

                # Save original cached_path function
                original_cached_path = tts.cached_path

                def local_cached_path(
                    url_or_filename, cache_dir=None, force_download=False, **kwargs
                ):
                    # Map URLs to local files
                    url_to_local = {
                        tts.ASR_CONFIG_URL: os.path.join(
                            utils_path, "ASR", "config.yml"
                        ),
                        tts.ASR_CHECKPOINT_URL: os.path.join(
                            utils_path, "ASR", "epoch_00080.pth"
                        ),
                        tts.F0_CHECKPOINT_URL: os.path.join(
                            utils_path, "JDC", "bst.t7"
                        ),
                        tts.BERT_CONFIG_URL: os.path.join(
                            utils_path, "PLBERT", "config.yml"
                        ),
                        tts.BERT_CHECKPOINT_URL: os.path.join(
                            utils_path, "PLBERT", "step_1000000.t7"
                        ),
                    }

                    # If this is one of our URLs, return local path
                    if url_or_filename in url_to_local:
                        local_file = url_to_local[url_or_filename]
                        if os.path.exists(local_file):
                            return local_file

                    # For other URLs, use original function
                    return original_cached_path(
                        url_or_filename, cache_dir, force_download, **kwargs
                    )

                # Apply the patch
                tts.cached_path = local_cached_path
                self.logger.debug("Applied cached_path patch for local Utils files")

            # Find model files for LibriTTS (better for voice cloning)
            checkpoint_paths = [
                os.path.join(
                    self.styletts2_path, "Models", "LibriTTS", "epochs_2nd_00020.pth"
                ),
                os.path.join(
                    self.styletts2_path, "Models", "LJSpeech", "epochs_2nd_00020.pth"
                ),
            ]

            config_paths = [
                os.path.join(self.styletts2_path, "Models", "LibriTTS", "config.yml"),
                os.path.join(self.styletts2_path, "Models", "LJSpeech", "config.yml"),
            ]

            checkpoint_path = None
            config_path = None

            # Find checkpoint
            for path in checkpoint_paths:
                if os.path.exists(path):
                    checkpoint_path = path
                    self.logger.debug(f"Found checkpoint: {checkpoint_path}")
                    break

            # Find config
            for path in config_paths:
                if os.path.exists(path):
                    config_path = path
                    self.logger.debug(f"Found config: {config_path}")
                    break

            if not checkpoint_path or not config_path:
                self.logger.error("Required model files not found")
                return False

            # Initialize StyleTTS2 engine
            self.tts_engine = tts.StyleTTS2(
                model_checkpoint_path=str(checkpoint_path), config_path=str(config_path)
            )

            self.logger.debug("StyleTTS2 library engine initialized")
            return True

        except ImportError:
            self.logger.error("styletts2 library not available")
            return False
        except Exception as e:
            self.logger.error(f"Library initialization failed: {e}")
            return False

    def _preload_speaker_embeddings(self):
        """Pre-compute speaker embeddings for faster synthesis"""
        try:
            if not self.default_speaker_file or not os.path.exists(
                self.default_speaker_file
            ):
                self.logger.warning(
                    "No default speaker file for pre-loading embeddings"
                )
                return

            self.logger.debug("Pre-loading speaker embeddings...")

            # Pre-compute embedding using the same process as synthesis
            # This will cache it in the TTS engine for faster access
            test_text = "Pre-loading speaker embedding."

            start_time = time.time()
            # Suppress phonetic output during pre-loading
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
                io.StringIO()
            ):
                _ = self.tts_engine.inference(
                    text=test_text,
                    target_voice_path=self.default_speaker_file,
                    alpha=self.alpha,
                    beta=self.beta,
                    diffusion_steps=5,
                    embedding_scale=1.0,
                    output_wav_file=None,
                )

            preload_time = time.time() - start_time
            self.logger.debug(f"Speaker embeddings pre-loaded in {preload_time:.2f}s")

        except Exception as e:
            self.logger.warning(f"Failed to pre-load speaker embeddings: {e}")

    def _warmup_model(self):
        """Warm up the model with test synthesis for consistent performance"""
        try:
            warmup_texts = [
                "Model warmup test one.",
                "Testing voice synthesis performance.",
                "Optimizing for twenty four seven operation.",
            ]

            total_warmup_time = 0

            for i, text in enumerate(warmup_texts):
                start_time = time.time()

                if self.default_speaker_file:
                    # Test voice cloning warmup with output suppression
                    with contextlib.redirect_stdout(
                        io.StringIO()
                    ), contextlib.redirect_stderr(io.StringIO()):
                        _ = self.tts_engine.inference(
                            text=text,
                            target_voice_path=self.default_speaker_file,
                            alpha=self.alpha,
                            beta=self.beta,
                            diffusion_steps=5,
                            embedding_scale=1.0,
                            output_wav_file=None,
                        )
                else:
                    # Test default synthesis warmup with output suppression
                    with contextlib.redirect_stdout(
                        io.StringIO()
                    ), contextlib.redirect_stderr(io.StringIO()):
                        _ = self.tts_engine.inference(
                            text=text,
                            diffusion_steps=5,
                            embedding_scale=1.0,
                            output_wav_file=None,
                        )

                warmup_time = time.time() - start_time
                total_warmup_time += warmup_time
                self.logger.debug(f"Warmup {i+1}: {warmup_time:.2f}s")

            avg_warmup_time = total_warmup_time / len(warmup_texts)
            self.warmup_completed = True

            self.logger.debug(
                f"Model warmup completed. Average time: {avg_warmup_time:.2f}s"
            )

            # Clear GPU memory after warmup
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as e:
            self.logger.warning(f"Model warmup failed: {e}")

    def synthesize_speech(
        self,
        text: str,
        voice_id: str = "default",
        speed: float = 1.0,
        output_format: str = "wav",
        speaker_file: Optional[str] = None,
    ) -> Optional[bytes]:
        """
        Fast speech synthesis optimized for 24/7 operation
        """
        if not self.model_ready:
            self.logger.error("StyleTTS2 not ready for synthesis")
            return None

        synthesis_start = time.time()

        try:
            self.logger.debug(f"Synthesizing: '{text[:50]}...' with voice cloning")

            # Use provided speaker file or default
            target_speaker = speaker_file or self.default_speaker_file

            # Fast synthesis using pre-loaded models
            if target_speaker and os.path.exists(target_speaker):
                # Voice cloning synthesis with stdout/stderr suppression
                with contextlib.redirect_stdout(
                    io.StringIO()
                ), contextlib.redirect_stderr(io.StringIO()):
                    audio = self.tts_engine.inference(
                        text=text,
                        target_voice_path=target_speaker,
                        alpha=self.alpha,
                        beta=self.beta,
                        diffusion_steps=5,  # Optimized for speed vs quality
                        embedding_scale=1.0,
                        output_wav_file=None,
                    )
            else:
                # Default voice synthesis with stdout/stderr suppression
                with contextlib.redirect_stdout(
                    io.StringIO()
                ), contextlib.redirect_stderr(io.StringIO()):
                    audio = self.tts_engine.inference(
                        text=text,
                        diffusion_steps=5,
                        embedding_scale=1.0,
                        output_wav_file=None,
                    )

            if audio is None:
                self.logger.error("TTS engine returned None")
                return None

            # Convert to bytes with optimal settings for 24kHz
            audio_bytes = self._audio_to_bytes(audio)

            # Track performance
            synthesis_time = time.time() - synthesis_start
            self.synthesis_times.append(synthesis_time)
            self.last_synthesis_time = synthesis_time

            # Keep only last 100 measurements for performance tracking
            if len(self.synthesis_times) > 100:
                self.synthesis_times = self.synthesis_times[-100:]

            self.logger.info(
                f"Synthesis completed in {synthesis_time:.3f}s ({len(audio_bytes)} bytes)"
            )

            return audio_bytes

        except Exception as e:
            self.logger.error(f"Speech synthesis failed: {e}")
            import traceback

            self.logger.error(traceback.format_exc())
            return None

    def _audio_to_bytes(self, audio_data) -> bytes:
        """Convert audio data to WAV bytes optimized for 24kHz"""
        try:
            # Handle different audio data formats
            if hasattr(audio_data, "cpu"):
                # PyTorch tensor
                audio_np = audio_data.cpu().numpy()
            elif isinstance(audio_data, np.ndarray):
                # NumPy array
                audio_np = audio_data
            else:
                # Try converting to numpy
                audio_np = np.array(audio_data)

            # Ensure proper shape (1D array)
            if audio_np.ndim > 1:
                audio_np = audio_np.squeeze()

            # Normalize to [-1, 1] range
            if audio_np.max() > 1.0 or audio_np.min() < -1.0:
                audio_np = audio_np / max(abs(audio_np.max()), abs(audio_np.min()))

            # Create WAV bytes
            buffer = io.BytesIO()
            sf.write(buffer, audio_np, self.sample_rate, format="WAV")
            buffer.seek(0)

            return buffer.getvalue()

        except Exception as e:
            self.logger.error(f"Audio conversion failed: {e}")
            return b""

    def clone_voice(self, voice_id: str, reference_audio_path: str) -> bool:
        """Clone a voice for later use"""
        try:
            if not os.path.exists(reference_audio_path):
                self.logger.error(f"Reference audio not found: {reference_audio_path}")
                return False

            # Store voice profile (styletts2 library handles embedding internally)
            self.speaker_embeddings[voice_id] = {
                "path": reference_audio_path,
                "created_at": time.time(),
            }

            self.logger.info(f"Voice cloned: {voice_id}")
            return True

        except Exception as e:
            self.logger.error(f"Voice cloning failed: {e}")
            return False

    def list_voices(self) -> List[Dict[str, Any]]:
        """List available voices"""
        voices = [{"id": "default", "name": "Default Voice", "is_default": True}]

        for voice_id, profile in self.speaker_embeddings.items():
            voices.append(
                {
                    "id": voice_id,
                    "name": voice_id,
                    "is_default": False,
                    "created_at": profile.get("created_at", 0),
                }
            )

        return voices

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics for monitoring"""
        if not self.synthesis_times:
            return {"status": "no_data"}

        avg_time = sum(self.synthesis_times) / len(self.synthesis_times)
        min_time = min(self.synthesis_times)
        max_time = max(self.synthesis_times)

        return {
            "status": "active",
            "synthesis_count": len(self.synthesis_times),
            "avg_synthesis_time": round(avg_time, 3),
            "min_synthesis_time": round(min_time, 3),
            "max_synthesis_time": round(max_time, 3),
            "last_synthesis_time": round(self.last_synthesis_time, 3),
            "warmup_completed": self.warmup_completed,
            "device": str(self.device),
            "gpu_memory_used": (
                self._get_gpu_memory() if torch.cuda.is_available() else "N/A"
            ),
        }

    def _get_gpu_memory(self) -> str:
        """Get current GPU memory usage"""
        try:
            if torch.cuda.is_available():
                memory_used = torch.cuda.memory_allocated(0) / 1024**3  # GB
                memory_total = (
                    torch.cuda.get_device_properties(0).total_memory / 1024**3
                )  # GB
                return f"{memory_used:.1f}GB / {memory_total:.1f}GB"
        except:
            pass
        return "Unknown"

    def optimize_memory(self):
        """Optimize GPU memory usage for long-running operation"""
        try:
            if torch.cuda.is_available():
                # Clear unused cache
                torch.cuda.empty_cache()

                # Force garbage collection
                gc.collect()

                self.logger.debug("GPU memory optimized")

        except Exception as e:
            self.logger.warning(f"Memory optimization failed: {e}")

    def get_health_status(self) -> Dict[str, Any]:
        """Get comprehensive health status for monitoring"""
        return {
            "initialized": self.model_ready,
            "warmup_completed": self.warmup_completed,
            "device": str(self.device),
            "using_library": self.use_library,
            "styletts2_path": self.styletts2_path,
            "voice_count": len(self.speaker_embeddings) + 1,  # +1 for default
            "sample_rate": self.sample_rate,
            "has_default_speaker": self.default_speaker_file is not None,
            "performance": self.get_performance_stats(),
        }

    def shutdown(self):
        """Clean shutdown for 24/7 operation"""
        try:
            self.logger.info("Shutting down OptimizedStyleTTS2Engine...")

            # Clear resources
            self.tts_engine = None
            self.speaker_embeddings.clear()
            self.synthesis_times.clear()

            # Clear GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Force garbage collection
            gc.collect()

            self.model_ready = False
            self.logger.info("StyleTTS2 engine shutdown completed")

        except Exception as e:
            self.logger.error(f"Shutdown error: {e}")


def test_optimized_styletts2(styletts2_path: str, speaker_file: str = None):
    """Test optimized StyleTTS2 integration"""
    print(f"Testing OptimizedStyleTTS2Engine from: {styletts2_path}")

    # Initialize engine
    engine = OptimizedStyleTTS2Engine(styletts2_path)

    if not engine.initialize(speaker_file):
        print("[FAIL] Initialization failed")
        return False

    print("[OK] Engine initialized and warmed up")

    # Test synthesis performance
    test_texts = [
        "Hello, this is OCTAVIA testing optimized voice synthesis.",
        "Performance testing for twenty four seven operation.",
        "Voice cloning with StyleTTS2 library integration.",
    ]

    for i, text in enumerate(test_texts):
        start_time = time.time()
        audio_bytes = engine.synthesize_speech(text, speaker_file=speaker_file)
        synthesis_time = time.time() - start_time

        if audio_bytes:
            print(f"[OK] Test {i+1}: {synthesis_time:.3f}s ({len(audio_bytes)} bytes)")

            # Save test output
            with open(f"test_optimized_{i+1}.wav", "wb") as f:
                f.write(audio_bytes)
        else:
            print(f"[FAIL] Test {i+1} failed")
            return False

    # Show performance stats
    stats = engine.get_performance_stats()
    print(f"[OK] Performance stats: {stats}")

    # Show health status
    health = engine.get_health_status()
    print(f"[OK] Health status: {health}")

    engine.shutdown()
    return True


if __name__ == "__main__":
    import sys

    styletts2_path = sys.argv[1] if len(sys.argv) > 1 else "models/styletts2"
    speaker_file = sys.argv[2] if len(sys.argv) > 2 else None

    test_optimized_styletts2(styletts2_path, speaker_file)
