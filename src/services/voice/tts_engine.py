"""
StyleTTS2 Engine - Core TTS Engine Implementation
Enterprise-grade text-to-speech engine with advanced features
Separated from integration for better modularity and testing
"""

import os
import sys
import logging
import time
import warnings
import torch
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
import soundfile as sf
import io
import gc
import contextlib
import threading
from dataclasses import dataclass
from pathlib import Path

# Suppress PyTorch warnings from StyleTTS2 models for cleaner logs
warnings.filterwarnings("ignore", message=".*torch.nn.utils.weight_norm.*")
warnings.filterwarnings("ignore", message=".*dropout.*num_layers.*")
warnings.filterwarnings("ignore", category=FutureWarning, message=".*weight_norm.*")
warnings.filterwarnings("ignore", category=UserWarning, message=".*dropout.*num_layers.*")

# Set NLTK data path to local models directory BEFORE any NLTK usage
import nltk

nltk_data_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "models", "StyleTTS2", "nltk_data")
)
if os.path.exists(nltk_data_path):
    # Clear existing paths and set our local path first
    nltk.data.path.clear()
    nltk.data.path.insert(0, nltk_data_path)
    # Set environment variable to ensure all NLTK operations use local data
    os.environ["NLTK_DATA"] = nltk_data_path


@dataclass(frozen=True)
class StyleTTS2Config:
    """
    StyleTTS2 engine configuration
    Immutable configuration for consistent performance
    """
    
    # Model paths
    STYLETTS2_PATH: Path = Path("models/styletts2")
    UTILS_PATH: Path = Path("models/StyleTTS2/Utils")
    MODELS_PATH: Path = Path("models/StyleTTS2/Models")
    
    # Model selection (LibriTTS is better for voice cloning)
    PREFERRED_MODEL: str = "LibriTTS"  # LibriTTS or LJSpeech
    
    # Voice cloning settings
    ALPHA: float = 0.3  # Timbre similarity (lower = more like reference)
    BETA: float = 0.7   # Prosody similarity (higher = more like reference)
    
    # Performance settings
    DEVICE: str = "cuda:0" if torch.cuda.is_available() else "cpu"
    SAMPLE_RATE: int = 24000
    
    # Synthesis settings for quality vs speed
    DIFFUSION_STEPS: int = 5  # Lower = faster, higher = better quality
    EMBEDDING_SCALE: float = 1.0
    
    # Performance optimization
    WARMUP_ENABLED: bool = True
    PRELOAD_SPEAKERS: bool = True
    CACHE_SPEAKERS: bool = True
    
    # Memory management
    CLEANUP_INTERVAL: int = 50  # Cleanup every N syntheses
    GPU_MEMORY_FRACTION: float = 0.8


class StyleTTS2Engine:
    """
    Core StyleTTS2 engine with enterprise-grade features
    Handles model loading, speaker management, and synthesis
    """
    
    def __init__(self, config: StyleTTS2Config = None):
        self.logger = logging.getLogger(__name__)
        self.config = config or StyleTTS2Config()
        
        # Core components
        self.tts_engine = None
        self.model_ready = False
        
        # Speaker management
        self.speaker_cache = {}  # Cache speaker embeddings
        self.default_speaker_file = None
        
        # Performance tracking
        self.stats = {
            "total_syntheses": 0,
            "successful_syntheses": 0,
            "failed_syntheses": 0,
            "total_synthesis_time": 0,
            "total_audio_duration": 0,
            "synthesis_times": [],
            "model_load_time": 0,
            "warmup_completed": False,
            "cleanup_count": 0,
            "speaker_cache_hits": 0,
            "speaker_cache_misses": 0
        }
        
        # Thread safety
        self._stats_lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._speaker_lock = threading.Lock()
        
        # Cleanup tracking
        self._synthesis_count = 0
        
        self.logger.info(f"StyleTTS2 Engine initialized with device: {self.config.DEVICE}")
    
    def initialize(self, default_speaker_file: str = None) -> bool:
        """
        Initialize the StyleTTS2 engine with model loading and warmup
        
        Args:
            default_speaker_file: Path to default speaker reference file
        """
        init_start = time.time()
        
        try:
            self.logger.info("Initializing StyleTTS2 engine...")
            
            # Store default speaker
            if default_speaker_file and os.path.exists(default_speaker_file):
                self.default_speaker_file = default_speaker_file
                self.logger.info(f"Default speaker set: {default_speaker_file}")
            
            # Initialize with library
            if not self._initialize_with_library():
                return False
            
            # Pre-load speaker embeddings if enabled
            if self.config.PRELOAD_SPEAKERS and self.default_speaker_file:
                self._preload_default_speaker()
            
            # Warm up the model if enabled
            if self.config.WARMUP_ENABLED:
                self._warmup_model()
            
            # Record initialization time
            init_time = time.time() - init_start
            with self._stats_lock:
                self.stats["model_load_time"] = init_time
                self.model_ready = True
            
            self.logger.info(f"StyleTTS2 engine initialized in {init_time:.2f}s")
            return True
            
        except Exception as e:
            self.logger.error(f"StyleTTS2 initialization failed: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            return False
    
    def _initialize_with_library(self) -> bool:
        """Initialize using styletts2 library with local model paths"""
        try:
            # Patch torch.load for StyleTTS2 compatibility
            original_torch_load = torch.load
            
            def patched_torch_load(*args, **kwargs):
                kwargs.setdefault("weights_only", False)
                return original_torch_load(*args, **kwargs)
            
            torch.load = patched_torch_load
            
            # Suppress phonetic output during import
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                from styletts2 import tts
            
            # Patch cached_path to use local files
            self._patch_cached_path(tts)
            
            # Find model files
            checkpoint_path, config_path = self._find_model_files()
            if not checkpoint_path or not config_path:
                self.logger.error("Required model files not found")
                return False
            
            # Initialize StyleTTS2 engine
            with self._model_lock:
                self.tts_engine = tts.StyleTTS2(
                    model_checkpoint_path=str(checkpoint_path),
                    config_path=str(config_path)
                )
            
            self.logger.info("StyleTTS2 library engine initialized")
            return True
            
        except ImportError:
            self.logger.error("styletts2 library not available")
            return False
        except Exception as e:
            self.logger.error(f"Library initialization failed: {e}")
            return False
    
    def _patch_cached_path(self, tts_module):
        """Patch cached_path function to use local Utils files"""
        utils_path = self.config.UTILS_PATH
        
        if not utils_path.exists():
            self.logger.warning(f"Utils path not found: {utils_path}")
            return
        
        # Save original function
        original_cached_path = tts_module.cached_path
        
        def local_cached_path(url_or_filename, cache_dir=None, force_download=False, **kwargs):
            # Map URLs to local files
            url_to_local = {
                tts_module.ASR_CONFIG_URL: utils_path / "ASR" / "config.yml",
                tts_module.ASR_CHECKPOINT_URL: utils_path / "ASR" / "epoch_00080.pth",
                tts_module.F0_CHECKPOINT_URL: utils_path / "JDC" / "bst.t7",
                tts_module.BERT_CONFIG_URL: utils_path / "PLBERT" / "config.yml",
                tts_module.BERT_CHECKPOINT_URL: utils_path / "PLBERT" / "step_1000000.t7",
            }
            
            # Check if this is one of our URLs
            if url_or_filename in url_to_local:
                local_file = url_to_local[url_or_filename]
                if local_file.exists():
                    return str(local_file)
            
            # Use original function for other URLs
            return original_cached_path(url_or_filename, cache_dir, force_download, **kwargs)
        
        # Apply the patch
        tts_module.cached_path = local_cached_path
        self.logger.debug("Applied cached_path patch for local Utils files")
    
    def _find_model_files(self) -> Tuple[Optional[Path], Optional[Path]]:
        """Find the best available model files"""
        models_path = self.config.MODELS_PATH
        
        # Preferred order: LibriTTS (better for cloning), then LJSpeech
        model_options = ["LibriTTS", "LJSpeech"] if self.config.PREFERRED_MODEL == "LibriTTS" else ["LJSpeech", "LibriTTS"]
        
        for model_name in model_options:
            model_dir = models_path / model_name
            checkpoint_path = model_dir / "epochs_2nd_00020.pth"
            config_path = model_dir / "config.yml"
            
            if checkpoint_path.exists() and config_path.exists():
                self.logger.info(f"Using {model_name} model")
                return checkpoint_path, config_path
        
        self.logger.error(f"No valid model found in {models_path}")
        return None, None
    
    def _preload_default_speaker(self):
        """Pre-load default speaker embedding for faster synthesis"""
        if not self.default_speaker_file:
            return
        
        try:
            self.logger.info("Pre-loading default speaker embedding...")
            start_time = time.time()
            
            # Perform a quick synthesis to cache the speaker embedding
            test_text = "Pre-loading speaker embedding."
            
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                _ = self.tts_engine.inference(
                    text=test_text,
                    target_voice_path=self.default_speaker_file,
                    alpha=self.config.ALPHA,
                    beta=self.config.BETA,
                    diffusion_steps=self.config.DIFFUSION_STEPS,
                    embedding_scale=self.config.EMBEDDING_SCALE,
                    output_wav_file=None,
                )
            
            preload_time = time.time() - start_time
            self.logger.info(f"Default speaker pre-loaded in {preload_time:.2f}s")
            
            # Cache the speaker
            with self._speaker_lock:
                self.speaker_cache[self.default_speaker_file] = {
                    "preloaded": True,
                    "load_time": preload_time,
                    "last_used": time.time()
                }
            
        except Exception as e:
            self.logger.warning(f"Failed to pre-load default speaker: {e}")
    
    def _warmup_model(self):
        """Warm up the model with test syntheses for consistent performance"""
        try:
            self.logger.info("Warming up StyleTTS2 model...")
            
            warmup_texts = [
                "Model warmup test one.",
                "Testing voice synthesis performance.",
                "Optimizing for production operation."
            ]
            
            total_warmup_time = 0
            
            for i, text in enumerate(warmup_texts):
                start_time = time.time()
                
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    if self.default_speaker_file:
                        # Test with voice cloning
                        _ = self.tts_engine.inference(
                            text=text,
                            target_voice_path=self.default_speaker_file,
                            alpha=self.config.ALPHA,
                            beta=self.config.BETA,
                            diffusion_steps=self.config.DIFFUSION_STEPS,
                            embedding_scale=self.config.EMBEDDING_SCALE,
                            output_wav_file=None,
                        )
                    else:
                        # Test with default voice
                        _ = self.tts_engine.inference(
                            text=text,
                            diffusion_steps=self.config.DIFFUSION_STEPS,
                            embedding_scale=self.config.EMBEDDING_SCALE,
                            output_wav_file=None,
                        )
                
                warmup_time = time.time() - start_time
                total_warmup_time += warmup_time
                self.logger.debug(f"Warmup {i+1}: {warmup_time:.2f}s")
            
            avg_warmup_time = total_warmup_time / len(warmup_texts)
            
            with self._stats_lock:
                self.stats["warmup_completed"] = True
            
            self.logger.info(f"Model warmup completed. Average time: {avg_warmup_time:.2f}s")
            
            # Clear GPU memory after warmup
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        except Exception as e:
            self.logger.warning(f"Model warmup failed: {e}")
    
    def synthesize_speech(
        self,
        text: str,
        speaker_file: str = None,
        voice_settings: Dict[str, float] = None
    ) -> Optional[bytes]:
        """
        Synthesize speech from text with optional voice cloning
        
        Args:
            text: Text to synthesize
            speaker_file: Optional speaker reference file (uses default if None)
            voice_settings: Optional voice settings override
            
        Returns:
            Audio bytes in WAV format or None if failed
        """
        if not self.model_ready:
            self.logger.error("StyleTTS2 engine not ready")
            return None
        
        synthesis_start = time.time()
        
        try:
            # Increment synthesis counter and cleanup if needed
            self._synthesis_count += 1
            if self._synthesis_count % self.config.CLEANUP_INTERVAL == 0:
                self._perform_cleanup()
            
            # Use provided speaker or default
            target_speaker = speaker_file or self.default_speaker_file
            
            # Use provided settings or defaults
            alpha = voice_settings.get("alpha", self.config.ALPHA) if voice_settings else self.config.ALPHA
            beta = voice_settings.get("beta", self.config.BETA) if voice_settings else self.config.BETA
            diffusion_steps = voice_settings.get("diffusion_steps", self.config.DIFFUSION_STEPS) if voice_settings else self.config.DIFFUSION_STEPS
            
            self.logger.debug(f"Synthesizing: '{text[:50]}...' with speaker: {target_speaker}")
            
            # Track speaker cache usage
            if target_speaker:
                with self._speaker_lock:
                    if target_speaker in self.speaker_cache:
                        self.stats["speaker_cache_hits"] += 1
                        self.speaker_cache[target_speaker]["last_used"] = time.time()
                    else:
                        self.stats["speaker_cache_misses"] += 1
            
            # Perform synthesis with output suppression
            with self._model_lock:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    if target_speaker and os.path.exists(target_speaker):
                        # Voice cloning synthesis
                        audio = self.tts_engine.inference(
                            text=text,
                            target_voice_path=target_speaker,
                            alpha=alpha,
                            beta=beta,
                            diffusion_steps=diffusion_steps,
                            embedding_scale=self.config.EMBEDDING_SCALE,
                            output_wav_file=None,
                        )
                    else:
                        # Default voice synthesis
                        audio = self.tts_engine.inference(
                            text=text,
                            diffusion_steps=diffusion_steps,
                            embedding_scale=self.config.EMBEDDING_SCALE,
                            output_wav_file=None,
                        )
            
            if audio is None:
                raise RuntimeError("TTS engine returned None")
            
            # Convert to bytes
            audio_bytes = self._audio_to_bytes(audio)
            
            # Update statistics
            synthesis_time = time.time() - synthesis_start
            audio_duration = len(audio) / self.config.SAMPLE_RATE if hasattr(audio, '__len__') else 0
            
            with self._stats_lock:
                self.stats["total_syntheses"] += 1
                self.stats["successful_syntheses"] += 1
                self.stats["total_synthesis_time"] += synthesis_time
                self.stats["total_audio_duration"] += audio_duration
                self.stats["synthesis_times"].append(synthesis_time)
                
                # Keep only recent synthesis times
                if len(self.stats["synthesis_times"]) > 100:
                    self.stats["synthesis_times"] = self.stats["synthesis_times"][-100:]
            
            self.logger.debug(f"Synthesis completed in {synthesis_time:.3f}s ({len(audio_bytes)} bytes)")
            return audio_bytes
            
        except Exception as e:
            synthesis_time = time.time() - synthesis_start
            
            with self._stats_lock:
                self.stats["total_syntheses"] += 1
                self.stats["failed_syntheses"] += 1
            
            self.logger.error(f"Speech synthesis failed: {e}")
            return None
    
    def _audio_to_bytes(self, audio_data) -> bytes:
        """Convert audio data to WAV bytes"""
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
            sf.write(buffer, audio_np, self.config.SAMPLE_RATE, format="WAV")
            buffer.seek(0)
            
            return buffer.getvalue()
            
        except Exception as e:
            self.logger.error(f"Audio conversion failed: {e}")
            return b""
    
    def _perform_cleanup(self):
        """Periodic cleanup to maintain performance"""
        try:
            # Clear GPU cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Force garbage collection
            gc.collect()
            
            with self._stats_lock:
                self.stats["cleanup_count"] += 1
            
            self.logger.debug(f"Performed cleanup #{self.stats['cleanup_count']}")
            
        except Exception as e:
            self.logger.warning(f"Cleanup error: {e}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive engine statistics"""
        with self._stats_lock:
            stats = self.stats.copy()
        
        # Calculate derived metrics
        if stats["total_syntheses"] > 0:
            stats["success_rate"] = stats["successful_syntheses"] / stats["total_syntheses"]
            stats["average_synthesis_time"] = stats["total_synthesis_time"] / stats["successful_syntheses"] if stats["successful_syntheses"] > 0 else 0
        else:
            stats["success_rate"] = 0.0
            stats["average_synthesis_time"] = 0.0
        
        if stats["synthesis_times"]:
            stats["recent_avg_synthesis_time"] = np.mean(stats["synthesis_times"])
            stats["recent_min_synthesis_time"] = np.min(stats["synthesis_times"])
            stats["recent_max_synthesis_time"] = np.max(stats["synthesis_times"])
        else:
            stats["recent_avg_synthesis_time"] = 0.0
            stats["recent_min_synthesis_time"] = 0.0
            stats["recent_max_synthesis_time"] = 0.0
        
        # Add configuration info
        stats["config"] = {
            "model_path": str(self.config.STYLETTS2_PATH),
            "preferred_model": self.config.PREFERRED_MODEL,
            "device": self.config.DEVICE,
            "sample_rate": self.config.SAMPLE_RATE,
            "diffusion_steps": self.config.DIFFUSION_STEPS,
            "default_speaker": self.default_speaker_file
        }
        
        # Add speaker cache info
        with self._speaker_lock:
            stats["speaker_cache"] = {
                "size": len(self.speaker_cache),
                "hits": stats["speaker_cache_hits"],
                "misses": stats["speaker_cache_misses"],
                "hit_rate": stats["speaker_cache_hits"] / max(stats["speaker_cache_hits"] + stats["speaker_cache_misses"], 1)
            }
        
        return stats
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get engine health status"""
        stats = self.get_statistics()
        
        issues = []
        
        # Check model status
        if not self.model_ready:
            issues.append("model_not_ready")
        
        # Check success rate
        if stats["total_syntheses"] > 5 and stats["success_rate"] < 0.95:
            issues.append("low_success_rate")
        
        # Check synthesis speed
        if stats["recent_avg_synthesis_time"] > 10.0:  # Very slow
            issues.append("slow_synthesis")
        
        # Check GPU memory if available
        if torch.cuda.is_available():
            try:
                free_memory = torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated(0)
                if free_memory < 500 * 1024 * 1024:  # Less than 500MB
                    issues.append("low_gpu_memory")
            except:
                pass
        
        # Determine overall status
        if not issues:
            status = "healthy"
        elif len(issues) == 1 and issues[0] in ["slow_synthesis"]:
            status = "degraded"
        else:
            status = "unhealthy"
        
        return {
            "status": status,
            "model_ready": self.model_ready,
            "warmup_completed": stats["warmup_completed"],
            "total_syntheses": stats["total_syntheses"],
            "success_rate": stats["success_rate"],
            "avg_synthesis_time": stats["recent_avg_synthesis_time"],
            "issues": issues,
            "speaker_cache_hit_rate": stats["speaker_cache"]["hit_rate"]
        }
    
    def shutdown(self):
        """Clean shutdown of the TTS engine"""
        try:
            self.logger.info("Shutting down StyleTTS2 engine...")
            
            # Clear speaker cache
            with self._speaker_lock:
                self.speaker_cache.clear()
            
            # Clear model
            with self._model_lock:
                if self.tts_engine:
                    del self.tts_engine
                    self.tts_engine = None
            
            # Clear GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Force garbage collection
            gc.collect()
            
            with self._stats_lock:
                self.model_ready = False
            
            self.logger.info("StyleTTS2 engine shutdown complete")
            
        except Exception as e:
            self.logger.error(f"Error during shutdown: {e}")


# Convenience function
def create_styletts2_engine(
    styletts2_path: str = "models/styletts2",
    speaker_file: str = None,
    config: StyleTTS2Config = None
) -> StyleTTS2Engine:
    """Create and initialize StyleTTS2 engine"""
    engine = StyleTTS2Engine(config)
    
    if not engine.initialize(speaker_file):
        raise RuntimeError("Failed to initialize StyleTTS2 engine")
    
    return engine


if __name__ == "__main__":
    # Test the StyleTTS2 engine
    def test_styletts2_engine():
        print("Testing StyleTTS2 Engine...")
        
        try:
            # Create and initialize
            config = StyleTTS2Config(
                WARMUP_ENABLED=True,
                PRELOAD_SPEAKERS=True
            )
            
            engine = StyleTTS2Engine(config)
            
            # Test with speaker file if provided
            speaker_file = "models/StyleTTS2/speakers/jarvis_speaker.wav" if os.path.exists("models/StyleTTS2/speakers/jarvis_speaker.wav") else None
            
            if not engine.initialize(speaker_file):
                print("Failed to initialize engine")
                return
            
            print("Engine initialized successfully")
            
            # Test synthesis
            test_text = "Hello, this is a test of the StyleTTS2 engine."
            audio_bytes = engine.synthesize_speech(test_text)
            
            if audio_bytes:
                print(f"Synthesis successful: {len(audio_bytes)} bytes")
                
                # Save test output
                with open("test_styletts2_engine.wav", "wb") as f:
                    f.write(audio_bytes)
                print("Test audio saved to test_styletts2_engine.wav")
            else:
                print("Synthesis failed")
            
            # Get statistics
            stats = engine.get_statistics()
            print(f"Success rate: {stats['success_rate']:.2%}")
            print(f"Average synthesis time: {stats['average_synthesis_time']:.3f}s")
            
            # Get health status
            health = engine.get_health_status()
            print(f"Health status: {health['status']}")
            
        except Exception as e:
            print(f"Test failed: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if 'engine' in locals():
                engine.shutdown()
            print("Test complete")
    
    test_styletts2_engine()