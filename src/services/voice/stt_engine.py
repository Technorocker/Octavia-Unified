"""
Enhanced STT Engine for OCTAVIA Voice Pipeline
Integrates proven patterns from standalone STT server with voice pipeline
Optimized for RTX 3060 12GB with enterprise-grade performance monitoring
"""

import gc
import time
import uuid
import hashlib
import threading
import logging
import numpy as np
from pathlib import Path
from functools import lru_cache, wraps
from dataclasses import dataclass
from typing import Dict, Optional, Any, Tuple
from concurrent.futures import ThreadPoolExecutor

import torch
from faster_whisper import WhisperModel

# Optional GPU monitoring
try:
    import pynvml

    pynvml.nvmlInit()
    NVIDIA_ML_AVAILABLE = True
except ImportError:
    NVIDIA_ML_AVAILABLE = False


@dataclass(frozen=True)
class EnhancedSTTConfig:
    """
    Enhanced STT configuration based on proven standalone server patterns
    Immutable configuration for consistent performance
    """

    # Model configuration
    MODEL_PATH: Path = Path("models/faster-whisper/whisper-models/")
    MODEL_NAME: str = "large-v3-turbo"
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
    COMPUTE_TYPE: str = "float16" if torch.cuda.is_available() else "int8"

    # Audio processing
    SAMPLE_RATE: int = 16000
    TARGET_DTYPE: type = np.float32
    MAX_DURATION: int = 300  # 5 minutes

    # Whisper settings (from your proven config)
    BEAM_SIZE: int = 5
    TEMPERATURE: float = 0.0
    VAD_ENABLED: bool = True

    # Quality thresholds (your proven values)
    MIN_CONFIDENCE: float = 0.3
    CONFIDENCE_THRESHOLD: float = 0.7
    LANGUAGE_DETECTION_THRESHOLD: float = 0.8
    MIN_RMS_LEVEL: float = 0.001
    MAX_PEAK_LEVEL: float = 0.99

    # Performance settings
    MAX_WORKERS: int = 4
    CACHE_SIZE: int = 1000
    CACHE_TTL: int = 86400  # 24 hours
    CACHE_ENABLED: bool = True

    # GPU optimization
    GPU_MEMORY_FRACTION: float = 0.8
    CLEANUP_INTERVAL: int = 100  # Cleanup every N requests


class STTCache:
    """
    Enterprise-grade caching system based on your proven implementation
    Uses MD5 hashing for cache keys with TTL and comprehensive statistics
    """

    def __init__(self, max_size: int = 1000, ttl: int = 86400):
        self.cache: Dict[str, Dict] = {}
        self.max_size = max_size
        self.ttl = ttl
        self._lock = threading.Lock()

        # Statistics tracking (your proven metrics)
        self.stats = {
            "hits": 0,
            "misses": 0,
            "sets": 0,
            "evictions": 0,
            "size": 0,
        }

    def _generate_key(self, audio_bytes: bytes) -> str:
        """Generate cache key using MD5 hash (your proven method)"""
        return hashlib.md5(audio_bytes).hexdigest()

    def get(self, audio_bytes: bytes) -> Optional[Dict]:
        """Get cached transcription with TTL validation"""
        if not hasattr(self, "_config") or not self._config.CACHE_ENABLED:
            return None

        key = self._generate_key(audio_bytes)

        with self._lock:
            if key in self.cache:
                entry = self.cache[key]

                # Check TTL
                if time.time() - entry["timestamp"] < self.ttl:
                    self.stats["hits"] += 1
                    entry["data"]["cached"] = True
                    return entry["data"]
                else:
                    # Expired entry
                    del self.cache[key]
                    self.stats["evictions"] += 1
                    self.stats["size"] = len(self.cache)

            self.stats["misses"] += 1
            return None

    def set(self, audio_bytes: bytes, result: Dict) -> None:
        """Cache transcription result with LRU eviction"""
        if not hasattr(self, "_config") or not self._config.CACHE_ENABLED:
            return

        key = self._generate_key(audio_bytes)

        with self._lock:
            # Remove oldest entries if cache is full (LRU)
            if len(self.cache) >= self.max_size:
                oldest_key = min(
                    self.cache.keys(), key=lambda k: self.cache[k]["timestamp"]
                )
                del self.cache[oldest_key]
                self.stats["evictions"] += 1

            self.cache[key] = {"timestamp": time.time(), "data": result.copy()}

            self.stats["sets"] += 1
            self.stats["size"] = len(self.cache)

    def clear(self) -> int:
        """Clear cache and return number of cleared entries"""
        with self._lock:
            size = len(self.cache)
            self.cache.clear()
            self.stats["size"] = 0
            return size

    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive cache statistics (your proven metrics)"""
        with self._lock:
            total_requests = self.stats["hits"] + self.stats["misses"]
            hit_rate = (
                (self.stats["hits"] / total_requests * 100) if total_requests > 0 else 0
            )

            return {
                "size": self.stats["size"],
                "max_size": self.max_size,
                "hits": self.stats["hits"],
                "misses": self.stats["misses"],
                "sets": self.stats["sets"],
                "evictions": self.stats["evictions"],
                "hit_rate_percent": hit_rate,
                "ttl_hours": self.ttl / 3600,
                "memory_estimate_mb": self.stats["size"] * 0.1,  # Rough estimate
            }


# Comprehensive LRU caching for maximum responsiveness


@lru_cache(maxsize=32, typed=True)
def get_gpu_memory_info() -> Optional[Dict[str, float]]:
    """Get GPU memory information with caching (your proven implementation)"""
    if not torch.cuda.is_available():
        return None

    try:
        if NVIDIA_ML_AVAILABLE:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return {
                "total_mb": mem_info.total / 1024 / 1024,
                "used_mb": mem_info.used / 1024 / 1024,
                "free_mb": mem_info.free / 1024 / 1024,
                "total_gb": mem_info.total / 1024 / 1024 / 1024,
                "utilization_percent": (mem_info.used / mem_info.total) * 100,
            }
        else:
            # Fallback to PyTorch
            total = torch.cuda.get_device_properties(0).total_memory
            allocated = torch.cuda.memory_allocated(0)
            free = total - allocated

            return {
                "total_mb": total / 1024 / 1024,
                "used_mb": allocated / 1024 / 1024,
                "free_mb": free / 1024 / 1024,
                "total_gb": total / 1024 / 1024 / 1024,
                "utilization_percent": (allocated / total) * 100,
            }
    except Exception as e:
        logging.getLogger(__name__).warning(f"Could not get GPU memory info: {e}")
        return None


@lru_cache(maxsize=16, typed=True)
def get_gpu_utilization() -> float:
    """Get GPU utilization percentage with caching"""
    if not NVIDIA_ML_AVAILABLE:
        return 0.0

    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        return float(util.gpu)
    except:
        return 0.0


@lru_cache(maxsize=8, typed=True)
def get_device_info() -> Dict[str, Any]:
    """Get CUDA device information with caching"""
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        device_count = torch.cuda.device_count()
        return {
            "cuda_available": True,
            "device_name": device_name,
            "device_count": device_count,
            "current_device": torch.cuda.current_device(),
        }
    return {"cuda_available": False}


@lru_cache(maxsize=128, typed=True)
def get_audio_duration_category(duration: float) -> str:
    """Categorize audio duration for performance optimization"""
    if duration < 1.0:
        return "very_short"
    elif duration < 5.0:
        return "short"
    elif duration < 30.0:
        return "medium"
    elif duration < 120.0:
        return "long"
    else:
        return "very_long"


@lru_cache(maxsize=64, typed=True)
def get_audio_quality_category(rms_level: float, peak_level: float) -> str:
    """Categorize audio quality for processing optimization"""
    if rms_level < 0.001:
        return "very_quiet"
    elif rms_level < 0.01:
        return "quiet"
    elif rms_level < 0.1:
        return "normal"
    elif rms_level < 0.5:
        return "loud"
    else:
        return "very_loud"


@lru_cache(maxsize=32, typed=True)
def calculate_optimal_beam_size(duration: float, quality_category: str) -> int:
    """Calculate optimal beam size based on audio characteristics"""
    base_beam_size = 5

    # Adjust for duration
    if duration < 2.0:
        beam_modifier = 1  # Short audio, keep beam size low
    elif duration < 10.0:
        beam_modifier = 0  # Medium audio, standard beam size
    else:
        beam_modifier = -1  # Long audio, reduce beam size for speed

    # Adjust for quality
    if quality_category in ["very_quiet", "quiet"]:
        beam_modifier += 1  # Poor quality, increase beam size
    elif quality_category in ["loud", "very_loud"]:
        beam_modifier -= 1  # Good quality, can reduce beam size

    return max(1, min(8, base_beam_size + beam_modifier))


@lru_cache(maxsize=16, typed=True)
def get_whisper_params_for_duration(duration: float) -> Dict[str, Any]:
    """Get optimized Whisper parameters based on audio duration"""
    if duration < 5.0:
        # Short audio - prioritize accuracy
        return {
            "best_of": 5,
            "compression_ratio_threshold": 2.4,
            "log_prob_threshold": -1.0,
            "no_speech_threshold": 0.6,
        }
    elif duration < 30.0:
        # Medium audio - balanced
        return {
            "best_of": 3,
            "compression_ratio_threshold": 2.2,
            "log_prob_threshold": -0.8,
            "no_speech_threshold": 0.5,
        }
    else:
        # Long audio - prioritize speed
        return {
            "best_of": 1,
            "compression_ratio_threshold": 2.0,
            "log_prob_threshold": -0.6,
            "no_speech_threshold": 0.4,
        }


# Enhanced cache decorator for methods
def cached_method(maxsize=128, typed=True):
    """Decorator for caching instance methods with LRU cache"""

    def decorator(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            # Create a hashable key including instance id
            cache_key = (id(self), args, tuple(sorted(kwargs.items())))

            # Use the function's cache if it exists, otherwise create one
            if not hasattr(func, "_cache"):
                func._cache = {}

            if cache_key in func._cache:
                return func._cache[cache_key]

            result = func(self, *args, **kwargs)

            # Implement simple LRU eviction
            if len(func._cache) >= maxsize:
                # Remove oldest entry (simple FIFO for now)
                oldest_key = next(iter(func._cache))
                del func._cache[oldest_key]

            func._cache[cache_key] = result
            return result

        return wrapper

    return decorator


class EnhancedSTTEngine:
    """
    Enhanced STT Engine with proven patterns from standalone server
    Optimized for voice pipeline integration with enterprise-grade reliability
    """

    def __init__(self, config: EnhancedSTTConfig = None):
        self.logger = logging.getLogger(__name__)
        self.config = config or EnhancedSTTConfig()

        # Core components
        self.model = None
        self.cache = STTCache(self.config.CACHE_SIZE, self.config.CACHE_TTL)
        self.cache._config = self.config  # Provide config access to cache

        # Thread pool for async processing (your proven pattern)
        self.executor = ThreadPoolExecutor(max_workers=self.config.MAX_WORKERS)

        # Performance statistics (enhanced version of your metrics)
        self.stats = {
            "total_processed": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "total_processing_time": 0,
            "total_audio_duration": 0,
            "confidence_scores": [],
            "rtf_scores": [],  # Real-time factors
            "model_loaded": False,
            "initialization_time": 0,
            "cleanup_count": 0,
            "gpu_memory_peak": 0,
        }

        # Thread safety
        self._stats_lock = threading.Lock()
        self._model_lock = threading.Lock()

        # Cleanup tracking
        self._request_count = 0

        self.logger.info(
            f"Enhanced STT Engine initialized with config: {self.config.MODEL_NAME}"
        )

    def initialize(self) -> bool:
        """
        Initialize the Whisper model with your proven loading patterns
        """
        init_start = time.time()

        try:
            self.logger.info(f"Loading Whisper model: {self.config.MODEL_NAME}")
            self.logger.info(f"Model path: {self.config.MODEL_PATH}")
            self.logger.info(f"Device: {self.config.DEVICE}")
            self.logger.info(f"Compute type: {self.config.COMPUTE_TYPE}")

            # Validate model path exists
            if not self.config.MODEL_PATH.exists():
                self.logger.error(
                    f"Model path does not exist: {self.config.MODEL_PATH}"
                )
                return False

            with self._model_lock:
                # Load model with your proven configuration
                self.model = WhisperModel(
                    self.config.MODEL_NAME,
                    device=self.config.DEVICE,
                    compute_type=self.config.COMPUTE_TYPE,
                    cpu_threads=4,
                    download_root=str(self.config.MODEL_PATH),
                    local_files_only=True,  # Prevent downloads
                )

                # Test transcription (your proven validation)
                test_audio = np.zeros(16000, dtype=np.float32)  # 1 second silence
                segments, info = self.model.transcribe(test_audio)

                initialization_time = time.time() - init_start

                with self._stats_lock:
                    self.stats["model_loaded"] = True
                    self.stats["initialization_time"] = initialization_time

                self.logger.info(
                    f"Model loaded successfully in {initialization_time:.2f}s"
                )
                self.logger.info(
                    f"Test transcription - detected language: {info.language}"
                )

                # Record initial GPU memory usage
                gpu_info = get_gpu_memory_info()
                if gpu_info:
                    self.stats["gpu_memory_peak"] = gpu_info["used_mb"]

                return True

        except Exception as e:
            self.logger.error(f"Failed to load Whisper model: {e}")
            return False

    def transcribe_audio(
        self, audio: np.ndarray, request_id: str = None
    ) -> Dict[str, Any]:
        """
        Transcribe audio with comprehensive error handling and metrics
        Based on your proven transcription pipeline
        """
        if not self.model:
            raise RuntimeError("STT model not initialized")

        request_id = (
            request_id or f"stt_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"
        )
        start_time = time.time()
        audio_duration = len(audio) / self.config.SAMPLE_RATE

        try:
            # Increment request counter and cleanup if needed
            self._request_count += 1
            if self._request_count % self.config.CLEANUP_INTERVAL == 0:
                self._perform_cleanup()

            # Validate audio
            if len(audio) == 0:
                raise ValueError("Empty audio provided")

            if audio_duration > self.config.MAX_DURATION:
                raise ValueError(
                    f"Audio too long: {audio_duration:.1f}s (max: {self.config.MAX_DURATION}s)"
                )

            # Check cache first (your proven caching pattern)
            audio_bytes = audio.tobytes()
            cached_result = self.cache.get(audio_bytes)
            if cached_result:
                with self._stats_lock:
                    self.stats["total_processed"] += 1

                self.logger.debug(f"Cache hit for request {request_id}")
                return cached_result

            # Preprocess audio with enhanced caching
            processed_audio, preprocessing_info = self._preprocess_audio(audio)

            # Get optimal parameters based on audio characteristics
            optimal_beam_size = preprocessing_info["optimal_beam_size"]
            whisper_params = preprocessing_info["whisper_params"]

            self.logger.debug(
                f"Audio analysis: {preprocessing_info['duration_category']} duration, "
                f"{preprocessing_info['quality_category']} quality, beam_size={optimal_beam_size}"
            )

            # Transcribe with dynamic optimization based on audio characteristics
            with self._model_lock:
                segments, info = self.model.transcribe(
                    processed_audio,
                    beam_size=optimal_beam_size,
                    best_of=whisper_params["best_of"],
                    temperature=self.config.TEMPERATURE,
                    compression_ratio_threshold=whisper_params[
                        "compression_ratio_threshold"
                    ],
                    log_prob_threshold=whisper_params["log_prob_threshold"],
                    no_speech_threshold=whisper_params["no_speech_threshold"],
                    condition_on_previous_text=False,
                    word_timestamps=True,
                    vad_filter=self.config.VAD_ENABLED,
                    vad_parameters=dict(
                        min_silence_duration_ms=500, max_speech_duration_s=float("inf")
                    ),
                )

            # Process segments (your proven processing)
            transcription_segments = []
            words_list = []
            full_text = ""

            for segment in segments:
                segment_dict = {
                    "id": segment.id,
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment.text.strip(),
                    "avg_logprob": segment.avg_logprob,
                    "no_speech_prob": segment.no_speech_prob,
                }
                transcription_segments.append(segment_dict)
                full_text += segment.text.strip() + " "

                # Collect words if available
                if hasattr(segment, "words") and segment.words:
                    for word in segment.words:
                        words_list.append(
                            {
                                "word": word.word,
                                "start": word.start,
                                "end": word.end,
                                "probability": word.probability,
                            }
                        )

            full_text = full_text.strip()
            processing_time = time.time() - start_time

            # Calculate metrics (your proven calculations)
            rtf = processing_time / audio_duration if audio_duration > 0 else 0
            confidence = info.language_probability

            # Quality metrics (enhanced version of your metrics)
            quality_metrics = {
                "no_speech_probability": getattr(info, "no_speech_probability", 0.0),
                "average_logprob": (
                    np.mean([s.get("avg_logprob", 0) for s in transcription_segments])
                    if transcription_segments
                    else 0
                ),
                "compression_ratio": getattr(info, "compression_ratio", 0.0),
                "real_time_factor": rtf,
                "words_per_second": (
                    len(full_text.split()) / audio_duration if audio_duration > 0 else 0
                ),
                "segment_count": len(transcription_segments),
                "audio_duration": audio_duration,
                "processing_time": processing_time,
            }

            # Build result (your proven format)
            result = {
                "success": True,
                "transcription": full_text,
                "correlation_id": request_id,
                "processing_time_seconds": processing_time,
                "audio_duration_seconds": audio_duration,
                "confidence_score": confidence,
                "detected_language": info.language,
                "language_probability": info.language_probability,
                "model_info": {
                    "model_name": self.config.MODEL_NAME,
                    "device": self.config.DEVICE,
                    "compute_type": self.config.COMPUTE_TYPE,
                },
                "quality_metrics": quality_metrics,
                "segments": transcription_segments,
                "words": words_list,
                "cached": False,
            }

            # Update statistics (your proven tracking)
            with self._stats_lock:
                self.stats["total_processed"] += 1
                self.stats["successful_requests"] += 1
                self.stats["total_processing_time"] += processing_time
                self.stats["total_audio_duration"] += audio_duration
                self.stats["confidence_scores"].append(confidence)
                self.stats["rtf_scores"].append(rtf)

                # Keep only recent scores (last 1000)
                if len(self.stats["confidence_scores"]) > 1000:
                    self.stats["confidence_scores"] = self.stats["confidence_scores"][
                        -1000:
                    ]
                if len(self.stats["rtf_scores"]) > 1000:
                    self.stats["rtf_scores"] = self.stats["rtf_scores"][-1000:]

                # Update GPU memory peak
                gpu_info = get_gpu_memory_info()
                if gpu_info:
                    self.stats["gpu_memory_peak"] = max(
                        self.stats["gpu_memory_peak"], gpu_info["used_mb"]
                    )

            # Cache result (your proven caching)
            self.cache.set(audio_bytes, result)

            self.logger.debug(
                f"Transcribed {audio_duration:.2f}s in {processing_time:.2f}s "
                f"(RTF: {rtf:.2f}) - '{full_text[:50]}...'"
            )

            return result

        except Exception as e:
            processing_time = time.time() - start_time

            with self._stats_lock:
                self.stats["total_processed"] += 1
                self.stats["failed_requests"] += 1

            error_msg = f"Transcription failed for {request_id}: {e}"
            self.logger.error(error_msg)

            return {
                "success": False,
                "transcription": "",
                "correlation_id": request_id,
                "processing_time_seconds": processing_time,
                "audio_duration_seconds": audio_duration,
                "confidence_score": 0.0,
                "detected_language": "unknown",
                "language_probability": 0.0,
                "model_info": {
                    "model_name": self.config.MODEL_NAME,
                    "device": self.config.DEVICE,
                    "compute_type": self.config.COMPUTE_TYPE,
                },
                "quality_metrics": {},
                "segments": [],
                "words": [],
                "cached": False,
                "error": str(e),
            }

    @cached_method(maxsize=64)
    def _get_audio_analysis(
        self, audio_hash: str, audio_duration: float
    ) -> Dict[str, Any]:
        """Cached audio analysis for preprocessing optimization"""
        return {
            "duration_category": get_audio_duration_category(audio_duration),
            "optimal_beam_size": calculate_optimal_beam_size(audio_duration, "normal"),
            "whisper_params": get_whisper_params_for_duration(audio_duration),
        }

    def _preprocess_audio(self, audio: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Enhanced audio preprocessing with caching for maximum responsiveness
        Optimized for clean internal audio from the unified audio infrastructure
        """
        # Calculate audio characteristics
        rms_level = np.sqrt(np.mean(audio**2))
        peak_level = np.max(np.abs(audio))
        audio_duration = len(audio) / self.config.SAMPLE_RATE

        # Get cached quality analysis
        quality_category = get_audio_quality_category(rms_level, peak_level)
        duration_category = get_audio_duration_category(audio_duration)

        # Get cached analysis
        audio_hash = hashlib.md5(audio.tobytes()).hexdigest()[
            :16
        ]  # Short hash for caching
        analysis = self._get_audio_analysis(audio_hash, audio_duration)

        # Normalize audio
        if peak_level > 0:
            if peak_level > 1.0:
                audio = audio / peak_level
                self.logger.debug(f"Normalized audio: peak {peak_level:.3f} -> 1.0")

        # Quality validation with caching
        if rms_level < self.config.MIN_RMS_LEVEL:
            self.logger.warning(f"Low RMS level: {rms_level:.6f} ({quality_category})")

        if peak_level > self.config.MAX_PEAK_LEVEL:
            self.logger.warning(
                f"High peak level: {peak_level:.3f} ({quality_category})"
            )

        # Return processed audio with cached analysis
        preprocessing_info = {
            "quality_category": quality_category,
            "duration_category": duration_category,
            "rms_level": rms_level,
            "peak_level": peak_level,
            **analysis,
        }

        return audio, preprocessing_info

    def _perform_cleanup(self):
        """
        Periodic cleanup to maintain performance (your proven pattern)
        """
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

    @cached_method(maxsize=16)
    def _calculate_performance_metrics(
        self,
        total_processed: int,
        successful_requests: int,
        total_processing_time: float,
        total_audio_duration: float,
    ) -> Dict[str, float]:
        """Cached performance metric calculations"""
        if total_processed > 0:
            success_rate = successful_requests / total_processed
        else:
            success_rate = 0.0

        if total_audio_duration > 0:
            average_processing_time = (
                total_processing_time / successful_requests
                if successful_requests > 0
                else 0
            )
            throughput_factor = (
                total_audio_duration / total_processing_time
                if total_processing_time > 0
                else 0
            )
        else:
            average_processing_time = 0.0
            throughput_factor = 0.0

        return {
            "success_rate": success_rate,
            "average_processing_time": average_processing_time,
            "throughput_factor": throughput_factor,
        }

    @cached_method(maxsize=8)
    def _calculate_score_statistics(
        self, confidence_scores: tuple, rtf_scores: tuple
    ) -> Dict[str, float]:
        """Cached statistical calculations for scores"""
        stats = {}

        if confidence_scores:
            stats["avg_confidence"] = np.mean(confidence_scores)
            stats["confidence_p50"] = np.percentile(confidence_scores, 50)
            stats["confidence_p95"] = np.percentile(confidence_scores, 95)
        else:
            stats["avg_confidence"] = 0.0
            stats["confidence_p50"] = 0.0
            stats["confidence_p95"] = 0.0

        if rtf_scores:
            stats["avg_rtf"] = np.mean(rtf_scores)
            stats["rtf_p50"] = np.percentile(rtf_scores, 50)
            stats["rtf_p95"] = np.percentile(rtf_scores, 95)
        else:
            stats["avg_rtf"] = 0.0
            stats["rtf_p50"] = 0.0
            stats["rtf_p95"] = 0.0

        return stats

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get comprehensive statistics with extensive caching for maximum responsiveness
        """
        with self._stats_lock:
            stats = self.stats.copy()

            # Use cached performance calculations
            performance_metrics = self._calculate_performance_metrics(
                stats["total_processed"],
                stats["successful_requests"],
                stats["total_processing_time"],
                stats["total_audio_duration"],
            )
            stats.update(performance_metrics)

            # Use cached score statistics
            confidence_tuple = tuple(
                stats["confidence_scores"][-100:]
            )  # Last 100 for caching
            rtf_tuple = tuple(stats["rtf_scores"][-100:])  # Last 100 for caching
            score_stats = self._calculate_score_statistics(confidence_tuple, rtf_tuple)
            stats.update(score_stats)

            # Add cached subsystem information
            stats["cache"] = self.cache.get_statistics()
            stats["device_info"] = get_device_info()

            # Add real-time GPU information (with caching)
            gpu_info = get_gpu_memory_info()
            if gpu_info:
                stats["gpu_memory_current"] = gpu_info
                stats["gpu_utilization"] = get_gpu_utilization()

            return stats

    def get_health_status(self) -> Dict[str, Any]:
        """
        Get health status for monitoring (your proven health check pattern)
        """
        stats = self.get_statistics()
        gpu_info = get_gpu_memory_info()

        health_issues = []

        # Check model status
        if not stats["model_loaded"]:
            health_issues.append("model_not_loaded")

        # Check GPU memory
        if gpu_info and gpu_info["free_mb"] < 500:
            health_issues.append("low_gpu_memory")

        # Check success rate
        if stats["total_processed"] > 10 and stats["success_rate"] < 0.95:
            health_issues.append("low_success_rate")

        # Check RTF performance
        if stats["avg_rtf"] > 2.0:  # Should be much faster than real-time
            health_issues.append("slow_processing")

        # Determine overall status
        if not health_issues:
            status = "healthy"
        elif len(health_issues) == 1 and health_issues[0] in ["low_gpu_memory"]:
            status = "degraded"
        else:
            status = "unhealthy"

        return {
            "status": status,
            "model_loaded": stats["model_loaded"],
            "total_processed": stats["total_processed"],
            "success_rate": stats["success_rate"],
            "avg_rtf": stats["avg_rtf"],
            "gpu_memory_free_mb": gpu_info.get("free_mb", 0) if gpu_info else 0,
            "issues": health_issues,
            "cache_hit_rate": stats["cache"]["hit_rate_percent"],
        }

    def clear_cache(self) -> int:
        """Clear transcription cache"""
        return self.cache.clear()

    @lru_cache(maxsize=1)
    def get_cache_statistics(self) -> Dict[str, Any]:
        """Get comprehensive cache statistics with function cache info"""
        transcription_cache_stats = self.cache.get_statistics()

        # Get function cache statistics
        function_caches = {}
        cached_functions = [
            get_gpu_memory_info,
            get_gpu_utilization,
            get_device_info,
            get_audio_duration_category,
            get_audio_quality_category,
            calculate_optimal_beam_size,
            get_whisper_params_for_duration,
        ]

        total_function_hits = 0
        total_function_requests = 0

        for func in cached_functions:
            try:
                cache_info = func.cache_info()
                function_caches[func.__name__] = {
                    "hits": cache_info.hits,
                    "misses": cache_info.misses,
                    "maxsize": cache_info.maxsize,
                    "currsize": cache_info.currsize,
                    "hit_rate": (
                        cache_info.hits / (cache_info.hits + cache_info.misses) * 100
                        if (cache_info.hits + cache_info.misses) > 0
                        else 0
                    ),
                }
                total_function_hits += cache_info.hits
                total_function_requests += cache_info.hits + cache_info.misses
            except AttributeError:
                function_caches[func.__name__] = {"error": "No cache info available"}

        overall_function_hit_rate = (
            total_function_hits / total_function_requests * 100
            if total_function_requests > 0
            else 0
        )

        return {
            "transcription_cache": transcription_cache_stats,
            "function_caches": function_caches,
            "overall_function_hit_rate": overall_function_hit_rate,
            "total_function_hits": total_function_hits,
            "total_function_requests": total_function_requests,
            "cache_effectiveness": (
                "excellent"
                if overall_function_hit_rate > 80
                else (
                    "good"
                    if overall_function_hit_rate > 60
                    else "fair" if overall_function_hit_rate > 40 else "poor"
                )
            ),
        }

    def clear_all_caches(self) -> Dict[str, Any]:
        """Clear all caches including function caches"""
        results = {}

        # Clear transcription cache
        results["transcription_cache_cleared"] = self.clear_cache()

        # Clear function caches
        cached_functions = [
            get_gpu_memory_info,
            get_gpu_utilization,
            get_device_info,
            get_audio_duration_category,
            get_audio_quality_category,
            calculate_optimal_beam_size,
            get_whisper_params_for_duration,
            self.get_cache_statistics,
        ]

        cleared_functions = 0
        for func in cached_functions:
            try:
                func.cache_clear()
                cleared_functions += 1
            except AttributeError:
                pass

        results["function_caches_cleared"] = cleared_functions

        # Clear method caches
        if hasattr(self._get_audio_analysis, "_cache"):
            method_cache_size = len(self._get_audio_analysis._cache)
            self._get_audio_analysis._cache.clear()
            results["method_cache_cleared"] = method_cache_size
        else:
            results["method_cache_cleared"] = 0

        return results

    def shutdown(self):
        """
        Shutdown STT engine with proper cleanup (your proven cleanup pattern)
        """
        try:
            self.logger.info("Shutting down Enhanced STT Engine...")

            # Shutdown thread pool
            self.executor.shutdown(wait=True)

            # Clear cache
            self.cache.clear()

            # Clear model
            with self._model_lock:
                if self.model:
                    del self.model
                    self.model = None

                with self._stats_lock:
                    self.stats["model_loaded"] = False

            # GPU cleanup
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Force garbage collection
            gc.collect()

            self.logger.info("Enhanced STT Engine shutdown complete")

        except Exception as e:
            self.logger.error(f"Error during STT engine shutdown: {e}")


# Convenience functions for easy integration
def create_enhanced_stt_engine(config: EnhancedSTTConfig = None) -> EnhancedSTTEngine:
    """Create and initialize enhanced STT engine"""
    engine = EnhancedSTTEngine(config)

    if not engine.initialize():
        raise RuntimeError("Failed to initialize Enhanced STT Engine")

    return engine


# Example usage and testing
if __name__ == "__main__":

    def test_enhanced_stt():
        """Test the enhanced STT engine"""

        # Create configuration
        config = EnhancedSTTConfig(
            MODEL_NAME="large-v3-turbo",
            DEVICE="cuda" if torch.cuda.is_available() else "cpu",
            CACHE_ENABLED=True,
        )

        try:
            print("Creating Enhanced STT Engine...")
            engine = create_enhanced_stt_engine(config)

            print("STT Engine initialized successfully")

            # Test with silence
            test_audio = (
                np.random.random(16000).astype(np.float32) * 0.01
            )  # Very quiet noise

            print("Testing transcription...")
            result = engine.transcribe_audio(test_audio, "test_request")

            print(f"Transcription result: {result['success']}")
            print(f"Text: '{result['transcription']}'")
            print(f"Processing time: {result['processing_time_seconds']:.3f}s")
            print(f"RTF: {result['quality_metrics']['real_time_factor']:.3f}")

            # Get statistics
            stats = engine.get_statistics()
            print(
                f"Engine stats: {stats['total_processed']} processed, "
                f"success rate: {stats['success_rate']:.2%}"
            )

            # Get health status
            health = engine.get_health_status()
            print(f"Health status: {health['status']}")

        except Exception as e:
            print(f"Error: {e}")
            import traceback

            traceback.print_exc()
        finally:
            if "engine" in locals():
                engine.shutdown()
            print("Done.")

    test_enhanced_stt()
