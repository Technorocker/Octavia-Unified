"""
OCTAVIA Unified Audio Infrastructure Service
Enterprise-grade audio management based on proven KinectWrapper patterns
Provides single audio stream distribution to multiple voice services
"""

import sounddevice as sd
import threading
import logging
import time
import platform
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional, List, Dict, Any, Tuple
from dataclasses import dataclass
from enum import Enum


class AudioDeviceType(Enum):
    """Audio device type priorities"""

    KINECT = "kinect"
    HIGH_QUALITY_USB = "high_quality_usb"
    WEBCAM = "webcam"
    DEFAULT_INPUT = "default_input"
    FALLBACK = "fallback"


@dataclass
class AudioDeviceInfo:
    """Audio device information"""

    index: int
    name: str
    device_type: AudioDeviceType
    max_input_channels: int
    default_sample_rate: float
    priority: int
    is_available: bool = True


class AudioStreamState(Enum):
    """Audio stream states"""

    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    ERROR = "error"


class UnifiedAudioInfrastructure:
    """
    Unified Audio Infrastructure Service
    Single audio capture → distribute to all voice services
    Based on proven KinectWrapper architecture with enterprise enhancements
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        chunk_size: int = 480,  # 30ms frames (optimal for voice)
        vad_chunk_size: int = 960,  # Silero VAD optimal size
        buffer_duration: float = 10.0,  # Buffer 10 seconds of audio
        max_workers: int = 4,
    ):
        """
        Initialize Unified Audio Infrastructure

        Args:
            sample_rate: Audio sample rate (16kHz optimal for voice)
            channels: Number of audio channels (1 for voice)
            chunk_size: Audio chunk size in samples (30ms frames)
            vad_chunk_size: VAD processing chunk size (Silero optimal)
            buffer_duration: Audio buffer duration in seconds
            max_workers: Maximum worker threads for async operations
        """
        self.logger = logging.getLogger(__name__)

        # Audio configuration
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_size = chunk_size
        self.vad_chunk_size = vad_chunk_size
        self.buffer_duration = buffer_duration

        # State management
        self.state = AudioStreamState.STOPPED
        self.is_capturing = False
        # Using sounddevice - no instance needed
        self.audio_stream = None

        # Thread-safe audio distribution (based on your KinectWrapper pattern)
        self.audio_buffer = deque(
            maxlen=int(buffer_duration * sample_rate / chunk_size)
        )
        self.vad_buffer = b""  # Accumulate data for VAD chunks
        self.buffer_lock = threading.Lock()

        # Multi-service callback system (your proven pattern)
        self.audio_callbacks = []  # Real-time audio processing callbacks
        self.vad_callbacks = []  # VAD-sized chunk callbacks
        self.state_callbacks = []  # Stream state change callbacks
        self.callback_lock = threading.Lock()

        # Device management
        self.available_devices = []
        self.selected_device = None
        self.device_scan_completed = False

        # Performance tracking
        self.stats = {
            "frames_processed": 0,
            "callbacks_executed": 0,
            "buffer_overruns": 0,
            "stream_errors": 0,
            "start_time": 0,
            "last_frame_time": 0,
        }

        # Async task management (your ThreadPoolExecutor pattern)
        self.executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="audio_infra"
        )

        # Environment detection
        self.is_rdp = self._detect_rdp_environment()

        self.logger.info(
            f"UnifiedAudioInfrastructure initialized: {sample_rate}Hz, {channels}ch, "
            f"chunk={chunk_size}, vad_chunk={vad_chunk_size}, RDP={self.is_rdp}"
        )

    def _detect_rdp_environment(self) -> bool:
        """Detect if running in RDP/Remote Desktop environment"""
        try:
            rdp_indicators = [
                os.environ.get("SESSIONNAME", "").lower().startswith("rdp"),
                os.environ.get("CLIENTNAME") is not None,
                "rdp" in os.environ.get("SESSIONNAME", "").lower(),
                "remote" in platform.node().lower(),
            ]
            return any(rdp_indicators)
        except Exception:
            return False

    def initialize(self) -> bool:
        """
        Initialize audio infrastructure
        Performs device scanning and setup
        """
        try:
            self.logger.info("Initializing unified audio infrastructure...")

            # Initialize sounddevice (no instance needed)
            # sounddevice handles device management automatically

            # Scan and prioritize audio devices
            if not self._scan_audio_devices():
                self.logger.error("Failed to scan audio devices")
                return False

            # Select optimal device
            if not self._select_optimal_device():
                self.logger.error("Failed to select audio device")
                return False

            self.logger.info(
                f"Audio infrastructure initialized successfully. "
                f"Selected device: {self.selected_device.name} (index {self.selected_device.index})"
            )
            return True

        except Exception as e:
            self.logger.error(f"Failed to initialize audio infrastructure: {e}")
            return False

    def _scan_audio_devices(self) -> bool:
        """
        Scan and categorize available audio devices
        Based on your KinectWrapper device detection pattern
        """
        try:
            self.available_devices = []
            devices: List[Dict[str, Any]] = sd.query_devices()

            self.logger.debug(f"Scanning {len(devices)} audio devices...")

            for i, device in enumerate(devices):
                try:
                    # Only consider input devices
                    if device["max_input_channels"] == 0:
                        continue

                    device_name = str(device.get("name", "")).lower()
                    device_info = self._categorize_device(i, device, device_name)

                    if device_info:
                        self.available_devices.append(device_info)
                        self.logger.debug(
                            f"Found {device_info.device_type.value} device: "
                            f"{device_info.name} (index {device_info.index}, priority {device_info.priority})"
                        )

                except Exception as e:
                    self.logger.warning(f"Error scanning device {i}: {e}")
                    continue

            # Sort by priority (lower number = higher priority)
            self.available_devices.sort(key=lambda d: d.priority)

            self.logger.info(
                f"Found {len(self.available_devices)} usable input devices"
            )
            self.device_scan_completed = True
            return len(self.available_devices) > 0

        except Exception as e:
            self.logger.error(f"Device scanning failed: {e}")
            return False

    def _categorize_device(
        self, index: int, info: Dict, device_name: str
    ) -> Optional[AudioDeviceInfo]:
        """
        Categorize audio device by type and priority
        Enhanced version of your KinectWrapper device detection
        """
        # Skip Windows generic audio mappers
        skip_devices = [
            "microsoft sound mapper",
            "primary sound",
            "sound mapper",
            "stereo mix",
            "what u hear",
        ]

        if any(skip.lower() in device_name for skip in skip_devices):
            return None

        # Device type detection with priorities (lower = better)
        device_type = AudioDeviceType.FALLBACK
        priority = 100

        # Kinect devices (highest priority - your proven hardware)
        if any(
            keyword in device_name
            for keyword in ["xbox nui sensor", "kinect", "nui sensor"]
        ):
            device_type = AudioDeviceType.KINECT
            priority = 1

        # High-quality USB microphones
        elif any(
            keyword in device_name
            for keyword in [
                "blue snowball",
                "snowball",
                "yeti",
                "samson",
                "rode",
                "shure",
                "audio-technica",
            ]
        ):
            device_type = AudioDeviceType.HIGH_QUALITY_USB
            priority = 10

        # Webcam microphones
        elif any(
            keyword in device_name
            for keyword in [
                "webcam",
                "usb camera",
                "hd webcam",
                "logitech",
                "microsoft camera",
            ]
        ):
            device_type = AudioDeviceType.WEBCAM
            priority = 20

        # Default system input
        elif any(
            keyword in device_name
            for keyword in ["default", "microphone", "line in", "mic in"]
        ):
            device_type = AudioDeviceType.DEFAULT_INPUT
            priority = 30

        # RDP environment adjustments
        if self.is_rdp:
            priority += 50  # Deprioritize all devices in RDP

        return AudioDeviceInfo(
            index=index,
            name=info.get("name", f"Device {index}"),
            device_type=device_type,
            max_input_channels=info["max_input_channels"],
            default_sample_rate=info.get("default_samplerate", 16000),
            priority=priority,
        )

    def _select_optimal_device(self) -> bool:
        """Select the optimal audio device based on priority and availability"""
        if not self.available_devices:
            self.logger.error("No audio devices available")
            return False

        # Try devices in priority order
        for device in self.available_devices:
            if self._test_device_compatibility(device):
                self.selected_device = device
                self.logger.info(
                    f"Selected optimal device: {device.name} "
                    f"({device.device_type.value}, priority {device.priority})"
                )
                return True

        self.logger.error("No compatible audio devices found")
        return False

    def _test_device_compatibility(self, device: AudioDeviceInfo) -> bool:
        """Test if device is compatible with our audio configuration"""
        try:
            # Quick test using sounddevice compatibility check
            sd.check_input_settings(
                device=device.index, samplerate=self.sample_rate, channels=self.channels
            )
            return True

        except Exception as e:
            self.logger.debug(f"Device {device.name} incompatible: {e}")
            return False

    def register_audio_callback(
        self, callback: Callable[[bytes], None], callback_id: str = None
    ) -> str:
        """
        Register callback for real-time audio processing
        Based on your proven KinectWrapper callback pattern

        Args:
            callback: Function to call with audio chunks (bytes)
            callback_id: Optional identifier for the callback

        Returns:
            str: Callback identifier for later removal
        """
        with self.callback_lock:
            if callback_id is None:
                callback_id = f"callback_{len(self.audio_callbacks)}"

            self.audio_callbacks.append(
                {"id": callback_id, "callback": callback, "registered_at": time.time()}
            )

            self.logger.debug(f"Registered audio callback: {callback_id}")
            return callback_id

    def register_vad_callback(
        self, callback: Callable[[bytes], None], callback_id: str = None
    ) -> str:
        """
        Register callback for VAD-optimized audio chunks

        Args:
            callback: Function to call with VAD-sized chunks (bytes)
            callback_id: Optional identifier for the callback

        Returns:
            str: Callback identifier for later removal
        """
        with self.callback_lock:
            if callback_id is None:
                callback_id = f"vad_callback_{len(self.vad_callbacks)}"

            self.vad_callbacks.append(
                {"id": callback_id, "callback": callback, "registered_at": time.time()}
            )

            self.logger.debug(f"Registered VAD callback: {callback_id}")
            return callback_id

    def register_state_callback(
        self,
        callback: Callable[[AudioStreamState, AudioStreamState], None],
        callback_id: str = None,
    ) -> str:
        """
        Register callback for stream state changes

        Args:
            callback: Function to call with (old_state, new_state)
            callback_id: Optional identifier for the callback

        Returns:
            str: Callback identifier for later removal
        """
        with self.callback_lock:
            if callback_id is None:
                callback_id = f"state_callback_{len(self.state_callbacks)}"

            self.state_callbacks.append(
                {"id": callback_id, "callback": callback, "registered_at": time.time()}
            )

            self.logger.debug(f"Registered state callback: {callback_id}")
            return callback_id

    def unregister_callback(self, callback_id: str) -> bool:
        """Remove a registered callback by ID"""
        with self.callback_lock:
            # Check audio callbacks
            for i, cb in enumerate(self.audio_callbacks):
                if cb["id"] == callback_id:
                    del self.audio_callbacks[i]
                    self.logger.debug(f"Removed audio callback: {callback_id}")
                    return True

            # Check VAD callbacks
            for i, cb in enumerate(self.vad_callbacks):
                if cb["id"] == callback_id:
                    del self.vad_callbacks[i]
                    self.logger.debug(f"Removed VAD callback: {callback_id}")
                    return True

            # Check state callbacks
            for i, cb in enumerate(self.state_callbacks):
                if cb["id"] == callback_id:
                    del self.state_callbacks[i]
                    self.logger.debug(f"Removed state callback: {callback_id}")
                    return True

        self.logger.warning(f"Callback not found: {callback_id}")
        return False

    def start_capture(self) -> bool:
        """
        Start audio capture and distribution
        Based on your KinectWrapper threading pattern
        """
        if self.is_capturing:
            self.logger.warning("Audio capture already running")
            return True

        if not self.selected_device:
            self.logger.error("No audio device selected")
            return False

        try:
            self._set_state(AudioStreamState.STARTING)

            # Clear buffers
            with self.buffer_lock:
                self.audio_buffer.clear()
                self.vad_buffer = b""

            # Reset stats
            self.stats["frames_processed"] = 0
            self.stats["callbacks_executed"] = 0
            self.stats["buffer_overruns"] = 0
            self.stats["stream_errors"] = 0
            self.stats["start_time"] = time.time()

            # Start capture in thread pool
            self.executor.submit(self._audio_capture_thread)

            return True

        except Exception as e:
            self.logger.error(f"Failed to start audio capture: {e}")
            self._set_state(AudioStreamState.ERROR)
            return False

    def stop_capture(self):
        """Stop audio capture"""
        if not self.is_capturing:
            return

        self.logger.info("Stopping audio capture...")
        self._set_state(AudioStreamState.STOPPING)
        self.is_capturing = False

    def _audio_capture_thread(self):
        """
        Audio capture thread - enhanced version of your KinectWrapper pattern
        Handles real-time audio capture and distribution to all registered callbacks
        """
        try:
            self.is_capturing = True

            # Audio callback for sounddevice
            def audio_callback(indata, frames, time_info, status):
                if not self.is_capturing:
                    return

                try:
                    if status:
                        self.logger.warning(f"Audio status: {status}")

                    # Convert to bytes (sounddevice gives numpy array)
                    data = bytes(indata)

                    current_time = time.time()
                    self.stats["frames_processed"] += 1
                    self.stats["last_frame_time"] = current_time

                    # Thread-safe buffer management (your pattern)
                    with self.buffer_lock:
                        # Add to circular buffer
                        self.audio_buffer.append(data)

                        # Accumulate for VAD processing
                        self.vad_buffer += data

                    # Distribute to audio callbacks
                    self._distribute_audio_callbacks(data)

                except Exception as e:
                    self.logger.error(f"Audio callback error: {e}")

            # Open audio stream using sounddevice
            self.audio_stream = sd.RawInputStream(
                samplerate=self.sample_rate,
                blocksize=self.chunk_size,
                dtype="int16",
                channels=self.channels,
                callback=audio_callback,
                device=self.selected_device.index,
            )

            self.audio_stream.start()
            self._set_state(AudioStreamState.RUNNING)

            self.logger.info(
                f"Audio capture started: {self.selected_device.name} "
                f"({self.sample_rate}Hz, {self.channels}ch, {self.chunk_size} samples)"
            )

            # Keep thread alive while capturing
            while self.is_capturing:
                try:
                    # Check for VAD chunk completion
                    if (
                        len(self.vad_buffer) >= self.vad_chunk_size * 2
                    ):  # 16-bit samples
                        with self.buffer_lock:
                            vad_chunk = self.vad_buffer[: self.vad_chunk_size * 2]
                            self.vad_buffer = self.vad_buffer[self.vad_chunk_size * 2 :]

                        self._distribute_vad_callbacks(vad_chunk)

                    time.sleep(0.01)  # Small sleep to prevent busy waiting

                except Exception as e:
                    self.stats["stream_errors"] += 1
                    self.logger.warning(f"Audio capture error: {e}")
                    if not self.is_capturing:
                        break
                    time.sleep(0.001)  # Brief pause on error

        except Exception as e:
            self.logger.error(f"Audio capture thread failed: {e}")
            self._set_state(AudioStreamState.ERROR)

        finally:
            # Cleanup
            try:
                if self.audio_stream:
                    self.audio_stream.stop()
                    self.audio_stream.close()
                    self.audio_stream = None
            except Exception as e:
                self.logger.error(f"Error closing audio stream: {e}")

            self._set_state(AudioStreamState.STOPPED)
            self.logger.info("Audio capture stopped")

    def _distribute_audio_callbacks(self, data: bytes):
        """Distribute audio data to all registered audio callbacks"""
        with self.callback_lock:
            # DEBUG: Log callback distribution every 1000 calls at debug level
            if self.stats["callbacks_executed"] % 1000 == 0:
                self.logger.debug(
                    f"Distributing audio to {len(self.audio_callbacks)} callbacks"
                )
                for cb in self.audio_callbacks:
                    self.logger.debug(f"Callback {cb['id']} active")

            callbacks_to_remove = []

            for cb_info in self.audio_callbacks:
                try:
                    cb_info["callback"](data)
                    self.stats["callbacks_executed"] += 1
                except Exception as e:
                    self.logger.error(f"Audio callback error ({cb_info['id']}): {e}")
                    # Mark for removal if callback fails
                    callbacks_to_remove.append(cb_info)

            # Remove failed callbacks
            for cb_info in callbacks_to_remove:
                self.audio_callbacks.remove(cb_info)
                self.logger.warning(f"Removed failed callback: {cb_info['id']}")

    def _distribute_vad_callbacks(self, data: bytes):
        """Distribute VAD-sized chunks to registered VAD callbacks"""
        with self.callback_lock:
            callbacks_to_remove = []

            for cb_info in self.vad_callbacks:
                try:
                    cb_info["callback"](data)
                    self.stats["callbacks_executed"] += 1
                except Exception as e:
                    self.logger.error(f"VAD callback error ({cb_info['id']}): {e}")
                    callbacks_to_remove.append(cb_info)

            # Remove failed callbacks
            for cb_info in callbacks_to_remove:
                self.vad_callbacks.remove(cb_info)
                self.logger.warning(f"Removed failed VAD callback: {cb_info['id']}")

    def _set_state(self, new_state: AudioStreamState):
        """Set stream state and notify callbacks"""
        old_state = self.state
        self.state = new_state

        if old_state != new_state:
            self.logger.debug(
                f"Audio state changed: {old_state.value} → {new_state.value}"
            )

            # Notify state callbacks
            with self.callback_lock:
                for cb_info in self.state_callbacks:
                    try:
                        cb_info["callback"](old_state, new_state)
                    except Exception as e:
                        self.logger.error(
                            f"State callback error ({cb_info['id']}): {e}"
                        )

    def get_audio_data(self, duration: float = 5.0) -> Optional[bytes]:
        """
        Get recent audio data for specified duration
        Based on your KinectWrapper get_audio_data pattern

        Args:
            duration: Duration in seconds

        Returns:
            bytes: Raw audio data or None if insufficient data
        """
        with self.buffer_lock:
            # Calculate required samples
            required_chunks = int(duration * self.sample_rate / self.chunk_size)

            if len(self.audio_buffer) < required_chunks:
                return None

            # Get most recent chunks
            recent_chunks = list(self.audio_buffer)[-required_chunks:]
            return b"".join(recent_chunks)

    def get_statistics(self) -> Dict[str, Any]:
        """Get performance statistics"""
        uptime = (
            time.time() - self.stats["start_time"] if self.stats["start_time"] else 0
        )

        return {
            "state": self.state.value,
            "uptime_seconds": uptime,
            "frames_processed": self.stats["frames_processed"],
            "callbacks_executed": self.stats["callbacks_executed"],
            "buffer_overruns": self.stats["buffer_overruns"],
            "stream_errors": self.stats["stream_errors"],
            "registered_callbacks": {
                "audio": len(self.audio_callbacks),
                "vad": len(self.vad_callbacks),
                "state": len(self.state_callbacks),
            },
            "selected_device": (
                {
                    "name": self.selected_device.name if self.selected_device else None,
                    "type": (
                        self.selected_device.device_type.value
                        if self.selected_device
                        else None
                    ),
                    "index": (
                        self.selected_device.index if self.selected_device else None
                    ),
                }
                if self.selected_device
                else None
            ),
            "buffer_status": {
                "current_size": len(self.audio_buffer),
                "max_size": self.audio_buffer.maxlen,
                "vad_buffer_bytes": len(self.vad_buffer),
            },
            "configuration": {
                "sample_rate": self.sample_rate,
                "channels": self.channels,
                "chunk_size": self.chunk_size,
                "vad_chunk_size": self.vad_chunk_size,
                "is_rdp": self.is_rdp,
            },
        }

    def get_available_devices(self) -> List[AudioDeviceInfo]:
        """Get list of available audio devices"""
        return self.available_devices.copy()

    def shutdown(self):
        """
        Shutdown audio infrastructure with proper cleanup
        Based on your KinectWrapper release pattern
        """
        self.logger.info("Shutting down unified audio infrastructure...")

        # Stop capture
        self.stop_capture()

        # Wait for capture thread to finish
        time.sleep(0.5)

        # Clear callbacks
        with self.callback_lock:
            self.audio_callbacks.clear()
            self.vad_callbacks.clear()
            self.state_callbacks.clear()

        # Shutdown thread pool
        try:
            self.executor.shutdown(wait=True)
        except Exception as e:
            self.logger.error(f"Error shutting down thread pool: {e}")

        # sounddevice doesn't need explicit termination
        # All resources are automatically cleaned up

        self._set_state(AudioStreamState.STOPPED)
        self.logger.info("Audio infrastructure shutdown complete")


# Convenience functions for easy integration
def create_audio_infrastructure(**kwargs) -> UnifiedAudioInfrastructure:
    """Create and initialize audio infrastructure with default settings"""
    audio_infra = UnifiedAudioInfrastructure(**kwargs)

    if not audio_infra.initialize():
        raise RuntimeError("Failed to initialize audio infrastructure")

    return audio_infra


def get_kinect_audio_infrastructure(**kwargs) -> UnifiedAudioInfrastructure:
    """Create audio infrastructure optimized for Kinect devices"""
    # Kinect-specific optimizations
    kinect_config = {
        "sample_rate": 16000,  # Kinect optimal
        "channels": 1,  # Voice processing
        "chunk_size": 480,  # 30ms frames for low latency
        "vad_chunk_size": 960,  # Silero VAD optimal
        "buffer_duration": 10.0,
        **kwargs,
    }

    return create_audio_infrastructure(**kinect_config)


# Example usage and testing
if __name__ == "__main__":
    import wave

    def audio_callback(data):
        """Example audio callback"""
        # Convert to numpy for analysis
        import numpy as np

        audio_np = np.frombuffer(data, dtype=np.int16)
        volume = np.sqrt(np.mean(audio_np**2))
        if volume > 500:  # Only log when there's sound
            print(f"Audio level: {volume:.0f}")

    def vad_callback(data):
        """Example VAD callback"""
        # This would be called with 960-sample chunks optimal for Silero VAD
        print(f"VAD chunk: {len(data)} bytes")

    def state_callback(old_state, new_state):
        """Example state callback"""
        print(f"State change: {old_state.value} → {new_state.value}")

    # Create audio infrastructure
    try:
        print("Creating Kinect-optimized audio infrastructure...")
        audio_infra = get_kinect_audio_infrastructure()

        # Register callbacks
        audio_infra.register_audio_callback(audio_callback, "volume_monitor")
        audio_infra.register_vad_callback(vad_callback, "vad_processor")
        audio_infra.register_state_callback(state_callback, "state_monitor")

        # Start capture
        if audio_infra.start_capture():
            print("Audio capture started successfully!")
            print("Monitoring audio... Press Ctrl+C to stop")

            # Monitor for 30 seconds
            import time

            for i in range(30):
                time.sleep(1)
                if i % 5 == 0:
                    stats = audio_infra.get_statistics()
                    print(
                        f"Stats: {stats['frames_processed']} frames, "
                        f"{stats['callbacks_executed']} callbacks, "
                        f"device: {stats['selected_device']['name']}"
                    )

    except KeyboardInterrupt:
        print("\nStopping...")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        if "audio_infra" in locals():
            audio_infra.shutdown()
        print("Done.")
