"""
OCTAVIA Internal gRPC Communication System
Ultra-fast internal communication between voice components
"""

import grpc
import asyncio
import logging
import time
from typing import Optional, Dict, Any, List
from concurrent import futures

# Import generated protobuf classes (would be generated from .proto file)
# For now, we'll use simplified versions
from dataclasses import dataclass


@dataclass
class AudioData:
    """Audio data structure"""

    data: bytes
    sample_rate: int = 16000
    channels: int = 1
    timestamp: int = 0
    metadata: Dict[str, str] = None


@dataclass
class WakeWordResult:
    """Wake word detection result"""

    detected: bool
    wake_word: str = ""
    confidence: float = 0.0
    timestamp: int = 0


@dataclass
class STTResult:
    """Speech-to-text result"""

    success: bool
    text: str = ""
    language: str = ""
    confidence: float = 0.0
    processing_time: float = 0.0
    error: str = ""


@dataclass
class TTSResult:
    """Text-to-speech result"""

    success: bool
    audio_data: bytes = b""
    duration: float = 0.0
    processing_time: float = 0.0
    error: str = ""


@dataclass
class AIResult:
    """AI processing result"""

    success: bool
    response_text: str = ""
    processing_time: float = 0.0
    confidence: float = 0.0
    follow_up_expected: bool = False
    error: str = ""


class InternalGRPCServer:
    """
    Internal gRPC server for ultra-fast component communication
    Runs on localhost with no authentication for maximum speed
    """

    def __init__(self, port: int = 50051):
        self.port = port
        self.server: Optional[grpc.Server] = None
        self.logger = logging.getLogger(__name__)

        # Component handlers
        self.wake_word_handler = None
        self.stt_handler = None
        self.tts_handler = None
        self.ai_handler = None
        self.session_handler = None

        # Server state
        self.is_running = False
        self.start_time = 0

    def register_wake_word_handler(self, handler):
        """Register wake word detection handler"""
        self.wake_word_handler = handler
        self.logger.debug("Wake word handler registered")

    def register_stt_handler(self, handler):
        """Register STT handler"""
        self.stt_handler = handler
        self.logger.debug("STT handler registered")

    def register_tts_handler(self, handler):
        """Register TTS handler"""
        self.tts_handler = handler
        self.logger.debug("TTS handler registered")

    def register_ai_handler(self, handler):
        """Register AI processing handler"""
        self.ai_handler = handler
        self.logger.debug("AI handler registered")

    def register_session_handler(self, handler):
        """Register session management handler"""
        self.session_handler = handler
        self.logger.debug("Session handler registered")

    async def start_server(self) -> bool:
        """Start the gRPC server"""
        try:
            # Create server with thread pool
            self.server = grpc.server(
                futures.ThreadPoolExecutor(max_workers=10),
                options=[
                    ("grpc.keepalive_time_ms", 10000),
                    ("grpc.keepalive_timeout_ms", 5000),
                    ("grpc.keepalive_permit_without_calls", True),
                    ("grpc.http2.max_pings_without_data", 0),
                    ("grpc.http2.min_time_between_pings_ms", 10000),
                    ("grpc.http2.min_ping_interval_without_data_ms", 300000),
                ],
            )

            # Register services (simplified - would use generated gRPC classes)
            # For now, we'll use direct method registration

            # Add port
            listen_addr = f"localhost:{self.port}"
            self.server.add_insecure_port(listen_addr)

            # Start server
            self.server.start()
            self.is_running = True
            self.start_time = time.time()

            self.logger.info(f"Internal gRPC server started on {listen_addr}")
            return True

        except Exception as e:
            self.logger.error(f"Failed to start gRPC server: {e}")
            return False

    async def stop_server(self):
        """Stop the gRPC server"""
        if self.server and self.is_running:
            self.logger.debug("Stopping internal gRPC server")
            self.server.stop(grace=5.0)
            await self.server.wait_for_termination()
            self.is_running = False
            self.logger.debug("Internal gRPC server stopped")


class InternalGRPCClient:
    """
    Internal gRPC client for ultra-fast component communication
    Optimized for localhost communication with minimal overhead
    """

    def __init__(self, server_port: int = 50051):
        self.server_port = server_port
        self.logger = logging.getLogger(__name__)
        self.channel: Optional[grpc.Channel] = None

        # Connection state
        self.is_connected = False
        self.connection_pool = {}  # Channel pool for different services

    async def connect(self) -> bool:
        """Connect to internal gRPC server"""
        try:
            server_addr = f"localhost:{self.server_port}"

            # Create channel with optimizations for localhost
            self.channel = grpc.insecure_channel(
                server_addr,
                options=[
                    ("grpc.keepalive_time_ms", 10000),
                    ("grpc.keepalive_timeout_ms", 5000),
                    ("grpc.keepalive_permit_without_calls", True),
                    ("grpc.http2.max_pings_without_data", 0),
                    ("grpc.http2.min_time_between_pings_ms", 10000),
                    ("grpc.http2.min_ping_interval_without_data_ms", 300000),
                ],
            )

            # Test connection
            try:
                grpc.channel_ready_future(self.channel).result(timeout=5)
                self.is_connected = True
                self.logger.info(f"Connected to internal gRPC server at {server_addr}")
                return True
            except grpc.FutureTimeoutError:
                self.logger.error("Connection timeout to gRPC server")
                return False

        except Exception as e:
            self.logger.error(f"Failed to connect to gRPC server: {e}")
            return False

    async def disconnect(self):
        """Disconnect from gRPC server"""
        if self.channel:
            self.channel.close()
            self.is_connected = False
            self.logger.debug("Disconnected from internal gRPC server")

    async def detect_wake_word(
        self,
        audio_data: bytes,
        wake_words: List[str],
        confidence_threshold: float = 0.7,
    ) -> WakeWordResult:
        """Detect wake word via gRPC"""
        try:
            if not self.is_connected:
                return WakeWordResult(detected=False)

            # In real implementation, this would use generated gRPC stubs
            # For now, we'll simulate the call

            # Simulate processing time for localhost gRPC call (< 1ms typically)
            await asyncio.sleep(0.001)

            # Return simulated result
            return WakeWordResult(
                detected=False,  # Would be actual detection result
                wake_word="",
                confidence=0.0,
                timestamp=int(time.time() * 1000),
            )

        except Exception as e:
            self.logger.error(f"Wake word detection gRPC call failed: {e}")
            return WakeWordResult(detected=False)

    async def transcribe_speech(
        self, audio_data: bytes, language: str = "en", temperature: float = 0.0
    ) -> STTResult:
        """Transcribe speech via gRPC"""
        try:
            if not self.is_connected:
                return STTResult(success=False, error="Not connected")

            # Simulate ultra-fast gRPC call
            await asyncio.sleep(0.001)

            return STTResult(
                success=False,  # Would be actual result
                text="",
                language=language,
                confidence=0.0,
                processing_time=0.001,
            )

        except Exception as e:
            self.logger.error(f"STT gRPC call failed: {e}")
            return STTResult(success=False, error=str(e))

    async def synthesize_speech(
        self, text: str, voice_id: str = "default", speed: float = 1.0
    ) -> TTSResult:
        """Synthesize speech via gRPC"""
        try:
            if not self.is_connected:
                return TTSResult(success=False, error="Not connected")

            # Simulate gRPC call
            await asyncio.sleep(0.001)

            return TTSResult(
                success=False,  # Would be actual result
                audio_data=b"",
                duration=0.0,
                processing_time=0.001,
            )

        except Exception as e:
            self.logger.error(f"TTS gRPC call failed: {e}")
            return TTSResult(success=False, error=str(e))

    async def process_ai_request(
        self, user_input: str, session_id: str, context: Dict[str, Any] = None
    ) -> AIResult:
        """Process AI request via gRPC"""
        try:
            if not self.is_connected:
                return AIResult(success=False, error="Not connected")

            # Simulate gRPC call
            await asyncio.sleep(0.001)

            return AIResult(
                success=False,  # Would be actual result
                response_text="",
                processing_time=0.001,
                confidence=0.0,
            )

        except Exception as e:
            self.logger.error(f"AI processing gRPC call failed: {e}")
            return AIResult(success=False, error=str(e))


class FastInternalComms:
    """
    Ultra-fast internal communication system for OCTAVIA
    Uses gRPC for sub-millisecond internal calls between components
    Falls back to direct function calls if gRPC is not available
    """

    def __init__(self, use_grpc: bool = True, grpc_port: int = 50051):
        self.use_grpc = use_grpc
        self.grpc_port = grpc_port
        self.logger = logging.getLogger(__name__)

        # gRPC components
        self.grpc_server: Optional[InternalGRPCServer] = None
        self.grpc_client: Optional[InternalGRPCClient] = None

        # Direct function handlers (fallback)
        self.direct_handlers = {
            "wake_word": None,
            "stt": None,
            "tts": None,
            "ai": None,
            "session": None,
        }

        # Communication mode
        self.communication_mode = "grpc" if use_grpc else "direct"
        self.performance_stats = {
            "total_calls": 0,
            "grpc_calls": 0,
            "direct_calls": 0,
            "average_latency": 0.0,
        }

    async def initialize(self) -> bool:
        """Initialize internal communication system"""
        try:
            if self.use_grpc:
                # Try to initialize gRPC
                success = await self._initialize_grpc()
                if not success:
                    self.logger.warning(
                        "gRPC initialization failed, falling back to direct calls"
                    )
                    self.communication_mode = "direct"
                    return True

            self.logger.info(
                f"Internal communication initialized - mode: {self.communication_mode}"
            )
            return True

        except Exception as e:
            self.logger.error(f"Internal communication initialization failed: {e}")
            return False

    async def _initialize_grpc(self) -> bool:
        """Initialize gRPC server and client"""
        try:
            # Start gRPC server
            self.grpc_server = InternalGRPCServer(self.grpc_port)
            server_started = await self.grpc_server.start_server()

            if not server_started:
                return False

            # Wait a moment for server to be ready
            await asyncio.sleep(0.1)

            # Connect client
            self.grpc_client = InternalGRPCClient(self.grpc_port)
            client_connected = await self.grpc_client.connect()

            if not client_connected:
                await self.grpc_server.stop_server()
                return False

            self.communication_mode = "grpc"
            return True

        except Exception as e:
            self.logger.error(f"gRPC initialization failed: {e}")
            return False

    def register_handler(self, component: str, handler):
        """Register handler for component"""
        if component in self.direct_handlers:
            self.direct_handlers[component] = handler

            # Also register with gRPC server if available
            if self.grpc_server:
                if component == "wake_word":
                    self.grpc_server.register_wake_word_handler(handler)
                elif component == "stt":
                    self.grpc_server.register_stt_handler(handler)
                elif component == "tts":
                    self.grpc_server.register_tts_handler(handler)
                elif component == "ai":
                    self.grpc_server.register_ai_handler(handler)
                elif component == "session":
                    self.grpc_server.register_session_handler(handler)

            self.logger.debug(f"Handler registered for {component}")

    async def wake_word_detect(
        self,
        audio_data: bytes,
        wake_words: List[str],
        confidence_threshold: float = 0.7,
    ) -> WakeWordResult:
        """Detect wake word using fastest available method"""
        start_time = time.time()

        try:
            if self.communication_mode == "grpc" and self.grpc_client:
                result = await self.grpc_client.detect_wake_word(
                    audio_data, wake_words, confidence_threshold
                )
                self.performance_stats["grpc_calls"] += 1
            else:
                # Direct function call
                handler = self.direct_handlers.get("wake_word")
                if handler:
                    result = await handler(audio_data, wake_words, confidence_threshold)
                else:
                    result = WakeWordResult(detected=False)
                self.performance_stats["direct_calls"] += 1

            # Update performance stats
            latency = time.time() - start_time
            self.performance_stats["total_calls"] += 1
            self.performance_stats["average_latency"] = (
                self.performance_stats["average_latency"]
                * (self.performance_stats["total_calls"] - 1)
                + latency
            ) / self.performance_stats["total_calls"]

            return result

        except Exception as e:
            self.logger.error(f"Wake word detection failed: {e}")
            return WakeWordResult(detected=False)

    async def stt_transcribe(
        self, audio_data: bytes, language: str = "en", temperature: float = 0.0
    ) -> STTResult:
        """Transcribe speech using fastest available method"""
        start_time = time.time()

        try:
            if self.communication_mode == "grpc" and self.grpc_client:
                result = await self.grpc_client.transcribe_speech(
                    audio_data, language, temperature
                )
                self.performance_stats["grpc_calls"] += 1
            else:
                # Direct function call
                handler = self.direct_handlers.get("stt")
                if handler:
                    result = await handler(audio_data, language, temperature)
                else:
                    result = STTResult(success=False, error="No STT handler")
                self.performance_stats["direct_calls"] += 1

            # Update performance stats
            latency = time.time() - start_time
            self.performance_stats["total_calls"] += 1
            self.performance_stats["average_latency"] = (
                self.performance_stats["average_latency"]
                * (self.performance_stats["total_calls"] - 1)
                + latency
            ) / self.performance_stats["total_calls"]

            return result

        except Exception as e:
            self.logger.error(f"STT transcription failed: {e}")
            return STTResult(success=False, error=str(e))

    async def tts_synthesize(
        self, text: str, voice_id: str = "default", speed: float = 1.0
    ) -> TTSResult:
        """Synthesize speech using fastest available method"""
        start_time = time.time()

        try:
            if self.communication_mode == "grpc" and self.grpc_client:
                result = await self.grpc_client.synthesize_speech(text, voice_id, speed)
                self.performance_stats["grpc_calls"] += 1
            else:
                # Direct function call
                handler = self.direct_handlers.get("tts")
                if handler:
                    result = await handler(text, voice_id, speed)
                else:
                    result = TTSResult(success=False, error="No TTS handler")
                self.performance_stats["direct_calls"] += 1

            # Update performance stats
            latency = time.time() - start_time
            self.performance_stats["total_calls"] += 1
            self.performance_stats["average_latency"] = (
                self.performance_stats["average_latency"]
                * (self.performance_stats["total_calls"] - 1)
                + latency
            ) / self.performance_stats["total_calls"]

            return result

        except Exception as e:
            self.logger.error(f"TTS synthesis failed: {e}")
            return TTSResult(success=False, error=str(e))

    async def ai_process(
        self, user_input: str, session_id: str, context: Dict[str, Any] = None
    ) -> AIResult:
        """Process AI request using fastest available method"""
        start_time = time.time()

        try:
            if self.communication_mode == "grpc" and self.grpc_client:
                result = await self.grpc_client.process_ai_request(
                    user_input, session_id, context
                )
                self.performance_stats["grpc_calls"] += 1
            else:
                # Direct function call
                handler = self.direct_handlers.get("ai")
                if handler:
                    result = await handler(user_input, session_id, context)
                else:
                    result = AIResult(success=False, error="No AI handler")
                self.performance_stats["direct_calls"] += 1

            # Update performance stats
            latency = time.time() - start_time
            self.performance_stats["total_calls"] += 1
            self.performance_stats["average_latency"] = (
                self.performance_stats["average_latency"]
                * (self.performance_stats["total_calls"] - 1)
                + latency
            ) / self.performance_stats["total_calls"]

            return result

        except Exception as e:
            self.logger.error(f"AI processing failed: {e}")
            return AIResult(success=False, error=str(e))

    async def shutdown(self):
        """Shutdown internal communication system"""
        try:
            if self.grpc_client:
                await self.grpc_client.disconnect()

            if self.grpc_server:
                await self.grpc_server.stop_server()

            self.logger.debug("Internal communication system shut down")

        except Exception as e:
            self.logger.error(f"Shutdown error: {e}")

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        return {
            "communication_mode": self.communication_mode,
            "total_calls": self.performance_stats["total_calls"],
            "grpc_calls": self.performance_stats["grpc_calls"],
            "direct_calls": self.performance_stats["direct_calls"],
            "average_latency_ms": self.performance_stats["average_latency"] * 1000,
            "grpc_percentage": (
                self.performance_stats["grpc_calls"]
                / max(self.performance_stats["total_calls"], 1)
                * 100
            ),
        }
