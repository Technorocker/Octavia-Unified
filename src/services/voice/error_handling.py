"""
Robust Error Handling and Recovery for Voice System
Implements comprehensive error handling, fallback mechanisms, and system recovery
"""

import asyncio
import logging
import time
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass
from enum import Enum
import traceback


class ErrorSeverity(Enum):
    LOW = "low"  # Minor issues, continue operation
    MEDIUM = "medium"  # Significant issues, attempt recovery
    HIGH = "high"  # Critical issues, fallback required
    CRITICAL = "critical"  # System-level issues, shutdown may be required


class ErrorCategory(Enum):
    AUDIO = "audio"  # Audio input/output issues
    WAKEWORD = "wakeword"  # Wake word detection issues
    STT = "stt"  # Speech-to-text issues
    TTS = "tts"  # Text-to-speech issues
    AI_PROCESSING = "ai_processing"  # AI supervisor issues
    NETWORK = "network"  # Network connectivity issues
    SESSION = "session"  # Session management issues
    CONFIGURATION = "configuration"  # Configuration issues
    SYSTEM = "system"  # System-level issues


@dataclass
class ErrorEvent:
    """Represents an error event in the voice system"""

    id: str
    timestamp: float
    category: ErrorCategory
    severity: ErrorSeverity
    component: str
    message: str
    exception: Optional[Exception] = None
    context: Dict[str, Any] = None
    session_id: Optional[str] = None
    recovery_attempted: bool = False
    recovery_successful: bool = False
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.context is None:
            self.context = {}
        if self.metadata is None:
            self.metadata = {}


@dataclass
class RecoveryAction:
    """Defines a recovery action for specific error types"""

    name: str
    category: ErrorCategory
    severity_threshold: ErrorSeverity
    action_function: Callable
    max_attempts: int = 3
    cooldown_seconds: float = 5.0
    timeout_seconds: float = 30.0
    prerequisites: List[str] = None

    def __post_init__(self):
        if self.prerequisites is None:
            self.prerequisites = []


class VoiceErrorHandler:
    """
    Comprehensive error handling system for voice processing
    Provides automatic recovery, fallback mechanisms, and system resilience
    """

    def __init__(self, max_error_history: int = 1000):
        self.logger = logging.getLogger(__name__)
        self.max_error_history = max_error_history

        # Error tracking
        self.error_history: List[ErrorEvent] = []
        self.error_counts: Dict[str, int] = {}
        self.last_recovery_attempts: Dict[str, float] = {}

        # Recovery actions
        self.recovery_actions: Dict[str, RecoveryAction] = {}

        # Error callbacks
        self.error_callbacks: Dict[ErrorCategory, List[Callable]] = {
            category: [] for category in ErrorCategory
        }

        # Circuit breaker states
        self.circuit_breakers: Dict[str, Dict[str, Any]] = {}

        # System health monitoring
        self.component_health: Dict[str, Dict[str, Any]] = {}

        # Initialize default recovery actions
        self._register_default_recovery_actions()

    def register_recovery_action(self, action: RecoveryAction):
        """Register a recovery action for specific error types"""
        key = f"{action.category.value}_{action.severity_threshold.value}"
        self.recovery_actions[key] = action
        self.logger.info(f"Registered recovery action: {action.name}")

    def add_error_callback(self, category: ErrorCategory, callback: Callable):
        """Add callback for specific error categories"""
        self.error_callbacks[category].append(callback)

    async def handle_error(
        self,
        category: ErrorCategory,
        severity: ErrorSeverity,
        component: str,
        message: str,
        exception: Optional[Exception] = None,
        context: Dict[str, Any] = None,
        session_id: Optional[str] = None,
    ) -> bool:
        """
        Handle an error with appropriate recovery actions
        Returns True if error was handled successfully
        """

        # Create error event
        error_event = ErrorEvent(
            id=f"{int(time.time()*1000)}_{component}",
            timestamp=time.time(),
            category=category,
            severity=severity,
            component=component,
            message=message,
            exception=exception,
            context=context or {},
            session_id=session_id,
        )

        # Log error
        self._log_error(error_event)

        # Record error
        self._record_error(error_event)

        # Check circuit breaker
        if self._check_circuit_breaker(component, category):
            self.logger.warning(
                f"Circuit breaker open for {component}:{category.value}"
            )
            return False

        # Trigger callbacks
        await self._trigger_error_callbacks(error_event)

        # Attempt recovery if appropriate
        recovery_successful = False
        if severity in [ErrorSeverity.MEDIUM, ErrorSeverity.HIGH]:
            recovery_successful = await self._attempt_recovery(error_event)

        # Update circuit breaker
        self._update_circuit_breaker(component, category, recovery_successful)

        # Critical error handling
        if severity == ErrorSeverity.CRITICAL and not recovery_successful:
            await self._handle_critical_error(error_event)

        return recovery_successful

    def _log_error(self, error: ErrorEvent):
        """Log error with appropriate level"""
        log_message = f"[{error.component}] {error.category.value}: {error.message}"

        if error.session_id:
            log_message += f" (session: {error.session_id})"

        if error.severity == ErrorSeverity.LOW:
            self.logger.info(log_message)
        elif error.severity == ErrorSeverity.MEDIUM:
            self.logger.warning(log_message)
        elif error.severity == ErrorSeverity.HIGH:
            self.logger.error(log_message)
        elif error.severity == ErrorSeverity.CRITICAL:
            self.logger.critical(log_message)

        # Log exception traceback if available
        if error.exception:
            self.logger.debug(
                f"Exception details: {traceback.format_exception(type(error.exception), error.exception, error.exception.__traceback__)}"
            )

    def _record_error(self, error: ErrorEvent):
        """Record error in history and update counts"""

        # Add to history
        self.error_history.append(error)

        # Trim history if needed
        if len(self.error_history) > self.max_error_history:
            self.error_history = self.error_history[-self.max_error_history :]

        # Update counts
        error_key = f"{error.component}:{error.category.value}"
        self.error_counts[error_key] = self.error_counts.get(error_key, 0) + 1

    def _check_circuit_breaker(self, component: str, category: ErrorCategory) -> bool:
        """Check if circuit breaker is open for component/category"""
        key = f"{component}:{category.value}"

        if key not in self.circuit_breakers:
            return False

        breaker = self.circuit_breakers[key]

        # Check if breaker is open and cooling down
        if breaker["state"] == "open":
            if time.time() - breaker["last_failure"] < breaker["cooldown"]:
                return True
            else:
                # Try half-open state
                breaker["state"] = "half_open"
                return False

        return False

    def _update_circuit_breaker(
        self, component: str, category: ErrorCategory, success: bool
    ):
        """Update circuit breaker state based on operation result"""
        key = f"{component}:{category.value}"

        if key not in self.circuit_breakers:
            self.circuit_breakers[key] = {
                "state": "closed",
                "failure_count": 0,
                "last_failure": 0,
                "cooldown": 30.0,  # 30 second cooldown
                "failure_threshold": 5,
            }

        breaker = self.circuit_breakers[key]

        if success:
            breaker["failure_count"] = 0
            breaker["state"] = "closed"
        else:
            breaker["failure_count"] += 1
            breaker["last_failure"] = time.time()

            if breaker["failure_count"] >= breaker["failure_threshold"]:
                breaker["state"] = "open"
                self.logger.warning(f"Circuit breaker opened for {key}")

    async def _trigger_error_callbacks(self, error: ErrorEvent):
        """Trigger registered error callbacks"""
        callbacks = self.error_callbacks.get(error.category, [])

        for callback in callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(error)
                else:
                    callback(error)
            except Exception as e:
                self.logger.error(f"Error callback failed: {e}")

    async def _attempt_recovery(self, error: ErrorEvent) -> bool:
        """Attempt recovery for the error"""

        # Find applicable recovery actions
        recovery_keys = [
            f"{error.category.value}_{error.severity.value}",
            f"{error.category.value}_medium",  # Fallback to medium severity
            f"{error.category.value}_low",  # Fallback to low severity
        ]

        recovery_action = None
        for key in recovery_keys:
            if key in self.recovery_actions:
                recovery_action = self.recovery_actions[key]
                break

        if not recovery_action:
            self.logger.debug(
                f"No recovery action found for {error.category.value}:{error.severity.value}"
            )
            return False

        # Check cooldown
        cooldown_key = f"{error.component}:{recovery_action.name}"
        last_attempt = self.last_recovery_attempts.get(cooldown_key, 0)

        if time.time() - last_attempt < recovery_action.cooldown_seconds:
            self.logger.debug(f"Recovery action {recovery_action.name} in cooldown")
            return False

        # Record attempt
        self.last_recovery_attempts[cooldown_key] = time.time()
        error.recovery_attempted = True

        # Execute recovery action
        try:
            self.logger.info(f"Attempting recovery: {recovery_action.name}")

            if asyncio.iscoroutinefunction(recovery_action.action_function):
                success = await asyncio.wait_for(
                    recovery_action.action_function(error),
                    timeout=recovery_action.timeout_seconds,
                )
            else:
                success = recovery_action.action_function(error)

            error.recovery_successful = success

            if success:
                self.logger.info(f"Recovery successful: {recovery_action.name}")
            else:
                self.logger.warning(f"Recovery failed: {recovery_action.name}")

            return success

        except asyncio.TimeoutError:
            self.logger.error(f"Recovery action {recovery_action.name} timed out")
            return False
        except Exception as e:
            self.logger.error(f"Recovery action {recovery_action.name} failed: {e}")
            return False

    async def _handle_critical_error(self, error: ErrorEvent):
        """Handle critical errors that may require system intervention"""
        self.logger.critical(f"Critical error in {error.component}: {error.message}")

        # Record component as unhealthy
        self.component_health[error.component] = {
            "healthy": False,
            "last_error": error.timestamp,
            "error_message": error.message,
        }

        # Trigger critical error callbacks
        for callback in self.error_callbacks.get(ErrorCategory.SYSTEM, []):
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(error)
                else:
                    callback(error)
            except Exception as e:
                self.logger.error(f"Critical error callback failed: {e}")

    def _register_default_recovery_actions(self):
        """Register default recovery actions for common error scenarios"""

        # Audio system recovery
        self.register_recovery_action(
            RecoveryAction(
                name="restart_audio_stream",
                category=ErrorCategory.AUDIO,
                severity_threshold=ErrorSeverity.MEDIUM,
                action_function=self._recover_audio_stream,
                max_attempts=3,
                cooldown_seconds=10.0,
            )
        )

        # Wake word detection recovery
        self.register_recovery_action(
            RecoveryAction(
                name="restart_wakeword_detection",
                category=ErrorCategory.WAKEWORD,
                severity_threshold=ErrorSeverity.MEDIUM,
                action_function=self._recover_wakeword_detection,
                max_attempts=2,
                cooldown_seconds=15.0,
            )
        )

        # STT service recovery
        self.register_recovery_action(
            RecoveryAction(
                name="fallback_to_local_stt",
                category=ErrorCategory.STT,
                severity_threshold=ErrorSeverity.MEDIUM,
                action_function=self._recover_stt_service,
                max_attempts=1,
                cooldown_seconds=5.0,
            )
        )

        # TTS service recovery
        self.register_recovery_action(
            RecoveryAction(
                name="fallback_to_local_tts",
                category=ErrorCategory.TTS,
                severity_threshold=ErrorSeverity.MEDIUM,
                action_function=self._recover_tts_service,
                max_attempts=1,
                cooldown_seconds=5.0,
            )
        )

        # AI processing recovery
        self.register_recovery_action(
            RecoveryAction(
                name="restart_ai_supervisor",
                category=ErrorCategory.AI_PROCESSING,
                severity_threshold=ErrorSeverity.HIGH,
                action_function=self._recover_ai_processing,
                max_attempts=2,
                cooldown_seconds=30.0,
            )
        )

        # Network recovery
        self.register_recovery_action(
            RecoveryAction(
                name="check_network_connectivity",
                category=ErrorCategory.NETWORK,
                severity_threshold=ErrorSeverity.MEDIUM,
                action_function=self._recover_network_connectivity,
                max_attempts=3,
                cooldown_seconds=20.0,
            )
        )

        # Session recovery
        self.register_recovery_action(
            RecoveryAction(
                name="recreate_session",
                category=ErrorCategory.SESSION,
                severity_threshold=ErrorSeverity.MEDIUM,
                action_function=self._recover_session,
                max_attempts=1,
                cooldown_seconds=5.0,
            )
        )

    # Default recovery action implementations
    async def _recover_audio_stream(self, error: ErrorEvent) -> bool:
        """Recover audio stream issues"""
        self.logger.debug("Attempting to recover audio stream")
        # Implementation would restart audio components
        # This is a placeholder - actual implementation depends on audio system
        return True

    async def _recover_wakeword_detection(self, error: ErrorEvent) -> bool:
        """Recover wake word detection issues"""
        self.logger.debug("Attempting to recover wake word detection")
        # Implementation would restart wake word detection
        return True

    async def _recover_stt_service(self, error: ErrorEvent) -> bool:
        """Recover STT service issues"""
        self.logger.debug("Attempting to recover STT service (fallback to local)")
        # Implementation would switch to local STT processing
        return True

    async def _recover_tts_service(self, error: ErrorEvent) -> bool:
        """Recover TTS service issues"""
        self.logger.debug("Attempting to recover TTS service (fallback to local)")
        # Implementation would switch to local TTS processing
        return True

    async def _recover_ai_processing(self, error: ErrorEvent) -> bool:
        """Recover AI processing issues"""
        self.logger.debug("Attempting to recover AI processing")
        # Implementation would restart AI supervisor
        return False  # Complex recovery, often requires manual intervention

    async def _recover_network_connectivity(self, error: ErrorEvent) -> bool:
        """Recover network connectivity issues"""
        self.logger.debug("Checking network connectivity")

        try:
            import aiohttp

            async with aiohttp.ClientSession() as session:
                async with session.get("http://httpbin.org/get", timeout=5) as response:
                    return response.status == 200
        except Exception:
            return False

    async def _recover_session(self, error: ErrorEvent) -> bool:
        """Recover session issues"""
        self.logger.debug("Attempting to recover session")
        # Implementation would recreate the voice session
        return True

    def get_error_statistics(self) -> Dict[str, Any]:
        """Get comprehensive error statistics"""
        current_time = time.time()

        # Count errors by category and severity
        category_counts = {}
        severity_counts = {}
        recent_errors = 0  # Last hour

        for error in self.error_history:
            # Category counts
            category = error.category.value
            category_counts[category] = category_counts.get(category, 0) + 1

            # Severity counts
            severity = error.severity.value
            severity_counts[severity] = severity_counts.get(severity, 0) + 1

            # Recent errors
            if current_time - error.timestamp < 3600:  # Last hour
                recent_errors += 1

        # Recovery statistics
        recovery_attempts = sum(
            1 for error in self.error_history if error.recovery_attempted
        )
        recovery_successes = sum(
            1 for error in self.error_history if error.recovery_successful
        )
        recovery_rate = recovery_successes / max(recovery_attempts, 1)

        return {
            "total_errors": len(self.error_history),
            "recent_errors": recent_errors,
            "category_breakdown": category_counts,
            "severity_breakdown": severity_counts,
            "recovery_statistics": {
                "attempts": recovery_attempts,
                "successes": recovery_successes,
                "success_rate": recovery_rate,
            },
            "circuit_breakers": {
                key: breaker["state"] for key, breaker in self.circuit_breakers.items()
            },
            "component_health": self.component_health.copy(),
        }

    def get_recent_errors(self, hours: float = 1.0) -> List[ErrorEvent]:
        """Get recent errors within specified time window"""
        cutoff_time = time.time() - (hours * 3600)
        return [error for error in self.error_history if error.timestamp >= cutoff_time]

    def clear_error_history(self):
        """Clear error history (use with caution)"""
        self.error_history.clear()
        self.error_counts.clear()
        self.logger.info("Error history cleared")

    def reset_circuit_breaker(self, component: str, category: ErrorCategory):
        """Manually reset a circuit breaker"""
        key = f"{component}:{category.value}"
        if key in self.circuit_breakers:
            self.circuit_breakers[key]["state"] = "closed"
            self.circuit_breakers[key]["failure_count"] = 0
            self.logger.info(f"Circuit breaker reset for {key}")

    def is_component_healthy(self, component: str) -> bool:
        """Check if a component is healthy"""
        health_info = self.component_health.get(component)
        if not health_info:
            return True  # Assume healthy if no error recorded

        return health_info.get("healthy", True)

    async def run_health_check(self) -> Dict[str, Any]:
        """Run comprehensive health check"""
        health_status = {
            "overall_healthy": True,
            "components": {},
            "error_rate": 0.0,
            "circuit_breakers_open": 0,
            "recent_critical_errors": 0,
        }

        # Check error rate
        recent_errors = len(self.get_recent_errors(1.0))  # Last hour
        health_status["error_rate"] = recent_errors / 60.0  # Errors per minute

        if health_status["error_rate"] > 1.0:  # More than 1 error per minute
            health_status["overall_healthy"] = False

        # Check circuit breakers
        for key, breaker in self.circuit_breakers.items():
            if breaker["state"] == "open":
                health_status["circuit_breakers_open"] += 1
                health_status["overall_healthy"] = False

        # Check recent critical errors
        for error in self.get_recent_errors(1.0):
            if error.severity == ErrorSeverity.CRITICAL:
                health_status["recent_critical_errors"] += 1
                health_status["overall_healthy"] = False

        # Component health
        for component, health_info in self.component_health.items():
            health_status["components"][component] = health_info["healthy"]
            if not health_info["healthy"]:
                health_status["overall_healthy"] = False

        return health_status
