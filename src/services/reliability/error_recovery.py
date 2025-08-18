"""
OCTAVIA Enterprise Error Recovery System
Comprehensive error handling and automatic recovery for 24/7 operation
Based on proven ThreadPoolExecutor and cleanup patterns
"""

import asyncio
import logging
import time
import threading
import traceback
import sys
import os
from typing import Dict, Any, Optional, List, Callable, Union
from dataclasses import dataclass, field
from enum import Enum
from functools import wraps
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import queue
import psutil


class ErrorSeverity(Enum):
    """Error severity levels"""
    LOW = "low"           # Minor issues, continue operation
    MEDIUM = "medium"     # Significant issues, attempt recovery
    HIGH = "high"         # Major issues, restart component
    CRITICAL = "critical" # System-threatening, full restart


class ComponentState(Enum):
    """Component operational states"""
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    FAILING = "failing"
    FAILED = "failed"
    RECOVERING = "recovering"
    RESTARTING = "restarting"


@dataclass
class ErrorEvent:
    """Error event for tracking and analysis"""
    timestamp: float
    component: str
    error_type: str
    severity: ErrorSeverity
    message: str
    traceback_str: str
    recovery_attempted: bool = False
    recovery_successful: bool = False
    occurrence_count: int = 1


@dataclass
class ComponentHealth:
    """Component health tracking"""
    component_name: str
    state: ComponentState = ComponentState.HEALTHY
    last_error: Optional[ErrorEvent] = None
    error_count: int = 0
    restart_count: int = 0
    last_restart: float = 0
    uptime_start: float = field(default_factory=time.time)
    consecutive_failures: int = 0


@dataclass
class RecoveryConfig:
    """Recovery configuration"""
    # Retry settings
    max_retries: int = 3
    retry_delay: float = 1.0
    exponential_backoff: bool = True
    max_retry_delay: float = 60.0
    
    # Component restart settings
    max_restarts_per_hour: int = 5
    restart_cooldown: float = 300.0  # 5 minutes
    
    # Circuit breaker settings
    failure_threshold: int = 5
    circuit_open_duration: float = 300.0  # 5 minutes
    
    # Resource monitoring
    memory_threshold: float = 0.9  # 90% memory usage
    cpu_threshold: float = 0.9     # 90% CPU usage
    disk_threshold: float = 0.95   # 95% disk usage
    
    # Automatic recovery
    auto_recovery_enabled: bool = True
    escalation_enabled: bool = True


class ErrorRecoverySystem:
    """
    Enterprise Error Recovery System
    Comprehensive error handling with automatic recovery
    """
    
    def __init__(self, config: RecoveryConfig = None):
        """Initialize error recovery system"""
        self.logger = logging.getLogger(__name__)
        self.config = config or RecoveryConfig()
        
        # Error tracking
        self.error_history: List[ErrorEvent] = []
        self.error_counts: Dict[str, int] = {}
        self.component_health: Dict[str, ComponentHealth] = {}
        
        # Circuit breakers
        self.circuit_breakers: Dict[str, Dict[str, Any]] = {}
        
        # Recovery state
        self.recovery_active = False
        self.recovery_executor = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="error_recovery"
        )
        
        # System monitoring
        self.system_monitor_active = False
        self.system_monitor_thread = None
        self.shutdown_requested = False
        
        # Recovery callbacks
        self.recovery_callbacks: Dict[str, Callable] = {}
        self.restart_callbacks: Dict[str, Callable] = {}
        
        # Performance tracking
        self.recovery_stats = {
            'total_errors': 0,
            'successful_recoveries': 0,
            'failed_recoveries': 0,
            'component_restarts': 0,
            'system_start_time': time.time()
        }
        
        self.logger.info("Error Recovery System initialized")

    def initialize(self) -> bool:
        """Initialize error recovery system"""
        try:
            self.logger.info("Initializing Error Recovery System...")
            
            # Start system monitoring
            self._start_system_monitoring()
            
            # Register default error handlers
            self._setup_default_handlers()
            
            self.logger.info("Error Recovery System initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Error Recovery System initialization failed: {e}")
            return False

    def register_component(self, component_name: str, 
                         recovery_callback: Callable = None,
                         restart_callback: Callable = None):
        """Register component for monitoring"""
        try:
            self.component_health[component_name] = ComponentHealth(component_name)
            
            if recovery_callback:
                self.recovery_callbacks[component_name] = recovery_callback
            
            if restart_callback:
                self.restart_callbacks[component_name] = restart_callback
            
            self.logger.info(f"Component registered: {component_name}")
            
        except Exception as e:
            self.logger.error(f"Component registration failed: {e}")

    def with_error_recovery(self, component: str, severity: ErrorSeverity = ErrorSeverity.MEDIUM):
        """Decorator for automatic error recovery"""
        def decorator(func):
            @wraps(func)
            async def async_wrapper(*args, **kwargs):
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    await self.handle_error(component, e, severity)
                    raise
            
            @wraps(func)
            def sync_wrapper(*args, **kwargs):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    asyncio.create_task(self.handle_error(component, e, severity))
                    raise
            
            return async_wrapper if asyncio.iscoroutinefunction(func) else sync_wrapper
        return decorator

    async def handle_error(self, component: str, error: Exception, 
                          severity: ErrorSeverity = ErrorSeverity.MEDIUM) -> bool:
        """Handle error with automatic recovery"""
        try:
            # Create error event
            error_event = ErrorEvent(
                timestamp=time.time(),
                component=component,
                error_type=type(error).__name__,
                severity=severity,
                message=str(error),
                traceback_str=traceback.format_exc()
            )
            
            # Update statistics
            self.recovery_stats['total_errors'] += 1
            self.error_history.append(error_event)
            
            # Keep only last 1000 errors
            if len(self.error_history) > 1000:
                self.error_history = self.error_history[-1000:]
            
            # Update component health
            self._update_component_health(component, error_event)
            
            # Log error
            self.logger.error(f"Error in {component}: {error_event.message}")
            if severity in [ErrorSeverity.HIGH, ErrorSeverity.CRITICAL]:
                self.logger.error(f"Stack trace:\n{error_event.traceback_str}")
            
            # Check circuit breaker
            if self._is_circuit_open(component):
                self.logger.warning(f"Circuit breaker open for {component}")
                return False
            
            # Attempt recovery based on severity
            recovery_success = False
            if self.config.auto_recovery_enabled:
                if severity == ErrorSeverity.LOW:
                    recovery_success = await self._handle_low_severity_error(component, error_event)
                elif severity == ErrorSeverity.MEDIUM:
                    recovery_success = await self._handle_medium_severity_error(component, error_event)
                elif severity == ErrorSeverity.HIGH:
                    recovery_success = await self._handle_high_severity_error(component, error_event)
                elif severity == ErrorSeverity.CRITICAL:
                    recovery_success = await self._handle_critical_error(component, error_event)
            
            # Update recovery statistics
            if recovery_success:
                self.recovery_stats['successful_recoveries'] += 1
                error_event.recovery_successful = True
            else:
                self.recovery_stats['failed_recoveries'] += 1
            
            error_event.recovery_attempted = True
            return recovery_success
            
        except Exception as e:
            self.logger.critical(f"Error in error handler: {e}")
            return False

    async def _handle_low_severity_error(self, component: str, error_event: ErrorEvent) -> bool:
        """Handle low severity errors"""
        try:
            # Just log and continue
            self.logger.info(f"Low severity error in {component} - continuing operation")
            return True
            
        except Exception as e:
            self.logger.error(f"Low severity error handling failed: {e}")
            return False

    async def _handle_medium_severity_error(self, component: str, error_event: ErrorEvent) -> bool:
        """Handle medium severity errors with retry"""
        try:
            # Attempt retry with exponential backoff
            for attempt in range(self.config.max_retries):
                try:
                    self.logger.info(f"Attempting recovery for {component} (attempt {attempt + 1})")
                    
                    # Call component-specific recovery
                    if component in self.recovery_callbacks:
                        success = await self._execute_with_timeout(
                            self.recovery_callbacks[component], 
                            timeout=30.0
                        )
                        if success:
                            self.logger.info(f"Recovery successful for {component}")
                            self._reset_circuit_breaker(component)
                            return True
                    
                    # Wait before next attempt
                    if attempt < self.config.max_retries - 1:
                        delay = self._calculate_retry_delay(attempt)
                        await asyncio.sleep(delay)
                        
                except Exception as e:
                    self.logger.warning(f"Recovery attempt {attempt + 1} failed: {e}")
            
            # All retries failed
            self.logger.error(f"All recovery attempts failed for {component}")
            self._trip_circuit_breaker(component)
            return False
            
        except Exception as e:
            self.logger.error(f"Medium severity error handling failed: {e}")
            return False

    async def _handle_high_severity_error(self, component: str, error_event: ErrorEvent) -> bool:
        """Handle high severity errors with component restart"""
        try:
            # Check restart limits
            health = self.component_health.get(component)
            if health and not self._can_restart_component(component):
                self.logger.error(f"Component {component} restart limit exceeded")
                return False
            
            self.logger.warning(f"Attempting component restart for {component}")
            
            # Call component restart
            if component in self.restart_callbacks:
                success = await self._execute_with_timeout(
                    self.restart_callbacks[component],
                    timeout=60.0
                )
                
                if success:
                    self.logger.info(f"Component restart successful: {component}")
                    self._record_component_restart(component)
                    self._reset_circuit_breaker(component)
                    return True
                else:
                    self.logger.error(f"Component restart failed: {component}")
            
            return False
            
        except Exception as e:
            self.logger.error(f"High severity error handling failed: {e}")
            return False

    async def _handle_critical_error(self, component: str, error_event: ErrorEvent) -> bool:
        """Handle critical errors with escalation"""
        try:
            self.logger.critical(f"Critical error in {component} - escalating to system recovery")
            
            # Escalate to system-wide recovery if enabled
            if self.config.escalation_enabled:
                return await self._escalate_to_system_recovery(component, error_event)
            
            return False
            
        except Exception as e:
            self.logger.critical(f"Critical error handling failed: {e}")
            return False

    async def _escalate_to_system_recovery(self, component: str, error_event: ErrorEvent) -> bool:
        """Escalate to system-wide recovery"""
        try:
            self.logger.critical("Initiating system-wide recovery")
            
            # This would trigger a full system restart
            # Implementation depends on specific system architecture
            
            return False  # Placeholder
            
        except Exception as e:
            self.logger.critical(f"System recovery escalation failed: {e}")
            return False

    def _update_component_health(self, component: str, error_event: ErrorEvent):
        """Update component health status"""
        try:
            if component not in self.component_health:
                self.component_health[component] = ComponentHealth(component)
            
            health = self.component_health[component]
            health.error_count += 1
            health.last_error = error_event
            health.consecutive_failures += 1
            
            # Update state based on error severity and frequency
            if error_event.severity == ErrorSeverity.CRITICAL:
                health.state = ComponentState.FAILED
            elif error_event.severity == ErrorSeverity.HIGH:
                health.state = ComponentState.FAILING
            elif health.consecutive_failures >= 3:
                health.state = ComponentState.DEGRADED
            
        except Exception as e:
            self.logger.error(f"Component health update failed: {e}")

    def _can_restart_component(self, component: str) -> bool:
        """Check if component can be restarted"""
        try:
            health = self.component_health.get(component)
            if not health:
                return True
            
            # Check restart frequency
            current_time = time.time()
            one_hour_ago = current_time - 3600
            
            recent_restarts = 0
            if health.last_restart > one_hour_ago:
                recent_restarts = health.restart_count
            
            if recent_restarts >= self.config.max_restarts_per_hour:
                return False
            
            # Check cooldown period
            if current_time - health.last_restart < self.config.restart_cooldown:
                return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"Restart check failed: {e}")
            return False

    def _record_component_restart(self, component: str):
        """Record component restart"""
        try:
            if component not in self.component_health:
                self.component_health[component] = ComponentHealth(component)
            
            health = self.component_health[component]
            health.restart_count += 1
            health.last_restart = time.time()
            health.consecutive_failures = 0
            health.state = ComponentState.HEALTHY
            health.uptime_start = time.time()
            
            self.recovery_stats['component_restarts'] += 1
            
        except Exception as e:
            self.logger.error(f"Restart recording failed: {e}")

    def _is_circuit_open(self, component: str) -> bool:
        """Check if circuit breaker is open"""
        try:
            if component not in self.circuit_breakers:
                return False
            
            breaker = self.circuit_breakers[component]
            if not breaker['open']:
                return False
            
            # Check if circuit should be reset
            if time.time() - breaker['open_time'] > self.config.circuit_open_duration:
                breaker['open'] = False
                self.logger.info(f"Circuit breaker reset for {component}")
                return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"Circuit breaker check failed: {e}")
            return False

    def _trip_circuit_breaker(self, component: str):
        """Trip circuit breaker for component"""
        try:
            self.circuit_breakers[component] = {
                'open': True,
                'open_time': time.time(),
                'failure_count': self.circuit_breakers.get(component, {}).get('failure_count', 0) + 1
            }
            
            self.logger.warning(f"Circuit breaker tripped for {component}")
            
        except Exception as e:
            self.logger.error(f"Circuit breaker trip failed: {e}")

    def _reset_circuit_breaker(self, component: str):
        """Reset circuit breaker for component"""
        try:
            if component in self.circuit_breakers:
                self.circuit_breakers[component]['open'] = False
                self.circuit_breakers[component]['failure_count'] = 0
                self.logger.info(f"Circuit breaker reset for {component}")
                
        except Exception as e:
            self.logger.error(f"Circuit breaker reset failed: {e}")

    def _calculate_retry_delay(self, attempt: int) -> float:
        """Calculate retry delay with exponential backoff"""
        if not self.config.exponential_backoff:
            return self.config.retry_delay
        
        delay = self.config.retry_delay * (2 ** attempt)
        return min(delay, self.config.max_retry_delay)

    async def _execute_with_timeout(self, callback: Callable, timeout: float = 30.0) -> bool:
        """Execute callback with timeout"""
        try:
            if asyncio.iscoroutinefunction(callback):
                await asyncio.wait_for(callback(), timeout=timeout)
            else:
                future = self.recovery_executor.submit(callback)
                await asyncio.wait_for(asyncio.wrap_future(future), timeout=timeout)
            return True
            
        except TimeoutError:
            self.logger.error(f"Callback execution timed out after {timeout}s")
            return False
        except Exception as e:
            self.logger.error(f"Callback execution failed: {e}")
            return False

    def _start_system_monitoring(self):
        """Start system resource monitoring"""
        try:
            self.system_monitor_active = True
            self.system_monitor_thread = threading.Thread(
                target=self._system_monitor_loop,
                daemon=True,
                name="system_monitor"
            )
            self.system_monitor_thread.start()
            
            self.logger.info("System monitoring started")
            
        except Exception as e:
            self.logger.error(f"System monitoring start failed: {e}")

    def _system_monitor_loop(self):
        """System monitoring loop"""
        while self.system_monitor_active and not self.shutdown_requested:
            try:
                # Monitor system resources
                cpu_percent = psutil.cpu_percent(interval=1)
                memory = psutil.virtual_memory()
                disk = psutil.disk_usage('/')
                
                # Check thresholds
                if cpu_percent > self.config.cpu_threshold * 100:
                    self.logger.warning(f"High CPU usage: {cpu_percent:.1f}%")
                
                if memory.percent > self.config.memory_threshold * 100:
                    self.logger.warning(f"High memory usage: {memory.percent:.1f}%")
                
                if disk.percent > self.config.disk_threshold * 100:
                    self.logger.warning(f"High disk usage: {disk.percent:.1f}%")
                
                time.sleep(60)  # Check every minute
                
            except Exception as e:
                self.logger.error(f"System monitoring error: {e}")
                time.sleep(30)

    def _setup_default_handlers(self):
        """Setup default error handlers"""
        try:
            # Setup global exception handler
            def handle_exception(exc_type, exc_value, exc_traceback):
                if issubclass(exc_type, KeyboardInterrupt):
                    sys.__excepthook__(exc_type, exc_value, exc_traceback)
                    return
                
                self.logger.critical(
                    "Uncaught exception",
                    exc_info=(exc_type, exc_value, exc_traceback)
                )
                
                # Handle as critical error
                asyncio.create_task(
                    self.handle_error("system", exc_value, ErrorSeverity.CRITICAL)
                )
            
            sys.excepthook = handle_exception
            
        except Exception as e:
            self.logger.error(f"Default handler setup failed: {e}")

    def get_system_health(self) -> Dict[str, Any]:
        """Get comprehensive system health report"""
        try:
            current_time = time.time()
            uptime = current_time - self.recovery_stats['system_start_time']
            
            # Overall health status
            healthy_components = sum(1 for h in self.component_health.values() 
                                   if h.state == ComponentState.HEALTHY)
            total_components = len(self.component_health)
            
            return {
                'overall_health': 'healthy' if healthy_components == total_components else 'degraded',
                'uptime_seconds': uptime,
                'components': {
                    name: {
                        'state': health.state.value,
                        'error_count': health.error_count,
                        'restart_count': health.restart_count,
                        'uptime': current_time - health.uptime_start,
                        'consecutive_failures': health.consecutive_failures
                    }
                    for name, health in self.component_health.items()
                },
                'recovery_stats': self.recovery_stats.copy(),
                'recent_errors': [
                    {
                        'timestamp': e.timestamp,
                        'component': e.component,
                        'error_type': e.error_type,
                        'severity': e.severity.value,
                        'message': e.message[:100]  # Truncate for display
                    }
                    for e in self.error_history[-10:]  # Last 10 errors
                ],
                'circuit_breakers': {
                    component: breaker['open']
                    for component, breaker in self.circuit_breakers.items()
                }
            }
            
        except Exception as e:
            self.logger.error(f"Health report generation failed: {e}")
            return {'overall_health': 'unknown', 'error': str(e)}

    def shutdown(self):
        """Shutdown error recovery system"""
        try:
            self.logger.info("Shutting down Error Recovery System...")
            self.shutdown_requested = True
            self.system_monitor_active = False
            
            # Wait for monitoring thread
            if self.system_monitor_thread and self.system_monitor_thread.is_alive():
                self.system_monitor_thread.join(timeout=5.0)
            
            # Shutdown executor
            self.recovery_executor.shutdown(wait=True)
            
            self.logger.info("Error Recovery System shutdown complete")
            
        except Exception as e:
            self.logger.error(f"Error Recovery System shutdown failed: {e}")


# Convenience functions
def create_error_recovery_system(config: RecoveryConfig = None) -> ErrorRecoverySystem:
    """Create and initialize error recovery system"""
    system = ErrorRecoverySystem(config)
    system.initialize()
    return system


# Example usage
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)
    
    # Test error recovery
    recovery_system = create_error_recovery_system()
    
    # Register a test component
    def test_recovery():
        print("Test recovery callback executed")
        return True
    
    recovery_system.register_component("test_component", recovery_callback=test_recovery)
    
    # Simulate an error
    async def test_error():
        try:
            raise ValueError("Test error")
        except Exception as e:
            await recovery_system.handle_error("test_component", e, ErrorSeverity.MEDIUM)
    
    # Run test
    asyncio.run(test_error())
    
    # Get health report
    health = recovery_system.get_system_health()
    print("System Health:", health)
    
    recovery_system.shutdown()