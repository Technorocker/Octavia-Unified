"""
OCTAVIA GPU Performance Optimizer
RTX 3060 12GB optimization for voice AI workloads
Enterprise-grade GPU resource management
"""

import logging
import time
import threading
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from functools import lru_cache
import os
import psutil

try:
    import torch
    import torch.cuda
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import nvidia_ml_py3 as nvml
    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False


@dataclass
class GPUOptimizationConfig:
    """GPU optimization configuration for RTX 3060"""
    # RTX 3060 12GB specific settings
    target_vram_usage: float = 0.85  # Use 85% of 12GB = ~10.2GB
    memory_growth: bool = True  # Enable memory growth
    mixed_precision: bool = True  # Use FP16 for performance
    
    # Performance settings
    enable_cudnn_benchmark: bool = True
    enable_tf32: bool = True  # Tensor Float-32 for RTX 30 series
    memory_pool_size: Optional[int] = None  # Auto-detect
    
    # Monitoring settings
    monitoring_interval: float = 30.0  # Check every 30 seconds
    temperature_warning: float = 80.0  # Warning at 80°C
    temperature_critical: float = 85.0  # Critical at 85°C
    
    # Memory management
    auto_memory_cleanup: bool = True
    memory_cleanup_threshold: float = 0.9  # Cleanup when 90% full


class GPUOptimizer:
    """
    RTX 3060 12GB Performance Optimizer
    Maximizes voice AI performance while maintaining stability
    """
    
    def __init__(self, config: GPUOptimizationConfig = None):
        """Initialize GPU optimizer"""
        self.logger = logging.getLogger(__name__)
        self.config = config or GPUOptimizationConfig()
        
        # GPU state
        self.gpu_available = False
        self.gpu_device_count = 0
        self.gpu_properties = {}
        self.nvml_initialized = False
        
        # Performance tracking
        self.performance_stats = {
            'memory_usage_history': [],
            'temperature_history': [],
            'utilization_history': [],
            'optimization_start_time': time.time(),
            'memory_cleanups': 0,
            'performance_warnings': 0
        }
        
        # Monitoring
        self.monitoring_active = False
        self.monitoring_thread = None
        self.shutdown_requested = False
        
        self.logger.info("GPU Optimizer initialized for RTX 3060 12GB")

    def initialize(self) -> bool:
        """Initialize GPU optimization"""
        try:
            self.logger.info("Initializing GPU optimization for RTX 3060...")
            
            # Check PyTorch availability
            if not TORCH_AVAILABLE:
                self.logger.warning("PyTorch not available - GPU optimization disabled")
                return False
            
            # Check CUDA availability
            if not torch.cuda.is_available():
                self.logger.warning("CUDA not available - GPU optimization disabled")
                return False
            
            self.gpu_available = True
            self.gpu_device_count = torch.cuda.device_count()
            
            # Get GPU properties
            for i in range(self.gpu_device_count):
                props = torch.cuda.get_device_properties(i)
                self.gpu_properties[i] = {
                    'name': props.name,
                    'total_memory': props.total_memory,
                    'major': props.major,
                    'minor': props.minor,
                    'multi_processor_count': props.multi_processor_count
                }
                
                self.logger.info(f"GPU {i}: {props.name}")
                self.logger.info(f"  Memory: {props.total_memory / 1024**3:.1f} GB")
                self.logger.info(f"  Compute: {props.major}.{props.minor}")
            
            # Initialize NVIDIA ML
            if NVML_AVAILABLE:
                try:
                    nvml.nvmlInit()
                    self.nvml_initialized = True
                    self.logger.info("NVIDIA ML initialized for detailed monitoring")
                except Exception as e:
                    self.logger.warning(f"NVIDIA ML init failed: {e}")
            
            # Apply optimizations
            self._apply_rtx3060_optimizations()
            
            # Start monitoring
            self._start_monitoring()
            
            self.logger.info("GPU optimization initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"GPU optimization initialization failed: {e}")
            return False

    def _apply_rtx3060_optimizations(self):
        """Apply RTX 3060 specific optimizations"""
        try:
            self.logger.info("Applying RTX 3060 12GB optimizations...")
            
            # Enable cuDNN benchmark for consistent input sizes
            if self.config.enable_cudnn_benchmark:
                torch.backends.cudnn.benchmark = True
                self.logger.debug("cuDNN benchmark enabled")
            
            # Enable TensorFloat-32 for RTX 30 series
            if self.config.enable_tf32 and hasattr(torch.backends.cuda, 'matmul'):
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                self.logger.debug("TensorFloat-32 enabled")
            
            # Set memory management
            if self.config.memory_growth:
                # PyTorch doesn't have memory growth like TensorFlow
                # But we can set memory fraction
                for i in range(self.gpu_device_count):
                    total_memory = self.gpu_properties[i]['total_memory']
                    target_memory = int(total_memory * self.config.target_vram_usage)
                    
                    # This is handled by our memory monitoring instead
                    self.logger.debug(f"GPU {i}: Target memory usage {target_memory / 1024**3:.1f} GB")
            
            # Set default device to GPU 0
            if self.gpu_device_count > 0:
                torch.cuda.set_device(0)
                self.logger.info("Default CUDA device set to GPU 0")
            
            self.logger.info("RTX 3060 optimizations applied")
            
        except Exception as e:
            self.logger.error(f"Error applying GPU optimizations: {e}")

    def _start_monitoring(self):
        """Start GPU monitoring thread"""
        try:
            if self.monitoring_active:
                return
            
            self.monitoring_active = True
            self.monitoring_thread = threading.Thread(
                target=self._monitoring_loop,
                daemon=True,
                name="gpu_monitor"
            )
            self.monitoring_thread.start()
            
            self.logger.info("GPU monitoring started")
            
        except Exception as e:
            self.logger.error(f"Failed to start GPU monitoring: {e}")

    def _monitoring_loop(self):
        """GPU monitoring loop"""
        while self.monitoring_active and not self.shutdown_requested:
            try:
                # Collect GPU metrics
                metrics = self.get_gpu_metrics()
                
                # Update performance history
                self.performance_stats['memory_usage_history'].append({
                    'timestamp': time.time(),
                    'memory_used': metrics.get('memory_used', 0),
                    'memory_total': metrics.get('memory_total', 0)
                })
                
                self.performance_stats['temperature_history'].append({
                    'timestamp': time.time(),
                    'temperature': metrics.get('temperature', 0)
                })
                
                self.performance_stats['utilization_history'].append({
                    'timestamp': time.time(),
                    'utilization': metrics.get('utilization', 0)
                })
                
                # Keep only last 100 entries
                for history in ['memory_usage_history', 'temperature_history', 'utilization_history']:
                    if len(self.performance_stats[history]) > 100:
                        self.performance_stats[history] = self.performance_stats[history][-100:]
                
                # Check for issues
                self._check_gpu_health(metrics)
                
                # Auto memory cleanup if needed
                if self.config.auto_memory_cleanup:
                    self._auto_memory_cleanup(metrics)
                
                time.sleep(self.config.monitoring_interval)
                
            except Exception as e:
                self.logger.error(f"GPU monitoring error: {e}")
                time.sleep(10)  # Back off on error

    def _check_gpu_health(self, metrics: Dict[str, Any]):
        """Check GPU health and log warnings"""
        try:
            # Temperature warnings
            temp = metrics.get('temperature', 0)
            if temp >= self.config.temperature_critical:
                self.logger.critical(f"GPU temperature critical: {temp}°C")
                self.performance_stats['performance_warnings'] += 1
            elif temp >= self.config.temperature_warning:
                self.logger.warning(f"GPU temperature high: {temp}°C")
                self.performance_stats['performance_warnings'] += 1
            
            # Memory usage warnings
            memory_percent = metrics.get('memory_percent', 0)
            if memory_percent >= 95:
                self.logger.warning(f"GPU memory usage critical: {memory_percent:.1f}%")
                self.performance_stats['performance_warnings'] += 1
            elif memory_percent >= 90:
                self.logger.info(f"GPU memory usage high: {memory_percent:.1f}%")
            
        except Exception as e:
            self.logger.error(f"GPU health check error: {e}")

    def _auto_memory_cleanup(self, metrics: Dict[str, Any]):
        """Automatic memory cleanup when threshold reached"""
        try:
            memory_percent = metrics.get('memory_percent', 0)
            
            if memory_percent >= self.config.memory_cleanup_threshold * 100:
                self.logger.info(f"Auto memory cleanup triggered at {memory_percent:.1f}%")
                
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    
                    self.performance_stats['memory_cleanups'] += 1
                    self.logger.info("GPU memory cache cleared")
                
        except Exception as e:
            self.logger.error(f"Auto memory cleanup error: {e}")

    @lru_cache(maxsize=32)
    def get_optimal_device(self) -> str:
        """Get optimal device for voice AI workloads"""
        if not self.gpu_available:
            return "cpu"
        
        # For RTX 3060, always use GPU 0
        return "cuda:0"

    def get_gpu_metrics(self) -> Dict[str, Any]:
        """Get current GPU metrics"""
        metrics = {
            'gpu_available': self.gpu_available,
            'device_count': self.gpu_device_count,
            'memory_used': 0,
            'memory_total': 0,
            'memory_percent': 0,
            'temperature': 0,
            'utilization': 0,
            'power_usage': 0
        }
        
        if not self.gpu_available:
            return metrics
        
        try:
            # PyTorch memory info
            if torch.cuda.is_available():
                memory_used = torch.cuda.memory_allocated(0)
                memory_cached = torch.cuda.memory_reserved(0)
                memory_total = torch.cuda.get_device_properties(0).total_memory
                
                metrics.update({
                    'memory_used': memory_used,
                    'memory_cached': memory_cached,
                    'memory_total': memory_total,
                    'memory_percent': (memory_used / memory_total) * 100
                })
            
            # NVIDIA ML detailed info
            if self.nvml_initialized:
                try:
                    handle = nvml.nvmlDeviceGetHandleByIndex(0)
                    
                    # Temperature
                    temp = nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU)
                    metrics['temperature'] = temp
                    
                    # Utilization
                    util = nvml.nvmlDeviceGetUtilizationRates(handle)
                    metrics['utilization'] = util.gpu
                    
                    # Power usage
                    power = nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # Convert to watts
                    metrics['power_usage'] = power
                    
                except Exception as e:
                    self.logger.debug(f"NVML metrics error: {e}")
            
        except Exception as e:
            self.logger.error(f"Error getting GPU metrics: {e}")
        
        return metrics

    def optimize_model_for_gpu(self, model) -> Any:
        """Optimize model for RTX 3060"""
        try:
            if not self.gpu_available:
                return model
            
            # Move model to GPU
            model = model.to(self.get_optimal_device())
            
            # Enable mixed precision if supported
            if self.config.mixed_precision:
                try:
                    model = model.half()  # Convert to FP16
                    self.logger.debug("Model converted to FP16 for mixed precision")
                except Exception as e:
                    self.logger.warning(f"Mixed precision conversion failed: {e}")
            
            # Set model to evaluation mode for inference
            model.eval()
            
            self.logger.info("Model optimized for RTX 3060")
            return model
            
        except Exception as e:
            self.logger.error(f"Model optimization failed: {e}")
            return model

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get comprehensive performance statistics"""
        current_metrics = self.get_gpu_metrics()
        uptime = time.time() - self.performance_stats['optimization_start_time']
        
        return {
            'gpu_optimization': {
                'enabled': self.gpu_available,
                'device_count': self.gpu_device_count,
                'uptime_seconds': uptime,
                'memory_cleanups': self.performance_stats['memory_cleanups'],
                'performance_warnings': self.performance_stats['performance_warnings']
            },
            'current_metrics': current_metrics,
            'gpu_properties': self.gpu_properties.copy(),
            'config': {
                'target_vram_usage': self.config.target_vram_usage,
                'mixed_precision': self.config.mixed_precision,
                'auto_memory_cleanup': self.config.auto_memory_cleanup
            }
        }

    def shutdown(self):
        """Shutdown GPU optimizer"""
        try:
            self.logger.info("Shutting down GPU optimizer...")
            self.shutdown_requested = True
            self.monitoring_active = False
            
            # Wait for monitoring thread
            if self.monitoring_thread and self.monitoring_thread.is_alive():
                self.monitoring_thread.join(timeout=5.0)
            
            # Clear GPU cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            
            # Shutdown NVML
            if self.nvml_initialized:
                try:
                    nvml.nvmlShutdown()
                except:
                    pass
            
            self.logger.info("GPU optimizer shutdown complete")
            
        except Exception as e:
            self.logger.error(f"GPU optimizer shutdown error: {e}")


# Convenience functions
def create_gpu_optimizer(config: GPUOptimizationConfig = None) -> GPUOptimizer:
    """Create and initialize GPU optimizer"""
    optimizer = GPUOptimizer(config)
    optimizer.initialize()
    return optimizer


def get_rtx3060_config() -> GPUOptimizationConfig:
    """Get optimized configuration for RTX 3060 12GB"""
    return GPUOptimizationConfig(
        target_vram_usage=0.85,  # Use 85% of 12GB
        memory_growth=True,
        mixed_precision=True,
        enable_cudnn_benchmark=True,
        enable_tf32=True,
        monitoring_interval=30.0,
        temperature_warning=75.0,  # Conservative for 24/7 operation
        temperature_critical=80.0,
        auto_memory_cleanup=True,
        memory_cleanup_threshold=0.85  # Conservative cleanup
    )


# Example usage
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)
    
    # Test GPU optimization
    config = get_rtx3060_config()
    optimizer = create_gpu_optimizer(config)
    
    if optimizer.gpu_available:
        print("GPU Optimization Test")
        print("="*30)
        
        # Get metrics
        metrics = optimizer.get_gpu_metrics()
        print(f"GPU Available: {metrics['gpu_available']}")
        print(f"Memory Usage: {metrics['memory_percent']:.1f}%")
        print(f"Temperature: {metrics['temperature']}°C")
        print(f"Optimal Device: {optimizer.get_optimal_device()}")
        
        # Performance stats
        stats = optimizer.get_performance_stats()
        print(f"Monitoring Active: {optimizer.monitoring_active}")
        
        print("GPU optimization test completed")
    else:
        print("GPU not available for optimization")