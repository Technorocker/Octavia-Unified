# OCTAVIA Enterprise Voice AI System

## Complete Integration - Phases 1-5

A production-ready, enterprise-grade voice AI system combining all phases into a unified 24/7 operation platform.

## Quick Start

### Option 1: Complete System Test

```bash
# Run comprehensive system validation
python test_complete_system.py
```

### Option 2: Production System

```bash
# Start full production system
python octavia_production_system.py
```

### Option 3: Quick Start

```bash
# Simple launcher
python start_octavia.py
```

## 📋 System Architecture

### Phase 1-3: Core Voice AI Components

- **Enhanced STT Engine** with comprehensive @lru_cache optimization
- **Wake Word + STT Integration** using your proven patterns
- **Voice Pipeline Orchestrator** for complete workflow management
- **Unified Audio Infrastructure** with Kinect device prioritization

### Phase 4: Professional Frontend Interface

- **Real-time Dashboard** on port 4008 (http://localhost:4008)
- **WebSocket API** on port 4007 for live updates
- **System Information** (CPU-Z style) for hardware monitoring
- **Configuration Management** with settings persistence
- **Jinja2 Templates** for clean, organized frontend

### Phase 5: Production Integration & Optimization

- **Enterprise Error Recovery** with automatic component restart
- **RTX 3060 GPU Optimization** for maximum performance
- **24/7 Health Monitoring** with circuit breakers
- **Resource Management** with automatic cleanup
- **Comprehensive Logging** for production debugging

## 🎯 System Features

### Voice AI Capabilities

- **Wake Words**: "octavia", "hey octavia", "computer"
- **Real-time STT**: Whisper large-v3-turbo with caching
- **AI Integration**: Your existing AISupervisor
- **Audio Processing**: Kinect microphone array optimized

### Enterprise Features

- **Error Recovery**: Automatic component restart and recovery
- **GPU Acceleration**: RTX 3060 12GB optimization
- **Health Monitoring**: Real-time system health tracking
- **Circuit Breakers**: Prevent cascade failures
- **Performance Metrics**: Comprehensive statistics tracking

### Dashboard Features

- **Real-time Audio Visualization**: Volume, spectrum, VAD confidence
- **Pipeline Status**: Live state machine monitoring
- **System Information**: CPU, memory, GPU, storage monitoring
- **Configuration**: Live settings management
- **Logs**: Real-time system logs with filtering

## 🛠️ Hardware Optimization

### Kinect Audio

- **Device Priority**: Kinect microphone array preferred
- **Sample Rate**: 16kHz optimized for voice
- **Chunk Size**: 30ms frames for low latency
- **Channel Processing**: 4-channel array with beamforming

### RTX 3060 12GB

- **Memory Management**: 85% VRAM utilization (10.2GB)
- **Mixed Precision**: FP16 for performance
- **TensorFloat-32**: RTX 30 series optimization
- **Memory Cleanup**: Automatic cache management

## Monitoring & Health

### System Health

- **Component States**: Healthy, Degraded, Failing, Failed
- **Error Tracking**: Comprehensive error history
- **Recovery Stats**: Success/failure rates
- **Uptime Monitoring**: 24/7 operation tracking

### Performance Metrics

- **Audio Processing**: Frame rates, buffer status
- **STT Performance**: Real-time factors, cache hits
- **GPU Utilization**: Memory usage, temperature
- **System Resources**: CPU, memory, disk usage

## 🔧 Configuration

### Audio Settings

```python
audio_sample_rate: 16000      # Optimal for voice
audio_channels: 1             # Mono processing
audio_chunk_size: 480         # 30ms frames
audio_buffer_duration: 10.0   # 10 second buffer
```

### Wake Word Settings

```python
wake_words: ["octavia", "hey octavia", "computer"]
wake_word_confidence: 0.75    # 75% confidence threshold
wake_word_timeout: 5.0        # 5 second timeout
```

### STT Settings

```python
stt_model: "large-v3-turbo"   # Whisper model
max_recording_duration: 15.0  # 15 second max
silence_timeout: 2.0          # 2 second silence
cache_enabled: True           # Enable caching
vad_enabled: True             # Voice activity detection
```

## 🌐 Dashboard URLs

- **Main Dashboard**: http://localhost:4008/
- **Settings Page**: http://localhost:4008/settings
- **System Info**: http://localhost:4008/sysinfo
- **WebSocket API**: ws://localhost:4007

## 📁 File Structure

```
O:\Octavia\
├── octavia_production_system.py          # Main production system
├── test_complete_system.py               # Comprehensive tests
├── start_octavia.py                      # Quick launcher
├── src/
│   ├── services/voice/                   # Voice AI components
│   │   ├── audio_infrastructure.py       # Kinect audio management
│   │   ├── wake_word_listener.py         # Your proven wake word code
│   │   ├── wake_word_stt_service.py      # Unified STT integration
│   │   ├── enhanced_stt_engine.py        # Enhanced STT with caching
│   │   └── enhanced_voice_orchestrator.py # Main coordinator (enhanced)
│   ├── services/performance/             # Performance optimization
│   │   └── gpu_optimizer.py              # RTX 3060 optimization
│   ├── services/reliability/             # Enterprise reliability
│   │   └── error_recovery.py             # Error handling system
│   └── frontend/                         # Professional dashboard
│       ├── voice_dashboard.py            # Main dashboard server
│       ├── templates/                    # Jinja2 templates
│       │   ├── base.html                 # Base template
│       │   ├── dashboard.html            # Main dashboard
│       │   ├── settings.html             # Configuration
│       │   └── sysinfo.html              # System information
│       └── static/                       # CSS, JS assets
│           ├── css/dashboard.css         # Dashboard styles
│           └── js/dashboard-core.js      # Dashboard functionality
```

## 🧪 Testing

### System Validation

```bash
# Run all tests
python test_complete_system.py

# Test individual components
python test_stt_system.py
python test_dashboard.py
python test_wake_word_stt_integration.py
```

### Expected Results

- System initialization
- Kinect audio detection
- Voice pipeline ready
- Dashboard accessible
- GPU optimization (if available)
- Error recovery active
- Health monitoring running

## 🚨 Troubleshooting

### Common Issues

**Audio Device Not Found**

- Ensure Kinect is connected and drivers installed
- Check Windows audio devices
- Run test script to see available devices

**GPU Not Detected**

- Install NVIDIA drivers
- Install PyTorch with CUDA support
- System will fall back to CPU if needed

**Dashboard Not Accessible**

- Check if ports 4007/4008 are available
- Disable firewall temporarily for testing
- Check system logs for errors

**Wake Word Not Responding**

- Verify VOSK model is downloaded
- Check audio levels in dashboard
- Ensure microphone permissions

## 📈 Performance Optimization

### For Best Results

1. **Use Kinect microphone array** for optimal wake word detection
2. **Enable GPU acceleration** for fastest STT processing
3. **Adjust confidence thresholds** based on environment noise
4. **Monitor system health** through dashboard
5. **Enable caching** for repeated phrases

### Production Deployment

1. **Run as Windows service** for 24/7 operation
2. **Set up log rotation** for long-term operation
3. **Monitor system resources** through dashboard
4. **Configure automatic startup** after system reboot
5. **Set up backup/recovery** procedures

## Ready for Production

The system is now enterprise-ready with:

- **24/7 Operation**: Automatic recovery and health monitoring
- **High Performance**: RTX 3060 optimization and caching
- **Professional Interface**: Real-time dashboard and monitoring
- **Enterprise Reliability**: Error recovery and circuit breakers
- **Your Proven Patterns**: Built on your tested audio infrastructure

**Say "octavia" or "hey octavia" to start using the voice AI system!**
