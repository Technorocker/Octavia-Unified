# OCTAVIA Codebase Cleanup Analysis

## Current Architecture Status

### ✅ ACTIVE SYSTEMS (Keep)

#### Main Voice System
- **`octavia_main.py`** - Main entry point, uses `unified_voice_system`
- **`src/services/voice/unified_voice_system.py`** - Current active voice system

#### Enhanced Modular Services (Our Recent Work)
- **`src/services/voice/voice_pipeline_orchestrator.py`** - Enhanced orchestrator
- **`src/services/voice/wakeword_integration.py`** - Enhanced wake word with TV filtering
- **`src/services/voice/stt_integration.py`** - Enhanced STT integration  
- **`src/services/voice/tts_integration.py`** - Enhanced TTS integration
- **`src/services/voice/audio_infrastructure.py`** - Unified audio coordination

#### Enhanced Algorithms (Our Recent Work)
- **`enhanced_confidence_scoring.py`** - Multi-dimensional confidence analysis
- **`kinect_beamformer_prototype.py`** - Kinect beamforming implementation
- **`room_optimized_beamforming.py`** - Room-specific beamforming config
- **`visual_beamforming_test.py`** - Real-time visual beamforming test ✨

#### Core Framework
- **`src/core/supervisor.py`** - AI supervisor
- **`src/tools/`** - Tool framework (appears active)
- **`src/agents/`** - Agent framework (appears active)

### 🔧 gRPC FEATURES (Need Investigation)
- **`src/services/voice/grpc_internal.py`** - Internal gRPC communication
- **`src/services/voice/internal_comms.proto`** - Protocol definitions
- **`src/services/voice/hybrid_interface.py`** - Hybrid interface (may use gRPC)

**Status**: Need to check if these are being used by unified_voice_system or if they're for future use

### ❌ LIKELY LEGACY (Can Clean Up)

#### Old Voice Components (Replaced by Enhanced Versions)
- **`src/services/voice/wake_word_listener.py`** - Replaced by `wakeword_integration.py`
- **`src/services/voice/stt_engine.py`** - Likely replaced by `stt_integration.py`
- **`src/services/voice/tts_engine.py`** - Likely replaced by `tts_integration.py`

#### Test/Research Files (Can Archive)
- **`test_simple_wakeword.py`** - Simple wake word test
- **`test_stt_system.py`** - STT testing
- **`test_tts_simple.py`** - TTS testing
- **`test_vosk_recognition.py`** - VOSK testing
- **`test_websocket_connection.py`** - WebSocket testing
- **`kinect_beamforming_research.py`** - Research (superseded by prototype)
- **`kinect_beamforming_integration.py`** - Old integration attempt

#### Generated Audio Files (Can Clean)
- **`test_*.wav`** - Various test audio files
- **`debug_*.wav`** - Debug audio files

#### Old Systems (Need Verification)
- **`simple_voice_system.py`** - Simplified system (may be used for testing)
- **`octavia_cli.py`** - CLI interface (check if still used)
- **`octavia_production_system.py`** - Production system (may be deprecated)

#### Enhanced Test Files (Our Recent Work - Keep but Organize)
- **`test_enhanced_voice_system.py`** - Comprehensive enhanced testing ✅
- **`test_final_enhanced_integration.py`** - End-to-end integration testing ✅
- **`test_audio_infrastructure_integration.py`** - Audio infrastructure testing ✅

## Key Questions to Answer

### 1. unified_voice_system vs voice_pipeline_orchestrator
- **Question**: Is `unified_voice_system` using our new enhanced components?
- **Action**: Check imports and see if it uses `wakeword_integration.py` etc.
- **Decision**: Determine if we should update `unified_voice_system` to use our enhanced modules

### 2. gRPC Features
- **Question**: Are the gRPC features (`grpc_internal.py`, `internal_comms.proto`) being used?
- **Action**: Check if `unified_voice_system` or `hybrid_interface` uses them
- **Decision**: Keep if active, document if planned for future, remove if abandoned

### 3. CLI vs Main Entry Points
- **Question**: Is `octavia_cli.py` still the intended CLI or is `octavia_main.py` the primary?
- **Action**: Check usage and documentation
- **Decision**: Consolidate to one primary entry point

## Recommended Cleanup Actions

### Phase 1: Investigation ✋
1. ✅ **Check what unified_voice_system imports** - Does it use our enhanced modules?
2. 🔍 **Verify gRPC usage** - Are gRPC features active or planned?
3. 🔍 **Check CLI usage** - Which entry points are current?

### Phase 2: Safe Cleanup 🧹
1. **Create `archive/` folder** for old test files
2. **Move legacy test files** to archive (keep for reference)
3. **Remove generated audio files** (can be regenerated)
4. **Clean up old research files** (superseded by implementations)

### Phase 3: Integration 🔗
1. **Update unified_voice_system** to use our enhanced modules if not already
2. **Integrate gRPC features** if they're meant to be active
3. **Consolidate entry points** to avoid confusion

### Phase 4: Documentation 📚
1. **Update README** with current architecture
2. **Document gRPC features** if they're active
3. **Create development guide** for the cleaned codebase

## Files to Keep vs Archive vs Delete

### ✅ KEEP (Active/Enhanced)
```
octavia_main.py                     # Main entry point
enhanced_confidence_scoring.py      # Our enhancement
visual_beamforming_test.py          # Our new tool
room_optimized_beamforming.py       # Our room config
kinect_beamformer_prototype.py      # Our beamforming
src/services/voice/
├── unified_voice_system.py         # Current main system
├── voice_pipeline_orchestrator.py  # Our enhanced orchestrator
├── wakeword_integration.py         # Our enhanced wake word
├── stt_integration.py              # Our enhanced STT
├── tts_integration.py              # Our enhanced TTS
├── audio_infrastructure.py         # Our unified audio
└── error_handling.py               # Error handling
test_enhanced_voice_system.py       # Our comprehensive tests
test_final_enhanced_integration.py  # Our integration tests
```

### 📁 ARCHIVE (Move to archive/)
```
test_simple_wakeword.py
test_stt_system.py
test_tts_simple.py
test_vosk_recognition.py
kinect_beamforming_research.py
kinect_beamforming_integration.py
simple_voice_system.py              # Unless still used
```

### 🗑️ DELETE (Generated/Temporary)
```
test_*.wav                          # Generated audio files
debug_*.wav                         # Debug audio files
octavia_errors.log                  # Old error logs (unless current)
```

### ❓ INVESTIGATE FIRST
```
src/services/voice/
├── grpc_internal.py                # Check if used
├── internal_comms.proto            # Check if used
├── hybrid_interface.py             # Check if used
├── wake_word_listener.py           # Likely replaceable
├── stt_engine.py                   # Likely replaceable
└── tts_engine.py                   # Likely replaceable
octavia_cli.py                      # Check if current
octavia_production_system.py        # Check if current
```

## Next Steps

1. **First, let's run the visual beamforming test!** 🎯
2. **Investigate what unified_voice_system actually uses**
3. **Check gRPC feature usage**
4. **Plan the integration strategy**
5. **Execute the cleanup in phases**

The goal is to end up with a clean, organized codebase where:
- ✅ Our enhanced features are integrated into the main system
- ✅ Legacy files are archived but not lost
- ✅ The architecture is clear and documented
- ✅ gRPC features are either active or clearly marked as future work