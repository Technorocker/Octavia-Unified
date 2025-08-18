# Claude Configuration for OCTAVIA Project

## Persistent Instructions

**Project Name:** OCTAVIA Voice AI System  
**Primary Language:** Python 3.10+  
**Critical Requirements:**

1. 🚫 **Absolutely NO emojis** in any code, logs, or technical outputs
2. All code must be PEP 8 compliant
3. Prefer type hints for all function signatures
4. Use Google-style docstrings
5. Logging format: `YYYY-MM-DD HH:MM:SS,SSS - module - LEVEL - message`

## Code Style Preferences

```python
# Preferred logging format example
logger.info("Initializing audio pipeline")  # Simple, no emojis
logger.error("Failed to load model: %s", error)  # Use %s formatting

# Type hint example
def process_audio(
    audio_data: bytes,
    sample_rate: int = 16000
) -> tuple[np.ndarray, float]:
    """Process raw audio data.

    Args:
        audio_data: Raw bytes from audio stream
        sample_rate: Sampling rate in Hz

    Returns:
        Tuple containing (processed_audio, processing_time)
    """
```
