"""
Configuration Utilities for OCTAVIA System
Centralized configuration management with environment variable support
"""

import os
from typing import Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def get_confidence_threshold() -> float:
    """
    Get the centralized confidence threshold for wake word detection.
    
    Returns:
        float: Confidence threshold value (default: 0.3)
    """
    try:
        threshold = float(os.getenv("OCTAVIA_CONFIDENCE_THRESHOLD", "0.3"))
        # Ensure threshold is within valid range
        if not (0.0 <= threshold <= 1.0):
            threshold = 0.3
        return threshold
    except (ValueError, TypeError):
        return 0.3

def get_wake_words() -> list:
    """
    Get the centralized wake words list.
    
    Returns:
        list: List of wake words (default: ["octavia"])
    """
    wake_words_str = os.getenv("OCTAVIA_WAKE_WORDS", "octavia")
    return [word.strip().lower() for word in wake_words_str.split(",") if word.strip()]

def get_supervisor_model() -> str:
    """
    Get the supervisor model name.
    
    Returns:
        str: Model name for supervisor
    """
    return os.getenv("OCTAVIA_SUPERVISOR_MODEL", "deepseek-coder-v2:16b-lite-instruct-q5_K_M")

def get_worker_model() -> str:
    """
    Get the worker model name.
    
    Returns:
        str: Model name for workers
    """
    return os.getenv("OCTAVIA_WORKER_MODEL", "deepseek-coder-v2:16b-lite-instruct-q5_K_M")

def get_mongodb_uri() -> str:
    """
    Get MongoDB connection URI.
    
    Returns:
        str: MongoDB URI
    """
    return os.getenv("OCTAVIA_MONGODB_URI", os.getenv("MONGODB_URI", "mongodb://localhost:27017/"))

def get_qdrant_config() -> dict:
    """
    Get Qdrant configuration.
    
    Returns:
        dict: Qdrant configuration
    """
    return {
        "host": os.getenv("OCTAVIA_QDRANT_HOST", "localhost"),
        "port": int(os.getenv("OCTAVIA_QDRANT_PORT", "6333")),
        "url": os.getenv("QDRANT_URL", f"http://{os.getenv('OCTAVIA_QDRANT_HOST', 'localhost')}:{os.getenv('OCTAVIA_QDRANT_PORT', '6333')}")
    }

def get_embedding_config() -> dict:
    """
    Get embedding configuration.
    
    Returns:
        dict: Embedding configuration
    """
    return {
        "provider": os.getenv("OCTAVIA_EMBEDDING_PROVIDER", "ollama"),
        "model": os.getenv("OCTAVIA_EMBEDDING_MODEL", "nomic-embed-text")
    }

def get_memory_config() -> dict:
    """
    Get memory configuration.
    
    Returns:
        dict: Memory configuration
    """
    return {
        "recent_limit": int(os.getenv("OCTAVIA_MEMORY_RECENT_LIMIT", "20")),
        "context_tokens": int(os.getenv("OCTAVIA_MEMORY_CONTEXT_TOKENS", "4000"))
    }

def get_home_assistant_config() -> dict:
    """
    Get Home Assistant configuration.
    
    Returns:
        dict: Home Assistant configuration
    """
    return {
        "url": os.getenv("HOME_ASSISTANT_URL", "http://localhost:8123"),
        "token": os.getenv("HOME_ASSISTANT_TOKEN", "")
    }

def get_plex_config() -> dict:
    """
    Get Plex configuration.
    
    Returns:
        dict: Plex configuration
    """
    return {
        "url": os.getenv("PLEX_SERVER_URL", "http://localhost:32400"),
        "token": os.getenv("PLEX_TOKEN", "")
    }