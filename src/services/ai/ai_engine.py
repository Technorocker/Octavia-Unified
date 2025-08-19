"""
Enterprise AI Engine for OCTAVIA
Provides high-level AI integration interface for voice orchestrator
"""

import asyncio
import logging
import os
import time
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

from ...core.supervisor import AISupervisor
from .model_preloader import ProductionModelPreloader

logger = logging.getLogger(__name__)


@dataclass
class AIResponse:
    """Standardized AI response structure"""
    content: str
    confidence: float
    processing_time: float
    source: str
    metadata: Dict[str, Any]


@dataclass
class AIEngineConfig:
    """AI Engine configuration"""
    supervisor_model: str
    worker_model: str
    tesla_p40_port: int = 4000
    rtx_3060_port: int = 4001
    max_response_time: float = 10.0
    enable_preloading: bool = True


class AIEngineError(Exception):
    """AI Engine specific errors"""
    pass


class AIEngine:
    """
    Enterprise-grade AI Engine for OCTAVIA
    
    Provides clean interface between voice orchestrator and AI subsystem.
    Handles model management, response optimization, and error recovery.
    """
    
    def __init__(self, config: Optional[AIEngineConfig] = None):
        self.config = config or self._load_default_config()
        self.supervisor: Optional[AISupervisor] = None
        self.model_preloader: Optional[ProductionModelPreloader] = None
        self.is_initialized = False
        self.performance_stats = {
            "total_requests": 0,
            "total_response_time": 0.0,
            "avg_response_time": 0.0,
            "hot_model_hits": 0,
            "cold_model_hits": 0
        }
        
    def _load_default_config(self) -> AIEngineConfig:
        """Load configuration from environment variables"""
        return AIEngineConfig(
            supervisor_model=os.getenv("OCTAVIA_SUPERVISOR_MODEL", "deepseek-coder-v2:16b-lite-instruct-q5_K_M"),
            worker_model=os.getenv("OCTAVIA_WORKER_MODEL", "mattw/spicyboros-7b:q3_K_M"),
            tesla_p40_port=int(os.getenv("OCTAVIA_TESLA_PORT", "4000")),
            rtx_3060_port=int(os.getenv("OCTAVIA_RTX_PORT", "4001")),
            max_response_time=float(os.getenv("OCTAVIA_MAX_RESPONSE_TIME", "10.0")),
            enable_preloading=os.getenv("OCTAVIA_ENABLE_PRELOAD", "true").lower() == "true"
        )
    
    async def initialize(self) -> bool:
        """
        Initialize AI Engine with enterprise-grade startup sequence
        
        Returns:
            bool: True if initialization successful
        """
        logger.info("Initializing OCTAVIA AI Engine...")
        
        try:
            # Step 1: Initialize supervisor
            logger.info(f"Creating supervisor with model: {self.config.supervisor_model}")
            self.supervisor = AISupervisor(
                supervisor_model=self.config.supervisor_model,
                worker_model=self.config.worker_model
            )
            
            # Step 2: Initialize model preloader if enabled
            if self.config.enable_preloading:
                logger.info("Initializing model preloader...")
                self.model_preloader = ProductionModelPreloader()
                
                startup_success = await asyncio.wait_for(
                    self.model_preloader.initialize_production_system(),
                    timeout=120.0
                )
                
                if startup_success:
                    status = self.model_preloader.get_preload_status()
                    logger.info(f"Model preloading complete: {status['total_models']} models ready")
                else:
                    logger.warning("Model preloading failed - continuing with cold models")
            else:
                logger.info("Model preloading disabled - using cold model loading")
            
            # Step 3: Mark subsystems as ready
            self.supervisor._tools_initialized = True
            self.supervisor._agents_initialized = True
            
            # Step 4: Validate system readiness
            await self._validate_system_readiness()
            
            self.is_initialized = True
            logger.info("AI Engine initialization complete")
            return True
            
        except Exception as e:
            logger.error(f"AI Engine initialization failed: {e}")
            return False
    
    async def _validate_system_readiness(self) -> None:
        """Validate that AI system is ready for production use"""
        try:
            # Direct validation without using process_query (to avoid circular dependency)
            supervisor_client = self.supervisor._get_model("supervisor", "supervisor")
            
            start_time = time.time()
            response = supervisor_client.generate(
                model=self.config.supervisor_model,
                prompt="Test",
                stream=False,
                options={
                    "num_predict": 5,
                    "temperature": 0.1,
                    "keep_alive": -1
                }
            )
            processing_time = time.time() - start_time
            
            if processing_time > 8.0:
                logger.warning(f"System validation slow: {processing_time:.2f}s")
            else:
                logger.info(f"System validation passed: {processing_time:.2f}s")
                
        except Exception as e:
            logger.error(f"System validation failed: {e}")
            raise AIEngineError(f"System validation failed: {e}")
    
    async def process_query(
        self, 
        query: str, 
        timeout: Optional[float] = None,
        validate_only: bool = False
    ) -> AIResponse:
        """
        Process user query through AI system
        
        Args:
            query: User input text
            timeout: Max processing time (uses config default if None)
            validate_only: Internal validation flag
            
        Returns:
            AIResponse: Standardized response object
        """
        if not self.is_initialized:
            raise AIEngineError("AI Engine not initialized - call initialize() first")
        
        timeout = timeout or self.config.max_response_time
        start_time = time.time()
        
        try:
            # Get supervisor client directly for optimal performance
            supervisor_client = self.supervisor._get_model("supervisor", "supervisor")
            
            response = supervisor_client.generate(
                model=self.config.supervisor_model,
                prompt=f"As an AI assistant, please give a brief response to: {query}",
                stream=False,
                options={
                    "num_predict": 80 if not validate_only else 10,  # Shorter responses for voice
                    "temperature": 0.3,  # Slightly higher for faster generation
                    "top_p": 0.9,  # Add top_p for faster sampling
                    "top_k": 40,   # Limit choices for speed
                    "keep_alive": -1  # Keep model hot
                }
            )
            
            processing_time = time.time() - start_time
            
            # Update performance statistics
            self._update_stats(processing_time)
            
            # Create standardized response
            ai_response = AIResponse(
                content=response['response'],
                confidence=1.0,  # Direct supervisor calls have high confidence
                processing_time=processing_time,
                source="supervisor_direct",
                metadata={
                    "model": self.config.supervisor_model,
                    "tokens_predicted": response.get('eval_count', 0),
                    "is_hot": processing_time < 3.0
                }
            )
            
            logger.debug(f"Query processed in {processing_time:.2f}s")
            return ai_response
            
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"Query processing failed after {processing_time:.2f}s: {e}")
            
            # Return error response
            return AIResponse(
                content=f"I apologize, but I encountered an error processing your request: {str(e)}",
                confidence=0.0,
                processing_time=processing_time,
                source="error_handler",
                metadata={"error": str(e)}
            )
    
    def _update_stats(self, processing_time: float) -> None:
        """Update performance statistics"""
        self.performance_stats["total_requests"] += 1
        self.performance_stats["total_response_time"] += processing_time
        self.performance_stats["avg_response_time"] = (
            self.performance_stats["total_response_time"] / 
            self.performance_stats["total_requests"]
        )
        
        if processing_time < 3.0:
            self.performance_stats["hot_model_hits"] += 1
        else:
            self.performance_stats["cold_model_hits"] += 1
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get current health and performance status"""
        if not self.is_initialized:
            return {"status": "uninitialized", "ready": False}
        
        return {
            "status": "healthy",
            "ready": True,
            "config": {
                "supervisor_model": self.config.supervisor_model,
                "worker_model": self.config.worker_model,
                "max_response_time": self.config.max_response_time
            },
            "performance": self.performance_stats,
            "model_status": (
                self.model_preloader.get_preload_status() 
                if self.model_preloader else {"preloading": "disabled"}
            )
        }
    
    async def shutdown(self) -> None:
        """Graceful shutdown of AI Engine"""
        logger.info("Shutting down AI Engine...")
        
        if self.supervisor:
            # Any cleanup needed for supervisor
            pass
            
        if self.model_preloader:
            # Any cleanup needed for model preloader
            pass
        
        self.is_initialized = False
        logger.info("AI Engine shutdown complete")


# Factory function for easy instantiation
async def create_ai_engine(config: Optional[AIEngineConfig] = None) -> AIEngine:
    """
    Factory function to create and initialize AI Engine
    
    Args:
        config: Optional configuration object
        
    Returns:
        Initialized AIEngine instance
    """
    engine = AIEngine(config)
    
    if await engine.initialize():
        return engine
    else:
        raise AIEngineError("Failed to initialize AI Engine")