#!/usr/bin/env python3
"""Test the production system with AI Engine integration"""
import asyncio
import os
import logging

# Set environment variable
os.environ["OCTAVIA_SUPERVISOR_MODEL"] = "deepseek-coder-v2:16b-lite-instruct-q5_K_M"

async def test_production_integration():
    """Test production system with AI Engine"""
    print("Testing Production System with AI Engine Integration...")
    
    try:
        # Test AI Engine creation
        print("1. Testing AI Engine creation...")
        from src.services.ai.ai_engine import create_ai_engine
        
        ai_engine = await create_ai_engine()
        status = ai_engine.get_health_status()
        print(f"   AI Engine Status: {status['status']}")
        print(f"   Model: {status['config']['supervisor_model']}")
        
        # Test enhanced voice orchestrator creation
        print("\n2. Testing Enhanced Voice Orchestrator creation...")
        from src.services.voice.enhanced_voice_orchestrator import create_enhanced_voice_orchestrator
        
        orchestrator = create_enhanced_voice_orchestrator(ai_engine=ai_engine)
        print("   Enhanced Voice Orchestrator created successfully")
        
        # Test AI query processing
        print("\n3. Testing AI query processing...")
        if orchestrator.ai_engine:
            response = await orchestrator.ai_engine.process_query("Hello, test query")
            print(f"   Response time: {response.processing_time:.2f}s")
            print(f"   Content: {response.content[:50]}...")
        
        # Cleanup
        await ai_engine.shutdown()
        print("\n4. SUCCESS: Production integration test completed")
        
    except Exception as e:
        print(f"ERROR: Production integration test failed: {e}")
        import traceback
        print(traceback.format_exc())

if __name__ == "__main__":
    # Setup minimal logging to avoid spam
    logging.basicConfig(level=logging.WARNING)
    asyncio.run(test_production_integration())