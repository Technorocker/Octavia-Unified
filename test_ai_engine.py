#!/usr/bin/env python3
"""Test the new AI Engine"""
import asyncio
import os

# Set environment variable for testing
os.environ["OCTAVIA_SUPERVISOR_MODEL"] = "deepseek-coder-v2:16b-lite-instruct-q5_K_M"

async def test_ai_engine():
    """Test AI Engine functionality"""
    print("Testing OCTAVIA AI Engine...")
    
    try:
        from src.services.ai.ai_engine import create_ai_engine
        
        # Create and initialize AI Engine
        print("1. Creating AI Engine...")
        engine = await create_ai_engine()
        
        # Check health status
        print("2. Checking health status...")
        health = engine.get_health_status()
        print(f"   Status: {health['status']}")
        print(f"   Model: {health['config']['supervisor_model']}")
        
        # Test queries
        print("3. Testing queries...")
        
        queries = [
            "Hello, how are you?",
            "What is 2+2?",
            "Explain AI briefly"
        ]
        
        for i, query in enumerate(queries, 1):
            print(f"\n   Query {i}: {query}")
            response = await engine.process_query(query)
            
            print(f"   Response time: {response.processing_time:.2f}s")
            print(f"   Content: {response.content[:80]}...")
            print(f"   Hot model: {'YES' if response.metadata.get('is_hot') else 'NO'}")
        
        # Show final stats
        print("\n4. Performance Statistics:")
        stats = engine.performance_stats
        print(f"   Total requests: {stats['total_requests']}")
        print(f"   Average response time: {stats['avg_response_time']:.2f}s")
        print(f"   Hot model hits: {stats['hot_model_hits']}")
        print(f"   Cold model hits: {stats['cold_model_hits']}")
        
        # Shutdown
        await engine.shutdown()
        print("\nSUCCESS: AI Engine test completed successfully!")
        
    except Exception as e:
        print(f"ERROR: AI Engine test failed: {e}")
        import traceback
        print(traceback.format_exc())

if __name__ == "__main__":
    asyncio.run(test_ai_engine())