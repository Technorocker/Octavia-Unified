#!/usr/bin/env python3
"""
Direct test of AI Supervisor without full workflow
Test individual components to isolate the timeout issue
"""

import asyncio
import sys
import os
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.core.supervisor import AISupervisor


async def test_direct_supervisor():
    """Test supervisor components directly"""
    print("=" * 60)
    print("DIRECT SUPERVISOR COMPONENT TEST")
    print("=" * 60)
    
    try:
        print("\n1. Creating AISupervisor...")
        supervisor = AISupervisor()
        print("   [OK] AISupervisor created")
        
        print("\n2. Testing basic Ollama connection...")
        # Test if we can access the model cache
        if hasattr(supervisor, '_model_cache'):
            print("   [OK] Model cache exists")
        
        print("\n3. Testing simple text generation...")
        start_time = time.time()
        
        # Try to use the supervisor's direct text generation
        try:
            # Access the supervisor's model client directly
            if hasattr(supervisor, '_model_cache') and 'supervisor' in supervisor._model_cache:
                client = supervisor._model_cache['supervisor']
                print("   [OK] Supervisor client found")
                
                # Simple direct generation test
                response = client.generate(
                    model="mixtral:latest",
                    prompt="Say 'Hello from Mixtral!'",
                    stream=False
                )
                
                generation_time = time.time() - start_time
                print(f"   [OK] Direct generation successful ({generation_time:.2f}s)")
                print(f"   Response: {response['response'][:100]}...")
                
            else:
                print("   [ERROR] No supervisor client found")
                
        except Exception as e:
            print(f"   [ERROR] Direct generation failed: {e}")
        
        print("\n4. Testing voice_optimized_run with simple prompt...")
        start_time = time.time()
        
        try:
            # Test with very short timeout to see where it hangs
            result = await asyncio.wait_for(
                supervisor.voice_optimized_run("test", timeout=10.0),
                timeout=15.0  # Slightly longer than supervisor timeout
            )
            
            processing_time = time.time() - start_time
            print(f"   [OK] voice_optimized_run successful ({processing_time:.2f}s)")
            print(f"   Result keys: {list(result.keys()) if isinstance(result, dict) else 'Not a dict'}")
            
        except asyncio.TimeoutError:
            processing_time = time.time() - start_time
            print(f"   [ERROR] voice_optimized_run timed out after {processing_time:.2f}s")
            
        except Exception as e:
            processing_time = time.time() - start_time
            print(f"   [ERROR] voice_optimized_run failed after {processing_time:.2f}s: {e}")
        
        print(f"\n5. Testing component initialization...")
        
        # Check if tools are the issue
        try:
            if not supervisor._tools_initialized:
                start_time = time.time()
                await supervisor._initialize_tools()
                init_time = time.time() - start_time
                print(f"   [OK] Tools initialized ({init_time:.2f}s)")
            else:
                print("   [OK] Tools already initialized")
        except Exception as e:
            print(f"   [ERROR] Tool initialization failed: {e}")
        
        # Check if agents are the issue
        try:
            if not supervisor._agents_initialized:
                start_time = time.time()
                await supervisor._initialize_agents()
                init_time = time.time() - start_time
                print(f"   [OK] Agents initialized ({init_time:.2f}s)")
            else:
                print("   [OK] Agents already initialized")
        except Exception as e:
            print(f"   [ERROR] Agent initialization failed: {e}")
        
        print(f"\n6. Final status:")
        print(f"   Tools initialized: {supervisor._tools_initialized}")
        print(f"   Agents initialized: {supervisor._agents_initialized}")
        
    except Exception as e:
        print(f"[ERROR] Test failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(test_direct_supervisor())