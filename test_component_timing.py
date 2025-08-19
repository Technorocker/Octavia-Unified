"""Test individual AI supervisor components to identify bottlenecks."""

import asyncio
import time
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

async def test_ollama_direct():
    """Test direct Ollama connection."""
    print("Testing direct Ollama connection...")
    start_time = time.time()
    
    try:
        import aiohttp
        async with aiohttp.ClientSession() as session:
            payload = {
                "model": "mixtral:8x7b-instruct-v0.1-q4_0",
                "prompt": "Hello, respond with just 'Hi'",
                "stream": False
            }
            
            async with session.post("http://localhost:4000/api/generate", json=payload) as response:
                if response.status == 200:
                    result = await response.json()
                    elapsed = time.time() - start_time
                    print(f"[OK] Ollama responded in {elapsed:.2f}s")
                    return True
                else:
                    print(f"[ERROR] Ollama returned status {response.status}")
                    return False
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"[ERROR] Ollama connection failed after {elapsed:.2f}s: {e}")
        return False

async def test_supervisor_init():
    """Test supervisor initialization."""
    print("Testing supervisor initialization...")
    start_time = time.time()
    
    try:
        from src.core.supervisor import AISupervisor
        supervisor = AISupervisor()
        elapsed = time.time() - start_time
        print(f"[OK] Supervisor initialized in {elapsed:.2f}s")
        return supervisor
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"[ERROR] Supervisor init failed after {elapsed:.2f}s: {e}")
        return None

async def test_tools_init():
    """Test tools initialization."""
    print("Testing tools initialization...")
    start_time = time.time()
    
    try:
        from src.tools import ToolRegistry
        registry = ToolRegistry()
        tools = registry.get_all_tools()
        elapsed = time.time() - start_time
        print(f"[OK] Tools initialized in {elapsed:.2f}s - {len(tools)} tools loaded")
        return True
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"[ERROR] Tools init failed after {elapsed:.2f}s: {e}")
        return False

async def test_agents_init():
    """Test agents initialization."""
    print("Testing agents initialization...")
    start_time = time.time()
    
    try:
        from src.agents import AgentRegistry
        registry = AgentRegistry()
        agents = registry.get_all_agents()
        elapsed = time.time() - start_time
        print(f"[OK] Agents initialized in {elapsed:.2f}s - {len(agents)} agents loaded")
        return True
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"[ERROR] Agents init failed after {elapsed:.2f}s: {e}")
        return False

async def test_simple_workflow():
    """Test simple workflow without complex tools."""
    print("Testing simple workflow...")
    start_time = time.time()
    
    try:
        from src.core.supervisor import AISupervisor
        supervisor = AISupervisor()
        
        # Try a very simple command
        result = await supervisor.voice_optimized_run("hello", timeout=15.0)
        elapsed = time.time() - start_time
        print(f"[OK] Simple workflow completed in {elapsed:.2f}s")
        print(f"Result: {result.get('response', 'No response')}")
        return True
    except asyncio.TimeoutError:
        elapsed = time.time() - start_time
        print(f"[ERROR] Simple workflow timed out after {elapsed:.2f}s")
        return False
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"[ERROR] Simple workflow failed after {elapsed:.2f}s: {e}")
        return False

async def main():
    """Run all component timing tests."""
    print("=== AI Supervisor Component Timing Analysis ===\n")
    
    # Test each component individually
    await test_ollama_direct()
    print()
    
    await test_supervisor_init()
    print()
    
    await test_tools_init()
    print()
    
    await test_agents_init()
    print()
    
    await test_simple_workflow()
    print("\n=== Test Complete ===")

if __name__ == "__main__":
    asyncio.run(main())