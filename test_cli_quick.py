#!/usr/bin/env python3
"""Quick test of the CLI system without full initialization"""
import asyncio
import logging
import time

# Setup basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

async def test_cli_startup():
    """Test just the CLI startup and supervisor initialization"""
    print("Testing CLI startup performance...")
    
    try:
        from src.core.supervisor import AISupervisor
        from rich.console import Console
        
        console = Console()
        
        print("1. Creating supervisor...")
        start_time = time.time()
        supervisor = AISupervisor()
        creation_time = time.time() - start_time
        print(f"   Supervisor created in {creation_time:.2f}s")
        
        print("2. Testing model preloader...")
        preload_start = time.time()
        await supervisor.model_preloader.initialize_production_system()
        preload_time = time.time() - preload_start
        print(f"   Model preloading completed in {preload_time:.2f}s")
        
        # Get status
        status = supervisor.model_preloader.get_preload_status()
        print(f"   Tesla P40: {status['tesla_p40_models']}")
        print(f"   RTX 3060: {status['rtx_3060_models']}")
        print(f"   System ready: {status['system_ready']}")
        
        print("3. Testing basic supervisor response...")
        from langchain_core.messages import HumanMessage
        
        test_state = {
            "messages": [HumanMessage(content="Hello")],
            "context": {},
            "user_preferences": {},
            "routing_history": [],
        }
        
        response_start = time.time()
        supervisor_agent = supervisor.legacy_registry.get_agent("supervisor")
        if supervisor_agent:
            result = supervisor_agent["function"](test_state)
            response_time = time.time() - response_start
            print(f"   Direct supervisor response in {response_time:.2f}s")
            
            if "messages" in result:
                last_msg = result["messages"][-1]
                content = getattr(last_msg, "content", str(last_msg))
                print(f"   Response: {content[:100]}...")
        else:
            print("   ERROR: Supervisor agent not found")
            
        total_time = time.time() - start_time
        print(f"\nTotal test time: {total_time:.2f}s")
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        print(traceback.format_exc())

def main():
    """Main entry point"""
    asyncio.run(test_cli_startup())

if __name__ == "__main__":
    main()