#!/usr/bin/env python3
"""Test supervisor directly without CLI overhead"""
import asyncio
import time
from ollama import Client

async def test_direct_supervisor():
    """Test the supervisor model directly via Ollama"""
    print("Testing direct supervisor model access...")
    
    try:
        # Connect directly to Tesla P40
        tesla_client = Client(host='http://localhost:4000')
        
        print("Testing direct Tesla P40 mixtral response...")
        start_time = time.time()
        
        response = tesla_client.generate(
            model="mixtral:latest",
            prompt="Hello, what time is it?",
            stream=False
        )
        
        response_time = time.time() - start_time
        print(f"Direct response time: {response_time:.2f}s")
        print(f"Response: {response['response'][:100]}...")
        
        if response_time < 5.0:
            print("SUCCESS: Model is hot and responding quickly!")
        else:
            print("WARNING: Model might not be properly preloaded")
            
    except Exception as e:
        print(f"ERROR: {e}")

def main():
    """Main entry point"""
    asyncio.run(test_direct_supervisor())

if __name__ == "__main__":
    main()