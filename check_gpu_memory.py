#!/usr/bin/env python3
"""Check Tesla P40 memory usage and loaded models"""
import subprocess
import json
from ollama import Client

def check_gpu_memory():
    """Check GPU memory usage"""
    print("=== Tesla P40 GPU Memory Check ===")
    
    try:
        # Check nvidia-smi output
        result = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total,utilization.gpu', '--format=csv,noheader'], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            for i, line in enumerate(lines):
                parts = line.split(', ')
                if len(parts) >= 5:
                    print(f"GPU {i}: {parts[1]} - Memory: {parts[2]}/{parts[3]} - Utilization: {parts[4]}")
        else:
            print("nvidia-smi not available")
    except Exception as e:
        print(f"Could not check GPU memory: {e}")
    
    print("\n=== Tesla P40 Ollama Status ===")
    
    try:
        # Check what's running on Tesla P40
        tesla_client = Client(host='http://localhost:4000')
        
        # List models
        models = tesla_client.list()
        print(f"Available models: {len(models.get('models', []))}")
        
        # Try to get running processes (if API supports it)
        try:
            ps_result = tesla_client.ps()  # List running models
            if ps_result:
                print("Currently loaded models:")
                for model in ps_result.get('models', []):
                    print(f"  - {model}")
            else:
                print("No models currently loaded in memory")
        except Exception:
            print("Cannot check running models (API may not support ps)")
            
        # Test response with timing details
        print("\n=== Performance Test ===")
        import time
        start_time = time.time()
        
        response = tesla_client.generate(
            model="mixtral:latest",
            prompt="Hi",
            stream=False,
            options={
                "num_predict": 5,
                "temperature": 0.1,
                "keep_alive": -1
            }
        )
        
        end_time = time.time()
        print(f"Response time: {end_time - start_time:.2f}s")
        print(f"Response: {response['response'][:50]}...")
        
    except Exception as e:
        print(f"Tesla P40 check failed: {e}")

if __name__ == "__main__":
    check_gpu_memory()