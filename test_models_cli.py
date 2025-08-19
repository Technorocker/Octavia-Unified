#!/usr/bin/env python3
"""
Simple test CLI to verify model preloading without complex dependencies
"""
import asyncio
import logging
from ollama import Client

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

async def test_model_connections():
    """Test Ollama connections and model loading"""
    print("Testing OCTAVIA Model Connections...")
    
    # Test multi-GPU setup
    try:
        print("\n=== Testing Multi-GPU Setup ===")
        
        # Test Tesla P40 (Port 4000)
        try:
            tesla_client = Client(host='http://localhost:4000')
            tesla_models = tesla_client.list()
            print(f"Tesla P40 (Port 4000): Connected")
            
            tesla_model_names = []
            for m in tesla_models.get('models', []):
                # Handle Ollama model object format (same fix as model preloader)
                if hasattr(m, 'model'):
                    model_name = m.model  # Direct attribute access
                elif isinstance(m, dict):
                    model_name = m.get('name') or m.get('model')
                else:
                    # Fallback: extract from string representation
                    model_str = str(m)
                    if 'model=' in model_str:
                        model_name = model_str.split('model=')[1].split("'")[1]
                    else:
                        model_name = model_str
                
                if model_name:
                    tesla_model_names.append(model_name)
            
            print(f"   Models available: {tesla_model_names}")
            
            # Test supervisor model
            if 'mixtral:latest' in tesla_model_names:
                print(f"   Testing mixtral:latest...")
                response = tesla_client.generate(model='mixtral:latest', prompt='Hello', stream=False)
                print(f"   Mixtral responding properly")
            
        except Exception as e:
            print(f"Tesla P40 (Port 4000): {e}")
        
        # Test RTX 3060 (Port 4001)
        try:
            rtx_client = Client(host='http://localhost:4001')
            rtx_models = rtx_client.list()
            print(f"RTX 3060 (Port 4001): Connected")
            
            rtx_model_names = []
            for m in rtx_models.get('models', []):
                # Handle Ollama model object format (same fix as model preloader)
                if hasattr(m, 'model'):
                    model_name = m.model  # Direct attribute access
                elif isinstance(m, dict):
                    model_name = m.get('name') or m.get('model')
                else:
                    # Fallback: extract from string representation
                    model_str = str(m)
                    if 'model=' in model_str:
                        model_name = model_str.split('model=')[1].split("'")[1]
                    else:
                        model_name = model_str
                
                if model_name:
                    rtx_model_names.append(model_name)
            
            print(f"   Models available: {rtx_model_names}")
            
            # Test worker model
            if 'mattw/spicyboros-7b:q3_K_M' in rtx_model_names:
                print(f"   Testing spicyboros worker model...")
                response = rtx_client.generate(model='mattw/spicyboros-7b:q3_K_M', prompt='Hello', stream=False)
                print(f"   OK: SpicyBoros responding properly")
            
        except Exception as e:
            print(f"ERROR: RTX 3060 (Port 4001): {e}")
            
    except Exception as e:
        print(f"Multi-GPU setup failed: {e}")
    
    # Test single Ollama fallback
    try:
        print("\n=== Testing Single Ollama Fallback ===")
        basic_client = Client()  # Default localhost:11434
        basic_models = basic_client.list()
        print(f"OK: Basic Ollama (Port 11434): Connected")
        
        basic_model_names = []
        for m in basic_models.get('models', []):
            # Handle Ollama model object format (same fix as model preloader)
            if hasattr(m, 'model'):
                model_name = m.model  # Direct attribute access
            elif isinstance(m, dict):
                model_name = m.get('name') or m.get('model')
            else:
                # Fallback: extract from string representation
                model_str = str(m)
                if 'model=' in model_str:
                    model_name = model_str.split('model=')[1].split("'")[1]
                else:
                    model_name = model_str
            
            if model_name:
                basic_model_names.append(model_name)
        
        print(f"   Available models: {basic_model_names}")
        
        # Test first available model
        if basic_model_names:
            test_model = basic_model_names[0]
            print(f"   Testing {test_model}...")
            response = basic_client.generate(model=test_model, prompt='Hello', stream=False)
            print(f"   OK: {test_model} responding properly")
        
    except Exception as e:
        print(f"ERROR: Basic Ollama (Port 11434): {e}")

    print("\nCOMPLETE: Model connection test complete!")

def main():
    """Main entry point"""
    asyncio.run(test_model_connections())

if __name__ == "__main__":
    main()