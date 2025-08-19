#!/usr/bin/env python3
"""Quick test of model name parsing"""
from ollama import Client

def test_parsing():
    print("Testing model name parsing...")
    
    # Test Tesla P40
    try:
        tesla_client = Client(host='http://localhost:4000')
        tesla_models = tesla_client.list()
        print(f"Tesla P40: {len(tesla_models.get('models', []))} models found")
        
        # Test parsing on first model
        if tesla_models.get('models'):
            m = tesla_models['models'][0]
            print(f"Raw model object: {type(m)}")
            
            # Test different parsing methods
            if hasattr(m, 'model'):
                print(f"Direct attribute: {m.model}")
            else:
                print("No direct 'model' attribute")
                
            # String extraction method
            model_str = str(m)
            if 'model=' in model_str:
                model_name = model_str.split('model=')[1].split("'")[1]
                print(f"Extracted name: {model_name}")
            
    except Exception as e:
        print(f"Tesla P40 error: {e}")

if __name__ == "__main__":
    test_parsing()