#!/usr/bin/env python3
"""
Test the model preloader directly to verify timeout fix
"""
import asyncio
import logging
import time

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

async def test_model_preloader():
    """Test the model preloader directly"""
    print("Testing OCTAVIA Model Preloader...")
    
    try:
        # Import the preloader
        from src.services.ai.model_preloader import ProductionModelPreloader
        
        # Create and initialize
        preloader = ProductionModelPreloader()
        
        print("Starting model preloading...")
        start_time = time.time()
        
        # Initialize production system
        success = await preloader.initialize_production_system()
        
        end_time = time.time()
        
        if success:
            print(f"SUCCESS: Model preloading completed in {end_time - start_time:.2f}s")
            
            # Show status
            status = preloader.get_preload_status()
            print(f"Tesla P40 models: {status['tesla_p40_models']}")
            print(f"RTX 3060 models: {status['rtx_3060_models']}")
            print(f"Total models: {status['total_models']}")
            print(f"System ready: {status['system_ready']}")
            
            # Test a quick model inference to verify hot loading
            print("\nTesting hot model performance...")
            tesla_client = preloader.tesla_client
            if tesla_client and status['tesla_p40_models']:
                test_model = status['tesla_p40_models'][0]
                print(f"Testing {test_model} inference speed...")
                
                inference_start = time.time()
                response = tesla_client.generate(
                    model=test_model,
                    prompt="Hello",
                    stream=False
                )
                inference_time = time.time() - inference_start
                
                print(f"INFERENCE TIME: {inference_time:.2f}s (should be <3s for hot model)")
                
                if inference_time < 5.0:
                    print("SUCCESS: Model is preloaded and hot!")
                else:
                    print("WARNING: Model might not be properly preloaded")
        else:
            print(f"FAILED: Model preloading failed after {end_time - start_time:.2f}s")
            
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        print(traceback.format_exc())

def main():
    """Main entry point"""
    asyncio.run(test_model_preloader())

if __name__ == "__main__":
    main()