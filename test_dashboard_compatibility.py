#!/usr/bin/env python3
"""Test dashboard compatibility methods"""
import asyncio
import os
import logging

# Set environment variable
os.environ["OCTAVIA_SUPERVISOR_MODEL"] = "deepseek-coder-v2:16b-lite-instruct-q5_K_M"

async def test_dashboard_compatibility():
    """Test dashboard compatibility methods work correctly"""
    print("Testing Dashboard Compatibility Methods...")
    
    try:
        # Test enhanced voice orchestrator dashboard methods
        print("1. Testing Enhanced Voice Orchestrator dashboard methods...")
        from src.services.voice.enhanced_voice_orchestrator import create_enhanced_voice_orchestrator
        from src.services.ai.ai_engine import create_ai_engine
        
        # Create AI Engine
        ai_engine = await create_ai_engine()
        
        # Create orchestrator
        orchestrator = create_enhanced_voice_orchestrator(ai_engine=ai_engine)
        
        # Test get_status method (dashboard compatibility)
        print("   Testing get_status()...")
        status = orchestrator.get_status()
        print(f"   Status keys: {list(status.keys())}")
        print(f"   Pipeline state: {status['pipeline']['state']}")
        print(f"   Enhanced features available: {len(status['enhanced_features'])}")
        
        # Test get_performance_metrics method (dashboard compatibility)
        print("   Testing get_performance_metrics()...")
        metrics = orchestrator.get_performance_metrics()
        print(f"   Metrics keys: {list(metrics.keys())}")
        print(f"   Success rate: {metrics['success_rate']:.1%}")
        print(f"   Average response time: {metrics['average_response_time']:.2f}s")
        print(f"   Average total time (dashboard key): {metrics['average_total_time']:.2f}s")
        print(f"   Beamforming active: {metrics['beamforming_active']}")
        
        # Verify the specific key that was causing the error
        if 'average_total_time' in metrics:
            print("   [OK] 'average_total_time' key is available (dashboard error should be fixed)")
        else:
            print("   [ERROR] 'average_total_time' key is missing")
        
        # Cleanup
        await ai_engine.shutdown()
        
        print("3. SUCCESS: Dashboard compatibility test completed")
        print("   - get_status() method working")
        print("   - get_performance_metrics() method working")
        print("   - Dashboard integration should work without errors")
        
    except Exception as e:
        print(f"ERROR: Dashboard compatibility test failed: {e}")
        import traceback
        print(traceback.format_exc())

if __name__ == "__main__":
    # Setup minimal logging to avoid spam
    logging.basicConfig(level=logging.WARNING)
    asyncio.run(test_dashboard_compatibility())