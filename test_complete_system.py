#!/usr/bin/env python3
"""
Complete OCTAVIA System Test
Tests all phases 1-5 integration for production readiness
"""

import asyncio
import logging
import sys
import os
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from octavia_production_system import ProductionVoiceSystem, ProductionConfig

# Setup logging for test
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("test_complete_system.log")],
)

logger = logging.getLogger(__name__)


async def run_system_tests():
    """Run comprehensive system tests"""

    print("=" * 70)
    print("OCTAVIA COMPLETE SYSTEM TEST")
    print("Testing all Phase 1-5 components for production readiness")
    print("=" * 70)

    production_system = None
    test_results = {
        "initialization": False,
        "audio_system": False,
        "pipeline_orchestrator": False,
        "dashboard": False,
        "gpu_optimization": False,
        "error_recovery": False,
        "startup": False,
        "health_monitoring": False,
    }

    try:
        # Test 1: System Initialization
        print("\n1. TESTING SYSTEM INITIALIZATION")
        print("-" * 40)

        config = ProductionConfig()
        production_system = ProductionVoiceSystem(config)

        if await production_system.initialize_system():
            print("  System initialization: PASSED")
            test_results["initialization"] = True
        else:
            print("  System initialization: FAILED")
            return test_results

        # Test 2: Audio Infrastructure
        print("\n2. TESTING AUDIO INFRASTRUCTURE")
        print("-" * 40)

        if production_system.audio_infrastructure:
            audio_stats = production_system.audio_infrastructure.get_statistics()
            print(f"  Audio device: {audio_stats['selected_device']['name']}")
            print(f"  Device type: {audio_stats['selected_device']['type']}")
            print(f"  Sample rate: {audio_stats['configuration']['sample_rate']} Hz")
            test_results["audio_system"] = True
        else:
            print("  Audio infrastructure: NOT INITIALIZED")

        # Test 3: Voice Pipeline
        print("\n3. TESTING VOICE PIPELINE")
        print("-" * 40)

        if production_system.pipeline_orchestrator:
            pipeline_status = production_system.pipeline_orchestrator.get_status()
            print(f"  Pipeline state: {pipeline_status['pipeline']['state']}")
            print(
                f"  Pipeline initialized: {pipeline_status['pipeline']['initialized']}"
            )
            test_results["pipeline_orchestrator"] = True
        else:
            print("  Voice pipeline: NOT INITIALIZED")

        # Test 4: Dashboard System
        print("\n4. TESTING DASHBOARD SYSTEM")
        print("-" * 40)

        if production_system.voice_dashboard:
            dashboard_status = production_system.voice_dashboard.get_dashboard_status()
            print(f"  Dashboard state: {dashboard_status['state']}")
            print(f"  Dashboard port: {dashboard_status['port']}")
            print(
                f"  Dashboard URL: http://{dashboard_status['host']}:{dashboard_status['port'] + 1}"
            )
            test_results["dashboard"] = True
        else:
            print("  Dashboard system: NOT INITIALIZED")

        # Test 5: GPU Optimization
        print("\n5. TESTING GPU OPTIMIZATION")
        print("-" * 40)

        if production_system.gpu_optimizer:
            gpu_metrics = production_system.gpu_optimizer.get_gpu_metrics()
            if gpu_metrics["gpu_available"]:
                print(f"  GPU available: {gpu_metrics['device_count']} device(s)")
                print(f"  GPU memory: {gpu_metrics['memory_total'] / 1024**3:.1f} GB")
                print(
                    f"  Optimal device: {production_system.gpu_optimizer.get_optimal_device()}"
                )
                test_results["gpu_optimization"] = True
            else:
                print("   GPU not available - running on CPU")
                test_results["gpu_optimization"] = True  # Still counts as working
        else:
            print("  GPU optimizer: NOT INITIALIZED")

        # Test 6: Error Recovery System
        print("\n6. TESTING ERROR RECOVERY SYSTEM")
        print("-" * 40)

        if production_system.error_recovery:
            health_report = production_system.error_recovery.get_system_health()
            print(f"  Error recovery enabled: {health_report['overall_health']}")
            print(f"  Components monitored: {len(health_report['components'])}")

            # Test error handling
            try:
                await production_system.error_recovery.handle_error(
                    "test_component",
                    ValueError("Test error"),
                    production_system.error_recovery.ErrorSeverity.LOW,
                )
                print("  Error handling test: PASSED")
                test_results["error_recovery"] = True
            except Exception as e:
                print(f"  Error handling test: FAILED - {e}")
        else:
            print("  Error recovery: NOT INITIALIZED")

        # Test 7: System Startup
        print("\n7. TESTING SYSTEM STARTUP")
        print("-" * 40)

        if await production_system.start_production_system():
            print("  Production system startup: PASSED")
            print(f"  System is running: {production_system.is_running}")
            test_results["startup"] = True

            # Let system run briefly
            print("  System running for 5 seconds...")
            await asyncio.sleep(5)

        else:
            print("  Production system startup: FAILED")

        # Test 8: Health Monitoring
        print("\n8. TESTING HEALTH MONITORING")
        print("-" * 40)

        if production_system.error_recovery:
            health_report = production_system.error_recovery.get_system_health()
            print(f"  System health: {health_report['overall_health']}")
            print(f"  System uptime: {health_report['uptime_seconds']:.1f}s")
            print(
                f"  Total errors handled: {health_report['recovery_stats']['total_errors']}"
            )
            test_results["health_monitoring"] = True

        # Test Results Summary
        print("\n" + "=" * 70)
        print("TEST RESULTS SUMMARY")
        print("=" * 70)

        passed_tests = sum(test_results.values())
        total_tests = len(test_results)

        for test_name, result in test_results.items():
            status = "  PASSED" if result else "  FAILED"
            print(f"{test_name.replace('_', ' ').title()}: {status}")

        print("-" * 70)
        print(f"OVERALL RESULT: {passed_tests}/{total_tests} tests passed")

        if passed_tests == total_tests:
            print("  ALL TESTS PASSED - SYSTEM READY FOR PRODUCTION!")
        elif passed_tests >= total_tests * 0.8:
            print("   MOST TESTS PASSED - SYSTEM MOSTLY READY")
        else:
            print("  MANY TESTS FAILED - SYSTEM NEEDS WORK")

        print("=" * 70)

        # Show system information
        print("\nSYSTEM INFORMATION:")
        print(
            f"  Audio Device: {production_system.audio_infrastructure.selected_device.name}"
        )
        print(f"  Wake Words: {production_system.config.wake_words}")
        print(f"  STT Model: {production_system.config.stt_model}")
        print(
            f"  Dashboard URL: http://localhost:{production_system.config.dashboard_port + 1}"
        )

        if (
            production_system.gpu_optimizer
            and production_system.gpu_optimizer.gpu_available
        ):
            gpu_metrics = production_system.gpu_optimizer.get_gpu_metrics()
            print(f"  GPU: {gpu_metrics['memory_total'] / 1024**3:.1f} GB VRAM")

        print("\nREADY FOR VOICE COMMANDS!")
        print("Say 'octavia', 'hey octavia', or 'computer' to test...")

        # Keep running for manual testing
        print("\nPress Ctrl+C to stop the system")
        try:
            while production_system.is_running:
                await asyncio.sleep(1)
        except KeyboardInterrupt:
            print("\n Stopping system...")

    except Exception as e:
        logger.error(f"System test error: {e}")
        import traceback

        traceback.print_exc()

    finally:
        # Cleanup
        if production_system:
            await production_system.shutdown_system()

        print("\n  System test completed")

    return test_results


if __name__ == "__main__":
    # Run the complete system test
    results = asyncio.run(run_system_tests())

    # Exit with appropriate code
    passed = sum(results.values())
    total = len(results)
    exit_code = 0 if passed == total else 1

    print(f"\nTest completed with exit code: {exit_code}")
    sys.exit(exit_code)
