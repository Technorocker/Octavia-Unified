#!/usr/bin/env python3
"""Force preload mixtral and keep it hot"""
import time
import threading
from ollama import Client


def keep_model_hot():
    """Background thread to keep model hot"""
    client = Client(host="http://localhost:4000")

    while True:
        try:
            # Ping model every 30 seconds to keep it loaded
            client.generate(
                model="mixtral:latest",
                prompt="ping",
                stream=False,
                options={"num_predict": 1, "temperature": 0.1, "keep_alive": -1},
            )
            time.sleep(30)  # Wait 30 seconds before next ping
        except Exception as e:
            print(f"Keep-alive ping failed: {e}")
            time.sleep(5)


def test_preload():
    """Test model preloading and performance"""
    print("=== Force Preloading Mixtral on Tesla P40 ===")

    client = Client(host="http://localhost:4000")

    # Force load with a substantial query
    print("Step 1: Force loading model with substantial query...")
    start_time = time.time()

    response = client.generate(
        model="mixtral:latest",
        prompt="Please explain artificial intelligence in 2 sentences.",
        stream=False,
        options={"num_predict": 100, "temperature": 0.1, "keep_alive": -1},
    )

    load_time = time.time() - start_time
    print(f"Initial load time: {load_time:.2f}s")
    print(f"Response: {response['response'][:100]}...")

    # Now test rapid fire responses
    print("\nStep 2: Testing rapid responses...")

    for i in range(5):
        start_time = time.time()
        response = client.generate(
            model="mixtral:latest",
            prompt=f"Count to {i+1}",
            stream=False,
            options={"num_predict": 10, "temperature": 0.1, "keep_alive": -1},
        )
        response_time = time.time() - start_time
        print(f"Response {i+1}: {response_time:.2f}s - {response['response'].strip()}")

        if response_time < 2.0:
            print("    Fast response!")
        else:
            print("  ⚠️ Slow response")

    # Start background keep-alive
    print("\nStep 3: Starting background keep-alive thread...")
    keep_alive_thread = threading.Thread(target=keep_model_hot, daemon=True)
    keep_alive_thread.start()

    # Test after keep-alive
    print("Waiting 5 seconds then testing with keep-alive running...")
    time.sleep(5)

    start_time = time.time()
    response = client.generate(
        model="mixtral:latest",
        prompt="Final test",
        stream=False,
        options={"num_predict": 5, "temperature": 0.1, "keep_alive": -1},
    )
    response_time = time.time() - start_time
    print(f"With keep-alive: {response_time:.2f}s")

    print("\nPreload test complete. Keep-alive thread running in background.")
    print("You can now test the CLI - model should stay hot.")


if __name__ == "__main__":
    test_preload()
