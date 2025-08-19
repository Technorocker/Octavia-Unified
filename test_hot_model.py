#!/usr/bin/env python3
"""Test if the hot model is working correctly"""
import time
from ollama import Client


def test_hot_model():
    """Test Tesla P40 hot model performance"""
    print("Testing Tesla P40 hot model performance...")

    try:
        # Connect to Tesla P40
        tesla_client = Client(host="http://localhost:4000")

        # Test multiple quick requests
        for i in range(3):
            print(f"\nRequest {i+1}:")
            start_time = time.time()

            response = tesla_client.generate(
                model="mixtral:latest",
                prompt=f"Hello, this is test {i+1}. Please respond briefly.",
                stream=False,
                options={"num_predict": 50},  # Limit response length for speed
            )

            response_time = time.time() - start_time
            print(f"Response time: {response_time:.2f}s")
            print(f"Response: {response['response'][:100]}...")

            if response_time < 3.0:
                print("  Fast response - model is hot!")
            else:
                print("⚠️ Slow response - model might be cold")

    except Exception as e:
        print(f"ERROR: {e}")


if __name__ == "__main__":
    test_hot_model()
