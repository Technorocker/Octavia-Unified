#!/usr/bin/env python3
"""
Test WebSocket connection to dashboard
"""

import asyncio
import websockets
import json
import time

async def test_websocket():
    """Test WebSocket connection to the dashboard"""
    uri = "ws://localhost:8080"
    
    try:
        print(f"Connecting to WebSocket at {uri}...")
        
        async with websockets.connect(uri) as websocket:
            print("[OK] WebSocket connected successfully!")
            
            # Send a test message
            test_message = {
                "type": "test",
                "message": "Hello from test client",
                "timestamp": time.time()
            }
            
            await websocket.send(json.dumps(test_message))
            print("[OK] Test message sent")
            
            # Wait for response (with timeout)
            try:
                response = await asyncio.wait_for(websocket.recv(), timeout=5.0)
                print(f"[OK] Received response: {response}")
            except asyncio.TimeoutError:
                print("[WARN] No response received (timeout)")
            
            print("[OK] WebSocket test completed successfully")
            
    except ConnectionRefusedError:
        print("[ERROR] Connection refused - server not running on port 8080")
    except Exception as e:
        print(f"[ERROR] WebSocket connection error: {e}")

if __name__ == "__main__":
    asyncio.run(test_websocket())