import os
import numpy as np
from fastapi.testclient import TestClient
from app import app

def test_api():
    print("Starting API test...")
    with TestClient(app) as client:
        # 1. Test Health endpoint
        resp = client.get("/api/health")
        print("Health response:", resp.json())
        assert resp.status_code == 200
    
        # 2. Find a sample .npy file in the dataset
        data_dir = "data"
        sample_file = None
        for root, dirs, files in os.walk(data_dir):
            for f in files:
                if f.startswith("sample_") and f.endswith(".npy"):
                    sample_file = os.path.join(root, f)
                    break
            if sample_file:
                break
                
        if not sample_file:
            print("No sample .npy files found in data/ directory!")
            return
            
        print(f"Loading sample file: {sample_file}")
        landmarks_np = np.load(sample_file).astype(np.float32)
        T, D = landmarks_np.shape
        print(f"Sample shape: ({T}, {D})")
        
        # 3. Test HTTP POST /api/predict
        payload = {
            "landmarks": landmarks_np.tolist()
        }
        
        print("Sending POST request to /api/predict...")
        response = client.post("/api/predict", json=payload)
        print("HTTP Response status code:", response.status_code)
        print("HTTP Response body:", response.json())
        assert response.status_code == 200
        
        # 4. Test WebSocket /ws/ctc
        print("Opening WebSocket connection to /ws/ctc...")
        with client.websocket_connect("/ws/ctc") as websocket:
            # Stream frames
            for i in range(T):
                websocket.send_json({
                    "type": "frame",
                    "landmarks": landmarks_np[i].tolist()
                })
            # Send stop/decode signal
            websocket.send_json({
                "type": "stop"
            })
            # Receive result
            ws_result = websocket.receive_json()
            print("WebSocket Response:", ws_result)

if __name__ == "__main__":
    test_api()
