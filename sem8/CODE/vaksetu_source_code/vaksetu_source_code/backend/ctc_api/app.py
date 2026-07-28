import os
import sys
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
from contextlib import asynccontextmanager

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import VOCAB, BLANK_IDX, BLANK_RATIO_THRESHOLD
from model_v2 import build_model_v2
from normalize import normalize_sequence

# Paths
V2_MODEL_PATH = os.path.join(os.path.dirname(__file__), "model_v2_checkpoint.pt")

# Global model variable
model = None
device = "cuda" if torch.cuda.is_available() else "cpu"

def ctc_greedy_decode(log_probs_np, blank=BLANK_IDX):
    """
    log_probs_np : (T, C) — single sequence. Returns list of gloss strings.
    """
    indices = log_probs_np.argmax(axis=-1)
    if len(indices) == 0:
        return []
    blank_ratio = (indices == blank).sum() / len(indices)
    if blank_ratio >= BLANK_RATIO_THRESHOLD:
        return []
    collapsed = []
    prev = None
    for tok in indices:
        if tok != prev:
            collapsed.append(tok)
        prev = tok
    return [VOCAB[t] for t in collapsed if t != blank]

def predict_v2(sequence_np):
    """
    sequence_np : (T, 288) — raw landmarks
    Normalizes, then runs through the model.
    """
    if model is None:
        raise ValueError("Model is not loaded.")
        
    # Normalize before feeding to model
    norm_seq = normalize_sequence(sequence_np)
    t = torch.from_numpy(norm_seq).float().unsqueeze(1).to(device)   # (T, 1, 288)
    with torch.no_grad():
        log_probs = model(t)
    return ctc_greedy_decode(log_probs[:, 0, :].cpu().numpy())

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load the model
    global model
    print(f"[FastAPI] Loading CTC Model on device: {device}...")
    if os.path.exists(V2_MODEL_PATH):
        try:
            ckpt = torch.load(V2_MODEL_PATH, map_location=device)
            vocab_size = ckpt["model_state"]["fc.weight"].shape[0]
            model = build_model_v2(device, vocab_size=vocab_size)
            model.load_state_dict(ckpt["model_state"])
            model.eval()
            print(f"[FastAPI] Loaded CTC Model successfully from epoch {ckpt.get('epoch', '?')} (val_loss={ckpt.get('val_loss', 0.0):.4f}, vocab_size={vocab_size})")
        except Exception as e:
            print(f"[ERROR] Failed to load model: {e}")
    else:
        print(f"[WARNING] No model checkpoint found at '{V2_MODEL_PATH}'. Prediction endpoints will fail until a model is trained.")
    yield
    # Shutdown logic
    print("[FastAPI] Shutting down...")

app = FastAPI(
    title="Vaksetu CTC Sign Language API",
    description="Backend API for CTC-Based Continuous Indian Sign Language Recognition using client-extracted MediaPipe landmarks.",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictRequest(BaseModel):
    landmarks: List[List[float]] = Field(
        ...,
        description="A list of frames, where each frame is a 288-dimensional landmark array.",
        example=[[0.0] * 288]
    )

class PredictResponse(BaseModel):
    glosses: List[str] = Field(..., description="The predicted sequence of ISL glosses/words.")
    sentence: str = Field(..., description="The glosses joined into a single string for display.")

@app.get("/api/health")
async def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": device
    }

@app.post("/api/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Please train the model or provide a model_v2_checkpoint.pt file."
        )
    
    landmarks_list = req.landmarks
    T = len(landmarks_list)
    
    if T == 0:
        raise HTTPException(status_code=400, detail="Empty landmarks list provided.")
        
    # Check dimensions
    for idx, frame in enumerate(landmarks_list):
        if len(frame) != 288:
            raise HTTPException(
                status_code=400,
                detail=f"Frame {idx} has invalid feature dimension of {len(frame)} (expected 288)."
            )
            
    try:
        sequence_np = np.array(landmarks_list, dtype=np.float32)
        glosses = predict_v2(sequence_np)
        return PredictResponse(
            glosses=glosses,
            sentence=" ".join(glosses)
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {str(e)}"
        )

# Stateful WebSocket endpoint for streaming frame landmarks
@app.websocket("/ws/ctc")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("[WS] Client connected.")
    
    buffer = []
    
    try:
        while True:
            # Expecting JSON frame payloads
            data = await websocket.receive_json()
            msg_type = data.get("type")
            
            if msg_type == "frame":
                landmarks = data.get("landmarks")
                if landmarks and len(landmarks) == 288:
                    buffer.append(landmarks)
                else:
                    await websocket.send_json({"error": "Invalid landmarks frame (must be 288 floats)"})
            
            elif msg_type == "stop" or msg_type == "decode":
                print(f"[WS] Stop/Decode signal received. Processing buffer of {len(buffer)} frames...")
                if len(buffer) < 10:  # MIN_FRAMES_PER_SAMPLE
                    await websocket.send_json({
                        "glosses": [],
                        "sentence": "",
                        "warning": f"Sequence too short ({len(buffer)} frames, expected at least 10)."
                    })
                else:
                    if model is None:
                        await websocket.send_json({"error": "Model not loaded on server."})
                    else:
                        try:
                            sequence_np = np.array(buffer, dtype=np.float32)
                            glosses = predict_v2(sequence_np)
                            await websocket.send_json({
                                "glosses": glosses,
                                "sentence": " ".join(glosses)
                            })
                        except Exception as e:
                            await websocket.send_json({"error": f"Inference failed: {str(e)}"})
                
                # Clear buffer for next sequence
                buffer.clear()
                
            elif msg_type == "clear":
                buffer.clear()
                await websocket.send_json({"message": "Buffer cleared"})
                
            else:
                await websocket.send_json({"error": f"Unknown message type: {msg_type}"})
                
    except WebSocketDisconnect:
        print("[WS] Client disconnected cleanly.")
    except Exception as e:
        print(f"[WS] WebSocket error: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8001, log_level="info")
