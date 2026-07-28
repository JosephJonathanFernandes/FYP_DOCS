# API Documentation: CTC-Based Sign Language Recognition

This document describes the FastAPI backend API endpoints for the CTC-based continuous sign language recognition model. 

The backend server runs locally by default at `http://127.0.0.1:8001`.

---

## 1. Stateless HTTP API

### `POST /api/predict`
Used for translating a finished signing sequence. The frontend collects landmarks client-side frame-by-frame and sends the complete sequence of landmark frames when the user finishes signing (e.g. clicks a "Stop" button).

#### Request Headers
- `Content-Type: application/json`

#### Request Body
The body must contain a 2D JSON array `landmarks` of shape `(T, 288)` where `T` is the number of frames recorded (minimum recommended length: 10 frames), and `288` is the flattened MediaPipe landmark coordinates for each frame.

```json
{
  "landmarks": [
    [0.12, 0.34, -0.05, 0.99, ...], // Frame 0 (288 values)
    [0.13, 0.33, -0.06, 0.99, ...], // Frame 1 (288 values)
    ...
  ]
}
```

##### 288-Dimensional Landmark Vector Structure
For each frame, the 288-dimensional array is constructed by concatenating the MediaPipe outputs in this exact order:
1. **Pose Landmarks**: 33 landmarks × 4 values (`x, y, z, visibility`) = **132 values** (indices `0` to `131`).
2. **Left Hand**: 21 landmarks × 3 values (`x, y, z`) = **63 values** (indices `132` to `194`).
3. **Right Hand**: 21 landmarks × 3 values (`x, y, z`) = **63 values** (indices `195` to `257`).
4. **Face Keypoints**: 10 specific landmarks × 3 values (`x, y, z`) = **30 values** (indices `258` to `287`).

> **Guard Rule**: If a hand or face is not detected in a frame, that section of the array must be filled with `0.0` (zeros). Do not omit the indices; the array must *always* contain exactly 288 numbers per frame.

#### Response Body
Returns the predicted sequence of ISL glosses.

```json
{
  "glosses": [
    "please",
    "carry",
    "my",
    "bag"
  ],
  "sentence": "please carry my bag"
}
```

#### Example JS Integration (Fetch)
```javascript
const response = await fetch("http://127.0.0.1:8001/api/predict", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
  },
  body: JSON.stringify({
    landmarks: accumulatedFrames // Array of shapes [T, 288]
  }),
});

const result = await response.json();
console.log("Predicted sequence:", result.sentence);
```

---

## 2. Stateful WebSocket API

### `WS /ws/ctc`
Used for streaming landmarks frame-by-frame. The backend buffers the landmarks in memory. Once the signing session finishes, the frontend sends a `stop` or `decode` message to trigger prediction.

#### Messages Format (Client to Server)

1. **Send Frame Landmark**:
```json
{
  "type": "frame",
  "landmarks": [0.12, 0.34, -0.05, 0.99, ...] // Array of 288 floats
}
```

2. **Trigger Decoding / Prediction**:
```json
{
  "type": "stop"
}
// OR
{
  "type": "decode"
}
```

3. **Clear Stream Buffer**:
```json
{
  "type": "clear"
}
```

#### Response Format (Server to Client)
After sending a `stop` or `decode` message, the server will reply with the predicted glosses:

```json
{
  "glosses": ["hello", "you", "meet", "good"],
  "sentence": "hello you meet good"
}
```

If the buffer had too few frames (< 10), it returns a warning:
```json
{
  "glosses": [],
  "sentence": "",
  "warning": "Sequence too short (5 frames, expected at least 10)."
}
```

#### Example JS Integration (WebSocket)
```javascript
const ws = new WebSocket("ws://127.0.0.1:8001/ws/ctc");

ws.onopen = () => {
  console.log("Connected to CTC WS");
};

// During recording: Send frames at ~10 FPS
function sendFrame(landmarkArray) {
  if (ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({
      type: "frame",
      landmarks: landmarkArray // Array of 288 floats
    }));
  }
}

// When user stops recording:
function stopAndPredict() {
  if (ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({
      type: "stop"
    }));
  }
}

ws.onmessage = (event) => {
  const result = JSON.parse(event.data);
  if (result.sentence) {
    console.log("Predicted:", result.sentence);
  }
};
```
