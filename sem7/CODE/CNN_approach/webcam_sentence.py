"""
ISL-CSLTR Sentence-Level Live Translator
=========================================
Real-time Indian Sign Language → English sentence translation
using the trained BiGRU + CTC model with MediaPipe hand landmarks.

Usage:
  1. Place best_sentence_model.pth in isl_csltr_model/ folder
  2. Place hand_landmarker.task in the same directory as this script
  3. Run: python webcam_sentence.py
  4. Sign in front of the camera, press "Translate" to decode

Requirements: torch, mediapipe, opencv-python, pyttsx3, Pillow
"""

import os
import sys
import time
import threading
import numpy as np
import cv2
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

# ══════════════════════════════════════════════════════════════════
# PATHS — adjust if your files are elsewhere
# ══════════════════════════════════════════════════════════════════
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "isl_csltr_model", "best_sentence_model.pth")
HAND_MODEL_PATH = os.path.join(SCRIPT_DIR, "hand_landmarker.task")

# ══════════════════════════════════════════════════════════════════
# LANDMARK CONFIG (must match training)
# ══════════════════════════════════════════════════════════════════
NUM_LANDMARKS = 21
NUM_COORDS = 3
LANDMARK_DIM = NUM_LANDMARKS * NUM_COORDS  # 63

# ══════════════════════════════════════════════════════════════════
# WEBCAM CONFIG
# ══════════════════════════════════════════════════════════════════
BUFFER_SECONDS = 5.0        # How many seconds of frames to keep
CAPTURE_FPS = 15            # Target capture FPS (webcam may vary)
MAX_BUFFER_FRAMES = 150     # Hard cap matching training MAX_SEQ_FRAMES
FRAME_SKIP = 2              # Process every Nth webcam frame for landmarks

# Hand drawing
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


# ══════════════════════════════════════════════════════════════════
# MODEL DEFINITION (must match training architecture exactly)
# ══════════════════════════════════════════════════════════════════

class SentenceGRU(nn.Module):
    """BiGRU + CTC model — architecture mirrors the Kaggle training script."""

    def __init__(self, vocab_size, input_dim=126, hidden=192,
                 num_layers=2, dropout=0.4, bidirectional=True):
        super().__init__()

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
        )

        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0,
        )

        gru_out_dim = hidden * (2 if bidirectional else 1)
        self.layer_norm = nn.LayerNorm(gru_out_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(gru_out_dim, vocab_size)

    def forward(self, landmarks, frame_lens):
        B, T, _ = landmarks.shape
        x = self.input_proj(landmarks)

        frame_lens_clamped = frame_lens.clamp(max=T)
        packed = pack_padded_sequence(
            x, frame_lens_clamped.cpu(),
            batch_first=True, enforce_sorted=False,
        )
        gru_out, _ = self.gru(packed)
        x, _ = pad_packed_sequence(gru_out, batch_first=True)

        x = self.layer_norm(x)
        x = self.dropout(x)
        logits = self.fc(x)

        log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)
        return log_probs, frame_lens_clamped


# ══════════════════════════════════════════════════════════════════
# LANDMARK PROCESSING (mirrors training pipeline exactly)
# ══════════════════════════════════════════════════════════════════

def normalize_landmarks(sequence):
    """
    Center on wrist (landmark 0) and scale by max distance.
    Same as _normalize_landmarks in the training script.
    """
    num_frames = sequence.shape[0]
    out = np.zeros_like(sequence)

    for i in range(num_frames):
        hand = sequence[i].reshape(NUM_LANDMARKS, NUM_COORDS)
        if np.all(hand == 0):
            continue
        wrist = hand[0].copy()
        hand = hand - wrist
        dists = np.linalg.norm(hand, axis=1)
        max_dist = dists.max()
        if max_dist > 1e-6:
            hand = hand / max_dist
        out[i] = hand.flatten()

    return out


def add_velocity(sequence):
    """Concatenate [position | velocity] — same as training."""
    velocity = np.zeros_like(sequence)
    velocity[1:] = sequence[1:] - sequence[:-1]
    return np.concatenate([sequence, velocity], axis=1).astype(np.float32)


def decode_ctc_greedy(log_probs, idx2word, blank_idx=0):
    """Greedy CTC decoding — collapse repeats and remove blanks."""
    preds = log_probs.argmax(dim=-1).cpu().numpy()
    decoded = []
    prev = -1
    for p in preds:
        if p != prev:
            if p != blank_idx:
                decoded.append(p)
        prev = p
    words = [idx2word.get(i, "<unk>") for i in decoded]
    return " ".join(words)


# ══════════════════════════════════════════════════════════════════
# TTS MANAGER
# ══════════════════════════════════════════════════════════════════

class TTSManager:
    def __init__(self):
        self.engine = None
        self.speaking = False

    def speak(self, text):
        if self.speaking or not text.strip():
            return
        threading.Thread(target=self._speak_thread, args=(text,), daemon=True).start()

    def _speak_thread(self, text):
        self.speaking = True
        try:
            import pyttsx3
            if self.engine is None:
                self.engine = pyttsx3.init()
            self.engine.say(text)
            self.engine.runAndWait()
        except Exception:
            pass
        self.speaking = False


# ══════════════════════════════════════════════════════════════════
# MAIN APPLICATION
# ══════════════════════════════════════════════════════════════════

class SentenceTranslator:
    """Tkinter app for live sentence-level ISL translation."""

    def __init__(self, root):
        self.root = root
        self.root.title("ISL Sentence Translator — BiGRU + CTC")
        self.root.geometry("1200x750")
        self.root.configure(bg="#0f0f1a")
        self.root.resizable(True, True)

        self.is_running = True
        self.tts = TTSManager()

        # Frame counter for skipping
        self.frame_counter = 0

        # Rolling landmark buffer: list of (63,) raw landmark vectors
        self.landmark_buffer = deque(maxlen=MAX_BUFFER_FRAMES)
        self.hand_detected_count = 0
        self.total_frame_count = 0
        self.recording = False
        self.record_start_time = None

        # Last decoded sentence
        self.last_sentence = ""
        self.sentence_history = []

        # Load model and mediapipe
        self._load_model()
        self._load_hand_landmarker()

        # Video capture
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("[ERROR] Cannot open webcam!")
            sys.exit(1)

        self.setup_ui()
        self.update_frame()

    # ── Model Loading ──────────────────────────────────────────

    def _load_model(self):
        """Load the trained BiGRU + CTC model."""
        if not os.path.exists(MODEL_PATH):
            print(f"[ERROR] Model not found: {MODEL_PATH}")
            print("  Place best_sentence_model.pth in isl_csltr_model/ folder")
            sys.exit(1)

        print(f"[Model] Loading from {MODEL_PATH}...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        checkpoint = torch.load(MODEL_PATH, map_location=self.device, weights_only=False)

        self.vocab = checkpoint["vocab"]
        self.word2idx = checkpoint["word2idx"]
        self.idx2word = {int(k): v for k, v in checkpoint["idx2word"].items()}
        self.config = checkpoint.get("config", {})
        self.use_velocity = self.config.get("use_velocity", True)
        self.input_dim = self.config.get("input_dim", 126)

        self.model = SentenceGRU(
            vocab_size=len(self.vocab),
            input_dim=self.input_dim,
            hidden=self.config.get("hidden_size", 192),
            num_layers=self.config.get("num_layers", 2),
            dropout=0.0,  # No dropout at inference
            bidirectional=self.config.get("bidirectional", True),
        ).to(self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        best_wer = checkpoint.get("best_wer", "?")
        epoch = checkpoint.get("epoch", "?")
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"[Model] Loaded! Vocab: {len(self.vocab)} | Params: {total_params:,}")
        print(f"[Model] Trained epoch {epoch} | Best WER: {best_wer}")
        print(f"[Model] Device: {self.device}")

    def _load_hand_landmarker(self):
        """Load MediaPipe hand landmarker."""
        if not os.path.exists(HAND_MODEL_PATH):
            print(f"[MediaPipe] Downloading hand_landmarker.task...")
            import urllib.request
            url = (
                "https://storage.googleapis.com/mediapipe-models/"
                "hand_landmarker/hand_landmarker/float16/latest/"
                "hand_landmarker.task"
            )
            urllib.request.urlretrieve(url, HAND_MODEL_PATH)
            print(f"[MediaPipe] Saved to {HAND_MODEL_PATH}")

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=HAND_MODEL_PATH),
            running_mode=RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.3,
            min_hand_presence_confidence=0.3,
        )
        self.landmarker = HandLandmarker.create_from_options(options)
        print("[MediaPipe] Hand landmarker ready")

    # ── UI Setup ───────────────────────────────────────────────

    def setup_ui(self):
        style = ttk.Style()
        style.theme_use("clam")

        main_frame = tk.Frame(self.root, bg="#0f0f1a")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        # ── Left: Camera ──
        left = tk.Frame(main_frame, bg="#0f0f1a")
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        tk.Label(left, text="📷 Camera Feed", font=("Segoe UI", 14, "bold"),
                 bg="#0f0f1a", fg="white").pack(pady=(0, 5))

        self.camera_label = tk.Label(left, bg="#1a1a2e", relief="groove", bd=2)
        self.camera_label.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        # Status bar under camera
        status_frame = tk.Frame(left, bg="#0f0f1a")
        status_frame.pack(fill=tk.X, pady=(0, 5))

        self.status_label = tk.Label(
            status_frame, text="Status: Idle — press Record to start",
            font=("Segoe UI", 11), bg="#0f0f1a", fg="#888"
        )
        self.status_label.pack(side=tk.LEFT)

        self.hand_status = tk.Label(
            status_frame, text="✋ No hand", font=("Segoe UI", 11),
            bg="#0f0f1a", fg="#ff4444"
        )
        self.hand_status.pack(side=tk.RIGHT)

        # Buffer progress
        self.buffer_var = tk.DoubleVar()
        self.buffer_bar = ttk.Progressbar(
            left, variable=self.buffer_var, maximum=100, length=500
        )
        self.buffer_bar.pack(fill=tk.X, pady=(0, 5))

        self.buffer_label = tk.Label(
            left, text="Buffer: 0 frames", font=("Segoe UI", 10),
            bg="#0f0f1a", fg="#aaa"
        )
        self.buffer_label.pack()

        # ── Right: Output ──
        right = tk.Frame(main_frame, bg="#0f0f1a", width=400)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(12, 0))
        right.pack_propagate(False)

        tk.Label(right, text="📝 Translated Sentence", font=("Segoe UI", 14, "bold"),
                 bg="#0f0f1a", fg="white").pack(pady=(0, 5))

        # Current prediction display
        self.sentence_display = tk.Text(
            right, font=("Consolas", 20), height=4, width=20,
            bg="#1a1a2e", fg="#00ff88", insertbackground="white",
            wrap=tk.WORD, relief="groove", bd=2
        )
        self.sentence_display.pack(fill=tk.BOTH, expand=False, pady=(0, 10))

        # Confidence / info
        self.info_label = tk.Label(
            right, text="Sign a sentence, then press Translate",
            font=("Segoe UI", 11), bg="#0f0f1a", fg="#ffcc00",
            wraplength=380, justify=tk.LEFT
        )
        self.info_label.pack(pady=(0, 10))

        # Buttons
        btn_frame = tk.Frame(right, bg="#0f0f1a")
        btn_frame.pack(fill=tk.X, pady=(0, 10))

        self.record_btn = tk.Button(
            btn_frame, text="⏺ Record", font=("Segoe UI", 12, "bold"),
            bg="#e53935", fg="white", activebackground="#c62828",
            command=self.toggle_recording, width=10, cursor="hand2"
        )
        self.record_btn.pack(side=tk.LEFT, padx=4)

        self.translate_btn = tk.Button(
            btn_frame, text="🔍 Translate", font=("Segoe UI", 12, "bold"),
            bg="#1e88e5", fg="white", activebackground="#1565c0",
            command=self.translate_buffer, width=10, cursor="hand2"
        )
        self.translate_btn.pack(side=tk.LEFT, padx=4)

        btn_frame2 = tk.Frame(right, bg="#0f0f1a")
        btn_frame2.pack(fill=tk.X, pady=(0, 10))

        tk.Button(
            btn_frame2, text="🔊 Speak", font=("Segoe UI", 11, "bold"),
            bg="#43a047", fg="white", activebackground="#2e7d32",
            command=self.speak_text, width=10, cursor="hand2"
        ).pack(side=tk.LEFT, padx=4)

        tk.Button(
            btn_frame2, text="🗑 Clear", font=("Segoe UI", 11, "bold"),
            bg="#757575", fg="white", activebackground="#616161",
            command=self.clear_text, width=10, cursor="hand2"
        ).pack(side=tk.LEFT, padx=4)

        # History
        tk.Label(right, text="History", font=("Segoe UI", 12, "bold"),
                 bg="#0f0f1a", fg="#bbb").pack(pady=(10, 3), anchor=tk.W)

        self.history_text = tk.Text(
            right, font=("Consolas", 11), height=8, width=20,
            bg="#12121f", fg="#8888ff", wrap=tk.WORD,
            relief="groove", bd=2, state=tk.DISABLED
        )
        self.history_text.pack(fill=tk.BOTH, expand=True)

        # Instructions
        tk.Label(
            right,
            text="1. Press Record → sign a sentence\n"
                 "2. Press Translate → see decoded text\n"
                 "3. Press Speak to hear the translation",
            font=("Segoe UI", 9), bg="#0f0f1a", fg="#666",
            justify=tk.LEFT
        ).pack(pady=(8, 0), anchor=tk.W)

    # ── Recording Controls ─────────────────────────────────────

    def toggle_recording(self):
        if self.recording:
            self.recording = False
            self.record_btn.config(text="⏺ Record", bg="#e53935")
            elapsed = time.time() - self.record_start_time if self.record_start_time else 0
            self.status_label.config(
                text=f"Stopped — {len(self.landmark_buffer)} frames ({elapsed:.1f}s)",
                fg="#ffcc00"
            )
        else:
            self.landmark_buffer.clear()
            self.hand_detected_count = 0
            self.total_frame_count = 0
            self.recording = True
            self.record_start_time = time.time()
            self.record_btn.config(text="⏹ Stop", bg="#b71c1c")
            self.status_label.config(text="Recording... sign now!", fg="#00ff88")

    # ── Translation ────────────────────────────────────────────

    def translate_buffer(self):
        """Run the BiGRU + CTC model on the collected landmark buffer."""
        if self.recording:
            self.toggle_recording()  # Stop recording first

        buf_len = len(self.landmark_buffer)
        if buf_len < 3:
            self.info_label.config(text="⚠ Too few frames! Record longer.", fg="#ff4444")
            return

        self.info_label.config(text="⏳ Translating...", fg="#ffcc00")
        self.root.update()

        # Build sequence from buffer
        raw_seq = np.array(list(self.landmark_buffer), dtype=np.float32)  # (T, 63)

        # Normalize landmarks (same as training)
        norm_seq = normalize_landmarks(raw_seq)

        # Add velocity features if model expects them
        if self.use_velocity:
            full_seq = add_velocity(norm_seq)  # (T, 126)
        else:
            full_seq = norm_seq

        actual_len = full_seq.shape[0]

        # Convert to tensor: (1, T, input_dim)
        seq_tensor = torch.FloatTensor(full_seq).unsqueeze(0).to(self.device)
        len_tensor = torch.LongTensor([actual_len]).to(self.device)

        # Inference
        with torch.no_grad():
            log_probs, output_lens = self.model(seq_tensor, len_tensor)

        # CTC greedy decode
        T_out = output_lens[0].item()
        sample_lp = log_probs[:T_out, 0, :]
        sentence = decode_ctc_greedy(sample_lp, self.idx2word)

        if not sentence.strip():
            sentence = "(no prediction — try signing more clearly)"

        # Clean up: remove numeric tokens like (2), (3) etc.
        import re
        clean = re.sub(r'\(\d+\)', '', sentence).strip()
        clean = re.sub(r'\s+', ' ', clean)
        if clean:
            sentence = clean

        # Display
        self.sentence_display.delete("1.0", tk.END)
        self.sentence_display.insert("1.0", sentence)
        self.last_sentence = sentence

        # Add to history
        self.sentence_history.append(sentence)
        self.history_text.config(state=tk.NORMAL)
        self.history_text.insert(tk.END, f"• {sentence}\n")
        self.history_text.see(tk.END)
        self.history_text.config(state=tk.DISABLED)

        self.info_label.config(
            text=f"✅ Decoded from {buf_len} frames ({actual_len} used)",
            fg="#00ff88"
        )

    # ── Speak / Clear ──────────────────────────────────────────

    def speak_text(self):
        text = self.sentence_display.get("1.0", tk.END).strip()
        if text and text != "(no prediction — try signing more clearly)":
            self.tts.speak(text)

    def clear_text(self):
        self.sentence_display.delete("1.0", tk.END)
        self.landmark_buffer.clear()
        self.hand_detected_count = 0
        self.total_frame_count = 0
        self.buffer_var.set(0)
        self.buffer_label.config(text="Buffer: 0 frames")
        self.info_label.config(text="Cleared. Press Record to start.", fg="#888")

    # ── Main Frame Loop ────────────────────────────────────────

    def update_frame(self):
        if not self.is_running:
            return

        ok, frame = self.cap.read()
        if not ok:
            self.root.after(50, self.update_frame)
            return

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # Convert for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Detect hands
        results = self.landmarker.detect(mp_image)

        hand_found = False
        raw_landmarks = np.zeros(LANDMARK_DIM, dtype=np.float32)

        if results.hand_landmarks:
            hand_found = True
            hand = results.hand_landmarks[0]

            # Extract raw coordinates
            coords = []
            for lm in hand:
                coords.extend([lm.x, lm.y, lm.z])
            raw_landmarks = np.array(coords, dtype=np.float32)

            # Draw landmarks on frame
            for hand_idx, hand_lms in enumerate(results.hand_landmarks):
                color = (0, 255, 100) if hand_idx == 0 else (255, 0, 255)

                for lm in hand_lms:
                    px, py = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (px, py), 4, color, -1)
                    cv2.circle(frame, (px, py), 6, color, 1)

                for c1, c2 in HAND_CONNECTIONS:
                    if c1 < len(hand_lms) and c2 < len(hand_lms):
                        p1 = (int(hand_lms[c1].x * w), int(hand_lms[c1].y * h))
                        p2 = (int(hand_lms[c2].x * w), int(hand_lms[c2].y * h))
                        cv2.line(frame, p1, p2, color, 2)

        # Update hand status
        if hand_found:
            self.hand_status.config(text="✋ Hand detected", fg="#00ff88")
        else:
            self.hand_status.config(text="✋ No hand", fg="#ff4444")

        # Add to buffer if recording
        if self.recording:
            self.frame_counter += 1
            self.total_frame_count += 1

            if self.frame_counter >= FRAME_SKIP:
                self.frame_counter = 0
                if hand_found:
                    self.landmark_buffer.append(raw_landmarks.copy())
                    self.hand_detected_count += 1
                else:
                    # Append zeros for missing frames to maintain temporal structure
                    self.landmark_buffer.append(raw_landmarks.copy())

            # Update buffer display
            buf_len = len(self.landmark_buffer)
            progress = min(100, (buf_len / MAX_BUFFER_FRAMES) * 100)
            self.buffer_var.set(progress)

            elapsed = time.time() - self.record_start_time
            det_pct = (self.hand_detected_count / max(1, buf_len)) * 100
            self.buffer_label.config(
                text=f"Buffer: {buf_len} frames | {elapsed:.1f}s | Hand: {det_pct:.0f}%"
            )

            # Recording indicator on frame
            cv2.circle(frame, (30, 30), 12, (0, 0, 255), -1)
            cv2.putText(frame, "REC", (50, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Auto-stop if buffer is full
            if buf_len >= MAX_BUFFER_FRAMES:
                self.toggle_recording()
                self.status_label.config(
                    text=f"Buffer full ({MAX_BUFFER_FRAMES} frames). Press Translate.",
                    fg="#ffcc00"
                )

        # Show last sentence on frame
        if self.last_sentence:
            # Background rectangle
            cv2.rectangle(frame, (0, h - 50), (w, h), (0, 0, 0), -1)
            cv2.putText(
                frame, self.last_sentence[:60], (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 136), 2
            )

        # Convert for tkinter
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        img = img.resize((640, 480), Image.Resampling.LANCZOS)
        imgtk = ImageTk.PhotoImage(image=img)
        self.camera_label.imgtk = imgtk
        self.camera_label.configure(image=imgtk)

        self.root.after(33, self.update_frame)  # ~30 fps UI refresh

    # ── Cleanup ────────────────────────────────────────────────

    def on_close(self):
        self.is_running = False
        self.cap.release()
        self.landmarker.close()
        self.root.destroy()


# ══════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print("  ISL-CSLTR Sentence Translator — Live Webcam")
    print("=" * 55)

    root = tk.Tk()
    app = SentenceTranslator(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
