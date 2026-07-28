# Vaksetu - Master Setup & Execution Guide

Welcome to the **Vaksetu** source code repository. This document explains the system architecture, dependencies, port mappings, environment configuration, and execution instructions for the entire sign language translation project.

---

## 1. System Architecture & Ports

The project is divided into three main components:

| Component | Directory | Technology | Default Port | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Frontend** | `/frontend` | Next.js 16 (App Router), TypeScript, TailwindCSS | `3000` | The user dashboard, interactive learning resources, community forums, dictionaries, and webcam translation panel. |
| **Sign-to-Text API** | `/backend/sign_to_text_module` | Python 3.11, FastAPI, MediaPipe, PyTorch | `8000` | Johnny's model API. Translates gesture landmarks sequences into signs/words over WebSockets. |
| **CTC API** | `/backend/ctc_api` | Python 3.11, FastAPI, MediaPipe, PyTorch | `8001` | Pratik's model API. Uses Connectionist Temporal Classification (CTC) for continuous recognition. |

---

## 2. Prerequisites

Ensure you have the following installed on your system:
- **Node.js** (version `>= 20.9.0`)
- **Python** (version `>= 3.11`)
- **Git** (optional, for code management)
- **Supabase CLI / Docker** (optional, only if self-hosting the database)

---

## 3. Environment Variables Configuration

### A. Frontend Environment (`/frontend/.env.local`)
Create a file named `.env.local` inside the `/frontend` directory and populate it with the following templates:

```env
# ── Third-Party API Keys ──
SARVAM_API_KEY=your_sarvam_api_key_here
GROQ_API_KEY=your_groq_api_key_here

# ── Supabase/Database Settings ──
NEXT_PUBLIC_SUPABASE_URL=https://your-project.supabase.co
NEXT_PUBLIC_SUPABASE_ANON_KEY=your_supabase_anon_key_here
DATABASE_URL="postgresql://postgres:password@your-db-host:5432/postgres"

# ── Backend API Endpoints ──
# 1. Sign-to-Text Module API (Johnny's - Port 8000)
NEXT_PUBLIC_SIGN_API_WS_URL=ws://localhost:8000/ws/translate
NEXT_PUBLIC_SIGN_API_HTTP_URL=http://localhost:8000

# 2. CTC API (Pratik's - Port 8001)
NEXT_PUBLIC_SIGN_API_WS_URL=ws://localhost:8001/ws/ctc
NEXT_PUBLIC_SIGN_API_HTTP_URL=http://localhost:8001

# ── Gloss Synthesis Backend API ──
NEXT_PUBLIC_GLOSS_API_URL=http://localhost:8000/convert-text-to-gloss

# ── Mock Data (Set to true to run frontend with fake database calls) ──
NEXT_PUBLIC_USE_MOCK_DATA=false

# Controls whether LLM synthesis (via Groq) is used to translate detected sign glosses into English sentences.
usellm=false
```

### B. Sign-to-Text API Environment (`/backend/sign_to_text_module/.env`)
Create a `.env` file in `/backend/sign_to_text_module/` and define:

```env
PORT=8000
DEBUG=false
ALLOWED_ORIGINS=http://localhost:3000
```

### C. CTC API Environment (`/backend/ctc_api/`)
No `.env` file is required. The API connects to GPU/CPU automatically on startup and loads `model_v2_checkpoint.pt` located in the root of its folder.

---

## 4. Step-by-Step Installation & Execution

### Step 1: Set up the Database (Supabase)
If configuring a new Supabase project or PostgreSQL instance:
1. Ensure the PostgreSQL connection string is set in `DATABASE_URL` in `/frontend/.env.local`.
2. Apply database schemas and migrations located in `supabase/migrations/` using Drizzle ORM or by running the SQL scripts in the Supabase SQL Editor.
3. Import the initial seed dataset (vocabulary, learning resources, and quizzes) by running:
   - `seed.sql` (located in supabase/seed.sql)
   - `local_data.sql` (located in supabase/local_data.sql)

*Note: In the self-hosted Supabase dashboard, remember to go to **Authentication** ➡️ **Providers** ➡️ **Email** and turn off **Confirm email** (email verification) so new sign-ups are instantly activated.*

---

### Step 2: Run Backend 1 (Sign-to-Text API - Port 8000)
Open a terminal in `/backend/sign_to_text_module`:

1. **Install dependencies**:
   Using `pip`:
   ```bash
   pip install -r requirements.txt -r requirements_api.txt
   ```
   Or using `uv` (recommended):
   ```bash
   uv sync
   ```
2. **Execute the API**:
   ```bash
   python run_api.py
   ```

---

### Step 3: Run Backend 2 (CTC API - Port 8001)
Open a terminal in `/backend/ctc_api`:

1. **Install dependencies**:
   Using `pip`:
   ```bash
   pip install -r requirements.txt
   ```
   Or using `uv` (recommended):
   ```bash
   uv sync
   ```
2. **Execute the API**:
   ```bash
   uvicorn app:app --port 8001 --reload
   ```

---

### Step 4: Run the Frontend (Next.js - Port 3000)
Open a terminal in `/frontend`:

1. **Install dependencies**:
   ```bash
   npm install
   ```
2. **Run local dev server**:
   ```bash
   npm run dev
   ```
3. Open your browser and navigate to **`http://localhost:3000`** to access the application.
