# Bean — Multi-AI Project-Building Orchestrator

Bean connects your official AI provider accounts (**Google Gemini**, **Anthropic Claude**, **OpenAI / ChatGPT**, **OpenRouter**, or any OpenAI-compatible endpoint) and orchestrates them sequentially on a shared project workspace.

When an AI hits a rate limit, quota/credit limit, context limit, or finishes its turn slot, Bean captures its last response, tool activity, and current workspace state into `.bean/HANDOFF.md` & `.bean/state.json`, and seamlessly hands off to the next AI model so it continues building right from where the previous model stopped.

## Features

- **Multi-Provider Relay (`failover` & `round_robin`)**: Configure an ordered AI pipeline (e.g., `gemini -> claude -> openai`) that rotates automatically on HTTP `429` / `402` / `529` / quota errors or after every N turns.
- **Shared Autonomous Workspace Tools**: Every AI receives uniform tools (`list_files`, `read_file`, `write_file`, `edit_file`, `run_command`, `handoff_to_next`, `finish_project`) safely scoped inside the target project directory.
- **Resumable State (`HANDOFF.md` + `state.json`)**: If all models run out of limits, Bean pauses safely and preserves everything so you can run `bean resume` later.
- **CLI + Local FastAPI Web Dashboard**: Launch `bean ui` for a dark-mode control center with live relay timeline, file explorer, handoff inspection, and local `.env` API key settings.
- **Built-in Mock Handoff Demo**: Test multi-AI limit handoffs locally without spending API tokens.

## Setup

1. Activate the virtual environment and install Bean in editable mode:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -e . --no-deps
   ```
2. Copy `.env.example` to `.env` and add your API keys (or enter them inside the Web UI):
   ```powershell
   copy .env.example .env
   ```

## Usage

### Launch the Web Dashboard
```powershell
python -m bean ui --port 8000
```
Then open `http://127.0.0.1:8000`.

### Launch the Public Download & Online Studio Website
```powershell
python -m bean site --port 8080
```
Then open `http://127.0.0.1:8080`.

### Run via CLI
```powershell
# Start a build with Gemini falling back to Claude and ChatGPT if limits run out
python -m bean run "Build a Python CLI todo tracker with JSON storage and pytest tests" --workspace ./projects/todo_cli --providers gemini,claude,openai

# Try the simulated limit-handoff demo (no API keys required)
python -m bean run "Build a starter app" --workspace ./projects/mock_demo --providers mock:mock-limit-demo,mock:mock-project-builder

# Inspect or resume an interrupted/paused project
python -m bean status --workspace ./projects/todo_cli
python -m bean resume --workspace ./projects/todo_cli

# Check configured API keys (add --live to probe endpoints)
python -m bean check
```

## Deploy Online (GitHub + Vercel + Supabase)

Bean's public website (`api/index.py` + `vercel.json`) runs the Download Portal and Online Browser Studio in stateless serverless mode (`POST /api/online/runs/{session_id}/step`), persisting online builds (`RunState`, `StepContext`, `HANDOFF.md`, and generated project files) in Supabase while keeping visitors' AI provider API keys strictly in browser `localStorage` and keeping shell execution disabled online.

1. **Create the Supabase table:**
   Open your Supabase project's **SQL Editor** and run [`supabase/schema.sql`](supabase/schema.sql) to create `public.bean_online_sessions`.
2. **Push to GitHub:**
   Commit and push this repository (`.env`, `bean.config.json`, `.bean/`, and `projects/` are gitignored).
3. **Import into Vercel & add Environment Variables:**
   In your Vercel project's **Settings -> Environment Variables**, set:
   - `SUPABASE_URL` = your Supabase Project URL (`https://<project-ref>.supabase.co`)
   - `SUPABASE_SERVICE_ROLE_KEY` = your Supabase `service_role` secret key
   - `SUPABASE_TABLE` = `bean_online_sessions` (optional default)
4. **Deploy:**
   Vercel uses `vercel.json`, `requirements.txt`, and `api/index.py` automatically. Once live, open `/` to test the Mock Handoff Demo, plug in browser BYOK keys, inspect `HANDOFF.md`, download built projects as `.zip`, or download clean `bean-orchestrator.zip`.
