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

### Launch the Desktop App or Build `.exe`
```powershell
# Launch desktop dashboard locally (auto-opens browser)
python -m bean.desktop

# Compile Bean-Setup.exe launcher (or build standalone Bean-win-x64.exe with PyInstaller)
python scripts/build_exe.py --launcher
python scripts/build_exe.py
```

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

Bean's public website (`index.py` + `vercel.json`) runs the Download Portal and Online Browser Studio in stateless serverless mode (`POST /api/online/runs/{session_id}/step`):

- **Zero-Server-Key Browser Mode (Default):** Visitors supply their own free Gemini / OpenRouter / Groq API keys (stored strictly in browser `localStorage`) or use the instant Mock Handoff Demo — spending zero server owner tokens.
- **Optional Google Sign-In:** Visitors can sign in with Google to save builds privately in Supabase and track exact cumulative & per-model token usage (`bean_user_usage`).
- **Optional Hosted Free Models:** Only enabled if the site owner sets `HOSTED_*` environment variables on Vercel.

1. **Create / update the Supabase tables & Google Auth:**
   - Open your Supabase project's **SQL Editor** and run [`supabase/schema.sql`](supabase/schema.sql) to create `public.bean_online_sessions` and `public.bean_user_usage`.
   - Under **Authentication -> Providers -> Google**, enable Google OAuth and add `https://<project-ref>.supabase.co/auth/v1/callback` in Google Cloud Console + `https://<your-app>.vercel.app/**` in Supabase **Redirect URLs**.
2. **Push to GitHub:**
   Commit and push this repository (`.env`, `bean.config.json`, `.bean/`, and `projects/` are gitignored).
3. **Import into Vercel & add Environment Variables:**
   In your Vercel project's **Settings -> Environment Variables**, set:
   - `SUPABASE_URL` = your Supabase Project URL (`https://<project-ref>.supabase.co`)
   - `SUPABASE_ANON_KEY` = your Supabase `anon` / `sb_publishable_...` public key (for browser Google OAuth)
   - `SUPABASE_SERVICE_ROLE_KEY` = your Supabase `service_role` / `sb_secret_...` key (server-only)
   - *Optional hosted pool keys (omit for zero server key spend):* `HOSTED_GEMINI_API_KEY`, `HOSTED_OPENROUTER_API_KEY`, `HOSTED_GROQ_API_KEY`, `HOSTED_OPENCODE_API_KEY`, `HOSTED_DAILY_TOKEN_LIMIT`.
4. **Deploy:**
   Vercel uses `vercel.json`, `requirements.txt`, and `index.py` automatically. Once live, visitors can build immediately with their own free browser keys or Mock Handoff Demo, and signed-in Google users get private saved sessions plus per-model token telemetry.
