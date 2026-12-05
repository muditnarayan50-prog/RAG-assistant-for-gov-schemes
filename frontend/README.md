# Scheme Assistant — React frontend

The live React interface calls the existing Python answer pipeline through FastAPI. A normal load starts empty; it does not display mock answers or a sample preview bar. The React UI always requests detailed answers; the Brief/Detailed selector has been removed. The backend API and Streamlit fallback retain their existing detail modes.

## One local URL

From the project root, install the Python requirements and ensure the local Ollama model and search index are available. Node.js and npm are also required for the first frontend build.

```powershell
python start_frontend.py
```

Open `http://127.0.0.1:8000`. The launcher builds `frontend/dist` only if it is missing, then starts FastAPI on `127.0.0.1:8000`; it serves the SPA and `/api/*` from that one URL. Stop any existing process on that port before starting another.

To rebuild explicitly (for example after changing frontend source), run:

```powershell
python start_frontend.py --build
```

The launcher runs `npm ci` only when `node_modules` is absent. If `dist` is missing, FastAPI shows build instructions instead of an empty page. The Streamlit fallback remains available from the project root:

```powershell
streamlit run app.py
```

Local Ollama is the default. Groq is disabled unless the local server has `GROQ_API_KEY`; selecting it displays a privacy warning before submission. Cloud mode sends the question and retrieved passages to Groq. Do not enter sensitive information.

## Development with hot reload

Run the API from the project root:

```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173`. Vite proxies `/api` requests to port 8000.

## Verification

```powershell
cd frontend
npm run lint
npm run typecheck
npm test -- --run
npm run build
npx playwright install chromium
npm run test:e2e
```

The Playwright suite serves the production build at `http://127.0.0.1:8001`, avoiding the usual API port. Set `PYTHON` to your project Python executable if the default `python` does not have the backend requirements. To test against a server you already started, set `E2E_BASE_URL` (including the port).

```powershell
$env:PYTHON = "C:\Python313\python.exe"
$env:E2E_BASE_URL = "http://127.0.0.1:8001"
npm run test:e2e
```

The suite covers real local PM-KISAN, broad English and Hindi discovery, and Sukanya abstention. Settings, retry/stop, cloud-warning, and long-content responsive scenarios use browser-local API fixtures so those checks are deterministic. Groq is never submitted by automated tests. Real local generation can take several minutes; tests run serially to share one generator safely.

Automated axe checks and keyboard-focus tests cover selected flows only. **They are not a complete WCAG accessibility audit.** Failure screenshots and traces go to the existing untracked `scratch/playwright-results/` directory, not production documentation.

The original visual sample screenshots remain in `screenshots/`; they are not live integration evidence. The design direction is recorded in `FRONTEND_DESIGN_PLAN.md`.
