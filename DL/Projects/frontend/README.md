# Plant Disease Classification

React + Vite frontend for the FastAPI model in `../api/main.py`.

## Run locally (PowerShell)

Start FastAPI from this folder using the existing repository environment:

```powershell
& '..\..\..\.venv\Scripts\python.exe' -m uvicorn main:app --app-dir ../api --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
npm.cmd install
npm.cmd run dev
```

Open the URL printed by Vite (normally http://localhost:5173). Select or drop a leaf image. The UI automatically sends multipart form data with a `file` field to `/api/predict`. FastAPI returns `predicted_class` and `confidence` on a 0–100 scale.

Copy `.env.example` to `.env` if needed. `API_PROXY_TARGET` sets the FastAPI origin for the development/preview proxy. `VITE_API_URL` sets the complete prediction endpoint; restart Vite after changes. No backend CORS changes are needed when using the same-origin proxy.

## Validate

```powershell
npm.cmd run lint
npm.cmd test
npm.cmd run build
npm.cmd run preview
```

Tests cover multipart upload, confidence rendering, errors, invalid files, clear, and cancellation. For a live model smoke test while both servers run:

```powershell
curl.exe http://localhost:5173/api/ping
curl.exe -F "file=@path/to/leaf.jpg" http://localhost:5173/api/predict
```

## Production

Deploy `dist` after `npm.cmd run build`. Configure the hosting server to proxy `/api/*` to FastAPI with the `/api` prefix removed. Vite's proxy runs only in dev/preview. Alternatively build with `VITE_API_URL` pointing to a public prediction endpoint and configure that FastAPI deployment to allow your frontend origin via CORS. Client-side VITE variables are public; do not store secrets in them.
