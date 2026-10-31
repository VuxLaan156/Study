# Anh / Việt

React + Vite interface for the existing FastAPI translator.

```powershell
cd frontend
npm install
npm run dev
```

Start the API in a separate terminal using your Python environment with the model dependencies installed:

```powershell
cd backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open http://localhost:5173. Vite forwards `/predict` to port 8000. Use the translate button or Ctrl/Cmd + Enter. The model supports English → Vietnamese only.

`npm run build` creates `dist/`. For production, route `/predict` to the API on the same origin, or set `VITE_API_URL` at build time and allow the frontend origin in the API's CORS configuration. Speech playback uses available browser/system voices.
