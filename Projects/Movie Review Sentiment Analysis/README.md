# Movie Review Sentiment Analysis

A full-stack sentiment classification project using **PyTorch** (mean-pooling baseline and LSTM), **FastAPI** for inference, and **React + Vite** and **Codex** for the browser UI. The app accepts a movie review and returns a positive/negative prediction, a confidence score, and a positive-class probability.

> This guide reflects the project structure shared during development. If your actual filenames, model class parameters, or preprocessing code differ, update the commands accordingly.

## 1. Project layout

```text
Movie Review Sentiment Analysis/
├── requirements.txt
├── README.md
├── backend/
│   ├── main.py
│   └── inference.py
├── frontend/
│   ├── package.json
│   └── src/
│       ├── App.jsx
│       ├── App.css
│       └── index.css
└── training/
    ├── models/
    │   ├── best_model.pth          # Optional: baseline checkpoint
    │   ├── best_lstm_model.pth     # LSTM checkpoint, if deployed
    │   └── vocab.json             # Vocabulary matching the deployed checkpoint
    └── src/
        ├── __init__.py
        ├── datapreprocessing.py
        ├── model.py
        ├── train.py
        ├── evaluate.py
        ├── LSTMmodel.py
        ├── LSTMtrain.py
        └── LSTMevaluate.py
```

The checkpoint filenames shown above are the names used during development. Check the exact name in `backend/inference.py`.

## 2. Prerequisites

- Python and pip (prefer a version supported by your installed PyTorch and Hugging Face packages).
- Node.js and npm compatible with your Vite version.
- A terminal (the examples below work in Windows PowerShell).
- Optional: NVIDIA CUDA-compatible GPU. CPU inference also works.

## 3. Install Python dependencies

Open a terminal at the **project root** (`Movie Review Sentiment Analysis/`), not the overall `ROAD TO AIE` workspace root.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use the venv Python directly (`.\.venv\Scripts\python.exe`) or activate through Command Prompt instead. Do not change system security settings solely to run this project.

**CUDA:** The general `torch` entry may install a build different from the one you need for GPU acceleration. To select a CUDA-enabled PyTorch installation, follow https://pytorch.org/get-started/locally/ for your OS and GPU. The API code should automatically fall back to CPU if CUDA is unavailable.

## 4. Ensure model artifacts are present

The backend loads a saved model and vocabulary at startup. Check that these files exist:

```text
training/models/best_lstm_model.pth
training/models/vocab.json
```

If `backend/inference.py` uses the baseline model, it may instead load `best_model.pth`.

**Important:** The vocabulary must have exactly the same token-to-ID mapping as the vocabulary used when training the checkpoint. Also ensure `backend/inference.py` constructs the same model architecture (`embedding_dim`, `hidden_dim`, bidirectionality, etc.) and applies the **same text cleaning and tokenization** as training. A randomly rebuilt vocabulary or mismatched preprocessing makes predictions unreliable.

Avoid importing dataset-loading or training code as a side effect of importing `LSTMmodel.py`.

## 5. Run the FastAPI backend

From the project root, activate the Python environment, then run:

```powershell
cd backend
python -m uvicorn main:app --reload
```

FastAPI should run at:

- API: http://127.0.0.1:8000/
- Interactive docs: http://127.0.0.1:8000/docs
- Prediction endpoint: `POST http://127.0.0.1:8000/predict`

Leave this terminal running.

### Example API request

In Postman, use method **POST**, URL `http://127.0.0.1:8000/predict`, and Body → raw → JSON:

```json
{
  "text": "This movie was fantastic! The acting was amazing."
}
```

Example response (numbers will vary depending on the model):

```json
{
  "sentiment": "positive",
  "confidence": 0.92,
  "probability_positive": 0.92
}
```

To try with PowerShell instead:

```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/predict" `
  -ContentType "application/json" `
  -Body '{"text":"This movie was fantastic!"}'
```

## 6. Run the React frontend

Open a **second terminal** at the project root:

```powershell
cd frontend
npm install
npm run dev
```

Open the URL Vite displays, usually http://localhost:5173/. Type a movie review and click **Analyze Sentiment**.

React sends the review to FastAPI and displays the sentiment, confidence, and probability.

### Backend URL and CORS

The React code currently sends requests to:

```js
const API_URL = "http://127.0.0.1:8000/predict";
```

If the backend runs on a different address, update this URL. The backend's `CORSMiddleware` should allow your frontend origin (`http://localhost:5173` and/or `http://127.0.0.1:5173`).

## 7. Optional: retrain or evaluate

Run these commands from `training/`, provided the scripts expose their execution under `if __name__ == "__main__":` or otherwise support module execution:

```powershell
cd training
python -m src.LSTMtrain
python -m src.LSTMevaluate
```

Your scripts may still use direct sibling imports such as `from datapreprocessing import ...`, in which case running `python src/LSTMtrain.py` may be necessary until those imports are refactored. Inspect the actual code to confirm.

Retraining may download the IMDb dataset. Save the generated vocabulary alongside its corresponding checkpoint. Do **not** overwrite your existing best checkpoint unless intended.

## 8. Suggested workflow

1. Start the FastAPI server.
2. Start React's Vite development server in another terminal.
3. Open the React page and enter a review.
4. Check the prediction and compare with Postman if anything looks wrong.
5. Stop both servers with `Ctrl+C` when finished.
