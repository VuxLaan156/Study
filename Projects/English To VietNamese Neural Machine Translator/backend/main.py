from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from inference import trans

app = FastAPI(
    title="English to Vietnamese Neural Machine Translator"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"]
)
class ReviewRequest(BaseModel):
    text: str = Field(min_length=1)
@app.get("/")
def home():
    return {
        "message": "English to Vietnamese Neural Machine Translator API"
    }

@app.post("/predict")
def predict(request: ReviewRequest):
    return trans(request.text)