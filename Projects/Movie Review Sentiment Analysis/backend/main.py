from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from inference import predict_sentiment

app = FastAPI(
    title="Movie Review Sentiment Analysis API"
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
        "message": "Movie Review Sentiment Analysis API"
    }

@app.post("/predict")
def predict(request: ReviewRequest):
    return predict_sentiment(request.text)