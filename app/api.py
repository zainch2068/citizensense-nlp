"""CitizenSense FastAPI demo.
Run from the project root:   uvicorn app.api:app --reload
Then open http://127.0.0.1:8000/docs  and try  POST /analyze-feedback
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastapi import FastAPI
from pydantic import BaseModel
from utils import analyze

app = FastAPI(title="CitizenSense API", description="NLP public feedback classification (learning prototype)")


class Feedback(BaseModel):
    text: str


@app.get("/")
def home():
    return {"message": "CitizenSense API is running. POST /analyze-feedback with {\"text\": \"...\"}"}


@app.post("/analyze-feedback")
def analyze_feedback(item: Feedback):
    r = analyze(item.text)
    r.pop("clean_text", None)
    return r
