from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from predict import predict_message, explain_message

app = FastAPI(
    title="Spam Detection API",
    description="Classifies SMS messages as spam or ham using TF-IDF + Naive Bayes.",
    version="1.0",
)

# Allow a browser frontend (React/Vite/plain HTML dev servers) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Request / response schemas ----------
class MessageIn(BaseModel):
    message: str = Field(..., min_length=1, max_length=5000)

    @field_validator("message")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Message cannot be blank.")
        return v


class BatchIn(BaseModel):
    messages: list[str] = Field(..., min_length=1, max_length=100)

    @field_validator("messages")
    @classmethod
    def no_blank_items(cls, v: list[str]) -> list[str]:
        if any(not m.strip() for m in v):
            raise ValueError("Messages cannot contain blank items.")
        return v


class PredictionOut(BaseModel):
    label: str
    spam_probability: float
    threshold: float


# ---------- Endpoints ----------
@app.get("/")
def root():
    return {"service": "Spam Detection API", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionOut)
def predict(payload: MessageIn):
    return predict_message(payload.message)


@app.post("/predict/batch", response_model=list[PredictionOut])
def predict_batch(payload: BatchIn):
    return [predict_message(m) for m in payload.messages]

@app.post("/explain")
def explain(payload: MessageIn):
    return explain_message(payload.message)