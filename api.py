from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from logger import get_logger
from predict import predict_message, explain_message

app = FastAPI(
    title="Spam Detection API",
    description="Classifies SMS messages as spam or ham using TF-IDF + Naive Bayes.",
    version="1.0",
)

logger = get_logger("api")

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

@app.on_event("startup")
def startup_event():
    logger.info("Spam Detection API started successfully.")


@app.get("/")
def root():
    logger.info("Root endpoint accessed.")
    return {"service": "Spam Detection API", "docs": "/docs"}


@app.get("/health")
def health():
    logger.info("Health check requested.")
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionOut)
def predict(payload: MessageIn):
    logger.info("Single-message prediction requested.")

    try:
        result = predict_message(payload.message)
        logger.info("Single-message prediction completed successfully.")
        return result

    except Exception:
        logger.exception("Single-message prediction failed.")
        raise


@app.post("/predict/batch", response_model=list[PredictionOut])
def predict_batch(payload: BatchIn):
    logger.info(
        "Batch prediction requested. Number of messages: %d",
        len(payload.messages)
    )

    try:
        results = [
            predict_message(message)
            for message in payload.messages
        ]

        logger.info("Batch prediction completed successfully.")
        return results

    except Exception:
        logger.exception("Batch prediction failed.")
        raise


@app.post("/explain")
def explain(payload: MessageIn):
    logger.info("Message explanation requested.")

    try:
        result = explain_message(payload.message)
        logger.info("Message explanation completed successfully.")
        return result

    except Exception:
        logger.exception("Message explanation failed.")
        raise