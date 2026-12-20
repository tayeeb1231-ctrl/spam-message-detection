
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from logger import get_logger
from predict import predict_message, explain_message


logger = get_logger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Spam Detection API started.")
    yield
    logger.info("Spam Detection API stopped.")


app = FastAPI(
    title="Spam Detection API",
    description="API for classifying SMS messages as spam or ham.",
    version="1.0.0",
    lifespan=lifespan,
)



# Allow requests from the local Streamlit frontend.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)



class MessageIn(BaseModel):
    message: str = Field(min_length=1, max_length=5000)

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message cannot be blank.")

        return value


class BatchIn(BaseModel):
    messages: list[str] = Field(min_length=1, max_length=100)

    @field_validator("messages")
    @classmethod
    def validate_messages(cls, values: list[str]) -> list[str]:
        if any(not message.strip() for message in values):
            raise ValueError("Messages cannot contain blank items.")

        return values


class PredictionOut(BaseModel):
    label: str
    spam_probability: float
    threshold: float


@app.get("/")
def root():
    return {
        "service": "Spam Detection API",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionOut)
def predict(payload: MessageIn):
    logger.info("Processing single-message prediction.")

    result = predict_message(payload.message)

    return result


@app.post("/predict/batch", response_model=list[PredictionOut])
def predict_batch(payload: BatchIn):
    logger.info(
        "Processing batch prediction for %d messages.",
        len(payload.messages),
    )

    return [
        predict_message(message)
        for message in payload.messages
    ]


@app.post("/explain")
def explain(payload: MessageIn):
    logger.info("Generating message explanation.")

    return explain_message(payload.message)