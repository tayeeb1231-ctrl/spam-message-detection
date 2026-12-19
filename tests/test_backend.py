from fastapi.testclient import TestClient
from api import app

client = TestClient(app)


# ---------- Root Endpoint ----------

def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "service": "Spam Detection API",
        "docs": "/docs"
    }


# ---------- Health Endpoint ----------

def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# ---------- Prediction Endpoint ----------

def test_predict_endpoint():
    response = client.post(
        "/predict",
        json={"message": "Hello, how are you?"}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["label"] in ["spam", "ham"]
    assert 0 <= data["spam_probability"] <= 1
    assert 0 <= data["threshold"] <= 1


# ---------- Batch Prediction Endpoint ----------

def test_batch_prediction_endpoint():
    response = client.post(
        "/predict/batch",
        json={
            "messages": [
                "Hello, how are you?",
                "Congratulations! You won a free prize!"
            ]
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data) == 2

    for prediction in data:
        assert prediction["label"] in ["spam", "ham"]
        assert 0 <= prediction["spam_probability"] <= 1


# ---------- Explanation Endpoint ----------

def test_explain_endpoint():
    response = client.post(
        "/explain",
        json={"message": "Congratulations! You won a free prize!"}
    )

    assert response.status_code == 200

    data = response.json()

    assert "cleaned_text" in data
    assert "spam_words" in data
    assert isinstance(data["spam_words"], list)


# ---------- Invalid Input Testing ----------

def test_empty_message_rejected():
    response = client.post(
        "/predict",
        json={"message": ""}
    )

    assert response.status_code == 422


def test_blank_message_rejected():
    response = client.post(
        "/predict",
        json={"message": "   "}
    )

    assert response.status_code == 422


def test_empty_batch_rejected():
    response = client.post(
        "/predict/batch",
        json={"messages": []}
    )

    assert response.status_code == 422


def test_blank_batch_item_rejected():
    response = client.post(
        "/predict/batch",
        json={"messages": ["Hello", "   "]}
    )

    assert response.status_code == 422