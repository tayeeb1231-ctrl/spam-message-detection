# SMS Spam Message Detector

A machine learning project that classifies SMS messages as **Spam** or **Ham (Not Spam)**.

I built this project to learn how text classification works and how a trained machine learning model can be connected to a web application.

The application uses Python for the ML pipeline, FastAPI for the backend, and Streamlit for the frontend.

## What the application can do

- Classify messages as spam or legitimate.
- Clean and preprocess text before prediction.
- Convert text into numerical features using TF-IDF.
- Predict using a Multinomial Naive Bayes model.
- Display the predicted spam probability.
- Adjust the classification threshold.
- Show words that contribute to a spam prediction.
- Predict multiple messages through a batch API.
- Keep a history of recent predictions.
- Run the frontend and backend in separate Docker containers.

## Screenshots

### Application Dashboard

![Application Dashboard](screenshots/application-dashboard.png)

### Spam Detection

![Spam Detection](screenshots/spam-message-result.png)

### Legitimate Message Detection

![Legitimate Message Detection](screenshots/ham-message-result.png)

## How the project works

The application has three main parts:

1. **Machine Learning:** Processes the SMS dataset, trains the classifier and generates predictions.
2. **FastAPI:** Receives prediction requests and sends the results back.
3. **Streamlit:** Provides the interface where users can enter messages and view predictions.

The frontend communicates with the backend through HTTP requests.

![System Architecture](architecture/ml-architecture.png)

## Machine Learning workflow

The following steps are used to train the model:

1. Load the SMS Spam Collection dataset.
2. Clean the messages using NLTK.
3. Apply TF-IDF to convert text into numerical features.
4. Compare Multinomial Naive Bayes and Logistic Regression.
5. Evaluate the models using classification metrics.
6. Experiment with different classification thresholds.
7. Train the final model and save it using Joblib.

The final model uses Multinomial Naive Bayes with a classification threshold of 0.30.

## Model Performance

The following results were obtained on the held-out test dataset.

| Metric | Result |
|---|---:|
| Accuracy | 98.39% |
| Spam Precision | 99.25% |
| Spam Recall | 88.59% |
| Spam F1-score | 93.62% |

### Confusion Matrix

| | Predicted Ham | Predicted Spam |
|---|---:|---:|
| Actual Ham | 965 | 1 |
| Actual Spam | 17 | 132 |

The threshold determines how much spam probability is needed before a message is classified as spam.

## Technologies Used

| Purpose | Technology |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| NLP | NLTK |
| Feature extraction | TF-IDF |
| Backend | FastAPI |
| Frontend | Streamlit |
| Model saving | Joblib |
| Testing | Pytest |
| Containerization | Docker |
| Version control | Git, GitHub |

## Project Structure

```text
spam-message-detection/
│
├── .streamlit/
├── Docker/
├── architecture/
├── dataset/
├── screenshots/
├── tests/
│
├── api.py
├── app.py
├── main.py
├── predict.py
├── preprocess.py
├── logger.py
│
├── spam_model.joblib
├── requirements.txt
├── README.md
├── .dockerignore
└── .gitignore
```

### Important files

- `main.py` – Loads the dataset, trains and evaluates the model.
- `preprocess.py` – Handles text cleaning.
- `predict.py` – Contains prediction and explanation functions.
- `api.py` – Defines the FastAPI endpoints.
- `app.py` – Contains the Streamlit interface.
- `logger.py` – Handles application logging.
- `spam_model.joblib` – Stores the trained model and threshold.

## Installation

Clone the repository:

```bash
git clone https://github.com/tayeeb1231-ctrl/spam-message-detection.git
```

Move into the project directory:

```bash
cd spam-message-detection
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Download the NLTK stopwords:

```bash
python -c "import nltk; nltk.download('stopwords')"
```

## Running the application

The backend and frontend run separately when using the local setup.

**Terminal 1 – Start FastAPI**

```bash
python -m uvicorn api:app --reload
```

API documentation:

`http://127.0.0.1:8000/docs`

**Terminal 2 – Start Streamlit**

```bash
streamlit run app.py
```

The frontend will open in your browser.

Make sure the trained model file `spam_model.joblib` is available before starting the application.

## Running with Docker

Make sure Docker Desktop is running.

From the project root, execute:

```bash
docker compose -f Docker/docker-compose.yaml up --build -d
```

The application can then be accessed at:

- Frontend: `http://localhost:8501`
- Backend: `http://localhost:8000`
- API documentation: `http://localhost:8000/docs`

To stop the containers:

```bash
docker compose -f Docker/docker-compose.yaml down
```

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Check backend status |
| POST | `/predict` | Predict one message |
| POST | `/predict/batch` | Predict multiple messages |
| POST | `/explain` | Explain a prediction |

## Testing

The project includes automated tests using Pytest.

Run the tests with:

```bash
pytest -v
```

The tests cover preprocessing, predictions, explanations, API endpoints and input validation.

## Dataset

**SMS Spam Collection Dataset**

Source: UCI Machine Learning Repository.

- Total messages: 5,572
- Ham messages: 4,825
- Spam messages: 747

## What I learned

While working on this project, I explored:

- How text preprocessing works in NLP.
- How TF-IDF represents text numerically.
- How classification models learn from labelled messages.
- Why precision and recall matter in spam detection.
- How changing the classification threshold affects predictions.
- How to connect a machine learning model to a FastAPI backend.
- How to build an interface using Streamlit.
- How Docker can run the frontend and backend separately.

## Future Improvements

- Deploy the application online.
- Improve prediction explanations.
- Experiment with additional classification models.
- Add more visualizations and prediction analytics.
- Explore deep learning approaches for text classification.

## Author

**Md Tayeeb**

GitHub: [tayeeb1231-ctrl](https://github.com/tayeeb1231-ctrl)

This is an ongoing learning project, and I plan to improve it as I learn more about machine learning, NLP and application deployment.