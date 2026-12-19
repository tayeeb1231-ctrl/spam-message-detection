# 🛡️ Spam Message Detector

An end-to-end Machine Learning application that detects whether an SMS or text message is **Spam** or **Ham (Not Spam)**.

This project combines Natural Language Processing (NLP), Machine Learning, FastAPI, and Streamlit to provide an interactive spam detection system with probability scores and explainable predictions.

## 🚀 Features

- SMS spam and ham classification.
- Text preprocessing using NLTK.
- TF-IDF feature extraction.
- Multinomial Naive Bayes classification.
- Probability-based spam detection.
- Adjustable classification threshold.
- Explainable predictions highlighting spam-indicating words.
- REST API built using FastAPI.
- Interactive web interface built using Streamlit.
- Batch message prediction.
- Input validation and API health checking.
- Recent prediction history.

## 🖥️ Application Screenshots

### Application Dashboard
![Application Dashboard](screenshots/application-dashboard.png)

### Spam Message Detection
![Spam Message Result](screenshots/spam-message-result.png)

### Legitimate Message Detection
![Legitimate Message Result](screenshots/ham-message-result.png)

## 🏗️ System Architecture

The application follows a modular architecture in which the Streamlit frontend communicates with a FastAPI backend, which handles prediction requests using the trained Machine Learning pipeline.

![Spam Message Detection Architecture](architecture/ml-architecture.png)

### Architecture Components

1. **Streamlit Frontend:** Accepts messages and displays predictions.
2. **FastAPI Backend:** Handles prediction requests and API responses.
3. **Preprocessing Module:** Cleans and prepares incoming text.
4. **TF-IDF Vectorization:** Converts text into numerical features.
5. **Multinomial Naive Bayes:** Classifies messages as spam or legitimate.
6. **Prediction Output:** Returns the classification, probability and explanation.

## 🧠 Machine Learning Workflow

The project follows these steps:

1. **Data Collection:** SMS Spam Collection dataset.
2. **Text Preprocessing:** Lowercasing, punctuation removal, stop-word removal, and Porter stemming.
3. **Feature Extraction:** TF-IDF vectorization.
4. **Model Training:** Machine Learning model training and algorithm comparison.
5. **Model Evaluation:** Accuracy, precision, recall, F1-score, and confusion matrix.
6. **Threshold Tuning:** Tested different classification thresholds to improve spam detection.
7. **Model Saving:** Saved the trained model pipeline and classification threshold using Joblib.

## 📊 Model Performance

Final evaluation results on the held-out test dataset:

| Metric | Score |
|---|---:|
| Accuracy | 98.39% |
| Spam Precision | 98.89% |
| Spam Recall | 88.59% |
| Spam F1-score | 93.47% |

### Confusion Matrix

| | Predicted Ham | Predicted Spam |
|---|---:|---:|
| Actual Ham | 965 | 1 |
| Actual Spam | 17 | 132 |

The classification threshold is set to **0.30**.

This means the model classifies a message as spam when its predicted spam probability reaches or exceeds the selected threshold.

## 🏗️ Project Architecture

```text
spam-message-detection/
│
├── .streamlit/
│   └── config.toml
│
├── dataset/
│   └── SMSSpamCollection
│
├── app.py
├── api.py
├── main.py
├── predict.py
├── preprocess.py
│
├── spam_model.joblib
├── requirements.txt
├── README.md
└── .gitignore
```

### File Descriptions

| File | Purpose |
|---|---|
| `main.py` | Data analysis, model training, and evaluation |
| `preprocess.py` | Text cleaning and preprocessing |
| `predict.py` | Prediction and explanation functions |
| `api.py` | FastAPI backend and REST endpoints |
| `app.py` | Streamlit frontend |
| `spam_model.joblib` | Saved ML pipeline and threshold |
| `requirements.txt` | Project dependencies |
| `.streamlit/config.toml` | Streamlit theme configuration |
| `.gitignore` | Specifies files Git should ignore |

## ⚙️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Natural Language Processing | NLTK |
| Feature Extraction | TF-IDF |
| Classification Model | Multinomial Naive Bayes |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Model Serialization | Joblib |
| Version Control | Git and GitHub |

## 💻 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/tayeeb1231-ctrl/spam-message-detection.git
```

### 2. Navigate to the project directory

```bash
cd spam-message-detection
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
source venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Download NLTK stopwords

```bash
python -c "import nltk; nltk.download('stopwords')"
```

## ▶️ Running the Application

The application consists of two components: FastAPI (backend) and Streamlit (frontend).

Both must be running simultaneously.

### Step 1: Start the FastAPI backend

Open the first terminal:

```bash
python -m uvicorn api:app --reload
```

Backend URL:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### Step 2: Start the Streamlit frontend

Open a second terminal, activate the virtual environment, and execute:

```bash
streamlit run app.py
```

The application will open in your browser.

**Note:** The trained model file (`spam_model.joblib`) must be present in the project directory before starting the application. If you need to generate it, run the training script first.

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | API health check |
| POST | `/predict` | Predict a single message |
| POST | `/predict/batch` | Predict multiple messages |
| POST | `/explain` | Explain spam-indicating words |

## 📚 Dataset

**SMS Spam Collection Dataset**

Source: UCI Machine Learning Repository.

Dataset statistics:

- Total messages: 5,572
- Ham messages: 4,825
- Spam messages: 747

## 🔮 Future Improvements

- Deploy the application online.
- Add support for email spam detection.
- Experiment with additional ML algorithms.
- Improve prediction explanations.
- Add prediction analytics and visualizations.
- Explore deep learning-based text classification.

## 👨‍💻 Author

Developed as a hands-on Machine Learning and NLP project to understand the complete workflow of building, training, evaluating, and deploying a machine learning application.

**GitHub:** [tayeeb1231-ctrl](https://github.com/tayeeb1231-ctrl)

---

If you find this project useful, consider giving the repository a ⭐.