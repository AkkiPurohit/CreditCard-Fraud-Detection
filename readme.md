# Credit Card Fraud Detection — Machine Learning Pipeline & Web App

A supervised machine learning pipeline for detecting fraudulent credit card transactions, integrated with a Flask REST API and an interactive Chart.js analytics dashboard.

> **My Contribution (Machine Learning Modeling):** Designed, preprocessed, trained, and evaluated the fraud detection model (`backend/train_model.py` & `backend/model.pkl`), handling severe class imbalance with stratified splitting, feature scaling, and class-weighted Logistic Regression.

---

## Machine Learning Architecture (`backend/train_model.py`)

* **Features (`29` inputs):** Anonymized PCA components (`V1`–`V28`) and transaction `Amount`.
* **Data Cleaning & Validation:** Enforces strict schema validation, coerces numeric types, sanitizes `NaN` and $\pm\infty$ values, and validates target labels (`Class`: `0` = Legitimate, `1` = Fraudulent).
* **Train / Validation Split:** Stratified $80/20$ split (`random_state=42`) to preserve the minority fraud class distribution across training and validation sets.
* **Preprocessing & Classifier Pipeline:**
  1. `StandardScaler()` to normalize feature distributions prior to optimization.
  2. `LogisticRegression(max_iter=1000, class_weight="balanced", solver="lbfgs")` to penalize misclassifications of the minority fraud class proportionally.
* **Evaluation Metrics:** Evaluated on held-out validation data using **ROC-AUC**, **Average Precision (PR-AUC)**, and a precision/recall/F1 classification report at the $0.5$ probability threshold before serializing with `joblib`.

---

## Project Structure

```text
credit-card-fraud-detection/
├── backend/
│   ├── train_model.py       # ML data preprocessing, training & evaluation pipeline
│   ├── model.pkl            # Serialized Scikit-Learn Pipeline (StandardScaler + LogisticRegression)
│   ├── app.py               # Flask REST API for authentication, batch CSV scoring & metrics
│   └── requirements.txt     # Python dependencies
├── frontend/
│   ├── index.html           # Login / registration page
│   ├── dashboard.html       # KPI summary cards & Chart.js visualizations
│   ├── upload.html          # CSV upload interface
│   ├── result.html          # Prediction result & confidence view
│   ├── script.js            # Frontend API integration & chart rendering
│   └── styles.css           # Responsive dark-mode UI styling
├── .env.example             # Environment variable template
├── .gitignore               # Git ignore rules
└── README.md                # Project documentation
```

---

## Setup & Running Locally

### 1. Train & Evaluate the Model (`backend/`)

Place the Kaggle Credit Card Fraud Detection dataset (`creditcard.csv`) inside the `backend/` folder, then activate your virtual environment and run the training script:

```bash
cd backend
python -m venv .venv

# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Windows (Command Prompt):
# .venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python train_model.py
```

This outputs validation **ROC-AUC**, **Average Precision**, and a **Classification Report**, and saves the trained pipeline to `backend/model.pkl`.

### 2. Run the Backend API

```bash
python app.py
```

The Flask server runs at `http://127.0.0.1:8000` and automatically loads `model.pkl` for `/api/predict`.

### 3. Run the Frontend Dashboard

In a second terminal, serve the `frontend/` directory over HTTP:

```bash
cd frontend
python -m http.server 5500
```

Open `http://127.0.0.1:5500/index.html` in your browser to sign in, upload a transaction CSV, and view predictions and live metrics.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health check |
| `POST` | `/api/register` | Register a new user and issue a JWT |
| `POST` | `/api/login` | Authenticate user and issue a JWT |
| `POST` | `/api/predict` | Score an uploaded transaction CSV (`file`) using `model.pkl` |
| `GET` | `/api/metrics` | Retrieve aggregated transaction KPIs and daily time-series counts |