# Day 30 - MLOps and ML Model Deployment

An educational end-to-end machine learning deployment project using the
Breast Cancer Wisconsin Diagnostic dataset bundled with scikit-learn.

> **Important:** This project is for learning API and MLOps concepts only.
> It is not a medical diagnostic tool and must not be used for clinical decisions.

## Project structure

```text
day_30_mlops/
├── model/
│   └── (generated model artifact)
├── train_model.py
├── model.py
├── app.py
├── test_model.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 1. Create and activate a virtual environment (recommended)

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## 2. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

## 3. Train and save the model

```powershell
python train_model.py
```

This creates `model/breast_cancer_model.pkl`. The artifact contains the
trained Random Forest model, feature names and target labels.

## 4. Test the model function

```powershell
python test_model.py
```

## 5. Start the API

```powershell
python -m uvicorn app:app --reload
```

Open:

- API home: http://127.0.0.1:8000/
- Health check: http://127.0.0.1:8000/health
- Interactive Swagger documentation: http://127.0.0.1:8000/docs

In Swagger, open `POST /predict`, select **Try it out**, and submit an object
with a `features` array containing exactly 30 numeric values.

The API returns the predicted class and class probabilities. The dataset's
class labels are 0 = malignant and 1 = benign.

## Important notes

- Run `train_model.py` before starting the API. The API needs the saved artifact.
- Keep feature order identical to the order used during training.
- Only load pickle/joblib artifacts from trusted sources; loading an untrusted
  artifact can execute malicious code.
- The displayed probabilities are model outputs, not guaranteed clinical
  probabilities or medical advice.
