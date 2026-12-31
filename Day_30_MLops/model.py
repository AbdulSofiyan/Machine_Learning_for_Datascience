from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "breast_cancer_model.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model artifact not found at {MODEL_PATH}. "
        "Run 'python train_model.py' first."
    )

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
feature_names = artifact["feature_names"]
target_names = artifact["target_names"]

def predict_cancer(features):
    """Return a prediction and class probabilities for 30 numeric features."""
    if len(features) != len(feature_names):
        raise ValueError(
            f"Expected {len(feature_names)} features, received {len(features)}."
        )

    input_frame = pd.DataFrame([features], columns=feature_names)
    prediction = int(model.predict(input_frame)[0])
    probabilities = model.predict_proba(input_frame)[0]

    return {
        "prediction": prediction,
        "predicted_class": target_names[prediction],
        "probabilities": {
            target_names[index]: float(probabilities[index])
            for index in range(len(target_names))
        },
        "note": "Educational demonstration only; not for medical diagnosis.",
    }
