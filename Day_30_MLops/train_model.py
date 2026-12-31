from pathlib import Path
import joblib

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "breast_cancer_model.pkl"

def main():
    # Load the real-world Breast Cancer Wisconsin Diagnostic dataset.
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data
    y = dataset.target

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))
    print("Classification report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=dataset.target_names,
        zero_division=0,
    ))

    # Save the model and the metadata required by the prediction API.
    artifact = {
        "model": model,
        "feature_names": list(X.columns),
        "target_names": list(dataset.target_names),
        "target_description": {
            0: "malignant",
            1: "benign",
        },
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"Saved model artifact to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
