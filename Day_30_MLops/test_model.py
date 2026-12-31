from sklearn.datasets import load_breast_cancer
from model import predict_cancer

# Use one real row from the dataset to test the saved model.
dataset = load_breast_cancer(as_frame=True)
sample_features = dataset.data.iloc[0].tolist()

result = predict_cancer(sample_features)
print("Prediction result:")
print(result)
