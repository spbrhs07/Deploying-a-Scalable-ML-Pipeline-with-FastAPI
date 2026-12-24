import numpy as np
from sklearn.ensemble import RandomForestClassifier
from ml.model import compute_model_metrics, inference, train_model

# Generate synthetic data for testing
def make_data():
    """
    Return a small synthetic binary classification dataset
    """
    rng = np.random.default_rng(seed=42)
    X = rng.normal(size=(20, 4))
    y = np.array([0, 1] * 10)
    return X, y

# TODO: implement the first test. Change the function name and input as needed
def test_train_model():
    """
    train_model should return a RandomForestClassifier
    """
    X, y = make_data()
    model = train_model(X, y)
    assert isinstance(model, RandomForestClassifier)

# TODO: implement the second test. Change the function name and input as needed
def test_inference():
    """
    inference should return predictions from the model
    """
    X, y = make_data()
    model = train_model(X, y)
    preds = inference(model, X)
    assert len(preds) == len(y)
    assert set(preds).issubset({0, 1})

# TODO: implement the third test. Change the function name and input as needed
def test_compute_model_metrics():
    """
    compute_model_metrics should return precision, recall, and fbeta
    """
    X, y = make_data()
    model = train_model(X, y)
    preds = inference(model, X)
    precision, recall, fbeta = compute_model_metrics(y, preds)
    assert 0 <= precision <= 1
    assert 0 <= recall <= 1
    assert 0 <= fbeta <= 1