# utils.py
import numpy as np

def generate_sample_data():
    X = np.array([[1], [2], [3], [4], [5]])
    y = np.array([5, 7, 9, 11, 13])
    return X, y


def format_prediction(value):
    return f"Predicted value is: {value:.2f}"
