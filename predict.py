
import joblib
import numpy as np
from utils import format_prediction


def predict(input_value):
    # Load model
    model = joblib.load("model.pkl")

    # Convert input
    input_array = np.array([[input_value]])

    # Predict
    prediction = model.predict(input_array)[0]

    # Format output
    result = format_prediction(prediction)

    print(result)


if __name__ == "__main__":
    value = float(input("Enter a number: "))
    predict(value)
