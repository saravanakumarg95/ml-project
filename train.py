from sklearn.linear_model import LinearRegression
import joblib
from utils import generate_sample_data


def train_model():
    # Load data
    X, y = generate_sample_data()

    # Create model
    model = LinearRegression()

    # Train model
    model.fit(X, y)

    
    joblib.dump(model, "model.pkl")

    print("Model trained and saved as model.pkl")


if __name__ == "__main__":
    train_model()
