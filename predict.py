"""Show the saved model's guess for one random test image."""
import random
from pathlib import Path

import joblib

from train import load_data


def main():
    if not Path("model.joblib").exists():
        raise SystemExit("No model found. Run 'python train.py' first.")
    model = joblib.load("model.joblib")
    _, X_test, _, y_test = load_data()
    i = random.randrange(len(X_test))

    for row in X_test[i].reshape(8, 8):
        print("".join(" .:-=+*#@"[int(p * 8)] * 2 for p in row))

    print(f"\nModel says: {model.predict([X_test[i]])[0]}")
    print(f"Correct answer: {y_test[i]}")


if __name__ == "__main__":
    main()
