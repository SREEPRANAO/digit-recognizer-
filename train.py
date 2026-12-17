"""Train and compare three models that recognize handwritten digits."""
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save charts to files without opening a window
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

IMAGES = Path("images")


def load_data():
    """Return train and test splits of the 8x8 digit images."""
    digits = load_digits()
    X = digits.data / 16.0  # scale pixel values to the 0-1 range
    return train_test_split(
        X, digits.target, test_size=0.2, random_state=42, stratify=digits.target
    )


def plot_samples():
    digits = load_digits()
    fig, axes = plt.subplots(2, 5, figsize=(8, 3.5))
    for ax, image, label in zip(axes.flat, digits.images, digits.target):
        ax.imshow(image, cmap="gray_r")
        ax.set_title(f"Label: {label}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(IMAGES / "samples.png", dpi=120)
    plt.close(fig)


def main():
    IMAGES.mkdir(exist_ok=True)
    X_train, X_test, y_train, y_test = load_data()

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=3),
        "Support Vector Machine": SVC(C=10),
    }

    # Choose the model using only the training data (5-fold cross-validation),
    # so the test set stays unseen until the very end.
    scores = {}
    for name, model in models.items():
        scores[name] = cross_val_score(model, X_train, y_train, cv=5).mean()
        print(f"{name:24s} cross-validation accuracy: {scores[name]:.2%}")

    best_name = max(scores, key=scores.get)
    best = models[best_name].fit(X_train, y_train)
    predictions = best.predict(X_test)
    print(f"\nBest model: {best_name}")
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.2%}")

    ConfusionMatrixDisplay.from_predictions(y_test, predictions, cmap="Blues")
    plt.title(f"Confusion matrix: {best_name}")
    plt.tight_layout()
    plt.savefig(IMAGES / "confusion_matrix.png", dpi=120)
    plt.close()

    plot_samples()
    joblib.dump(best, "model.joblib")
    print("Saved model.joblib and charts in images/")


if __name__ == "__main__":
    main()
