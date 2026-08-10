import numpy as np
import sys
import os

# Add project root to Python path
sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

from src.math_engine import ScratchLogisticRegression


def test_logistic_regression_reduces_loss():

    # Simple dummy dataset
    X = np.array([
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 5],
        [5, 6],
        [6, 7]
    ], dtype=float)

    y = np.array([0, 0, 0, 1, 1, 1])

    # Create model
    model = ScratchLogisticRegression(
        learning_rate=0.01,
        epochs=100
    )

    # Train the model
    model.fit(X, y)

    # Get first and final loss
    initial_loss = model.loss_history[0]
    final_loss = model.loss_history[-1]

    print("\nInitial Loss:", initial_loss)
    print("Final Loss:", final_loss)

    # Loss should decrease after training
    assert final_loss < initial_loss