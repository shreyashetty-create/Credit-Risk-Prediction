import numpy as np


class ScratchLogisticRegression:

    def __init__(self, learning_rate=0.01, epochs=1000):
        self.learning_rate = learning_rate
        self.epochs = epochs

        self.weights = None
        self.bias = None

        self.loss_history = []

    # -----------------------------------------
    # 1. SIGMOID FUNCTION
    # -----------------------------------------

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    # -----------------------------------------
    # 2. BINARY CROSS-ENTROPY LOSS
    # -----------------------------------------

    def compute_loss(self, y, y_pred):

        # Prevent log(0)
        epsilon = 1e-15

        y_pred = np.clip(
            y_pred,
            epsilon,
            1 - epsilon
        )

        loss = -np.mean(
            y * np.log(y_pred)
            +
            (1 - y) * np.log(1 - y_pred)
        )

        return loss

    # -----------------------------------------
    # 3. TRAIN MODEL
    # -----------------------------------------

    def fit(self, X, y):

        # Number of training examples
        m = X.shape[0]

        # Number of features
        n = X.shape[1]

        # Initialize weights and bias
        self.weights = np.zeros(n)
        self.bias = 0.0

        self.loss_history = []

        # Gradient Descent
        for epoch in range(self.epochs):

            # ---------------------------------
            # Forward propagation
            # ---------------------------------

            # z = Xw + b
            z = np.dot(X, self.weights) + self.bias

            # Convert z into probability
            y_pred = self.sigmoid(z)

            # ---------------------------------
            # Calculate loss
            # ---------------------------------

            loss = self.compute_loss(y, y_pred)

            self.loss_history.append(loss)

            # ---------------------------------
            # Calculate gradients
            # ---------------------------------

            # dL/dw
            dw = (1 / m) * np.dot(
                X.T,
                (y_pred - y)
            )

            # dL/db
            db = (1 / m) * np.sum(
                y_pred - y
            )

            # ---------------------------------
            # Update weights and bias
            # ---------------------------------

            self.weights = (
                self.weights
                -
                self.learning_rate * dw
            )

            self.bias = (
                self.bias
                -
                self.learning_rate * db
            )

    # -----------------------------------------
    # 4. PREDICT PROBABILITY
    # -----------------------------------------

    def predict_proba(self, X):

        z = np.dot(X, self.weights) + self.bias

        return self.sigmoid(z)

    # -----------------------------------------
    # 5. PREDICT CLASS
    # -----------------------------------------

    def predict(self, X, threshold=0.5):

        probabilities = self.predict_proba(X)

        return (probabilities >= threshold).astype(int)



import numpy as np


class ScratchLogisticRegression:

    def __init__(self, learning_rate=0.01, epochs=1000):
        self.learning_rate = learning_rate
        self.epochs = epochs

        self.weights = None
        self.bias = None
        self.loss_history = []

    # Sigmoid activation
    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    # Binary Cross-Entropy Loss
    def compute_loss(self, y, y_pred):

        epsilon = 1e-15

        y_pred = np.clip(
            y_pred,
            epsilon,
            1 - epsilon
        )

        loss = -np.mean(
            y * np.log(y_pred)
            + (1 - y) * np.log(1 - y_pred)
        )

        return loss

    # Gradient Descent Training
    def fit(self, X, y):

        m, n = X.shape

        # Initialize parameters
        self.weights = np.zeros(n)
        self.bias = 0.0

        self.loss_history = []

        for epoch in range(self.epochs):

            # Forward propagation
            z = np.dot(X, self.weights) + self.bias

            # Probability
            y_pred = self.sigmoid(z)

            # Loss
            loss = self.compute_loss(y, y_pred)

            self.loss_history.append(loss)

            # Gradients
            dw = (1 / m) * np.dot(
                X.T,
                y_pred - y
            )

            db = (1 / m) * np.sum(
                y_pred - y
            )

            # Parameter update
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    # Probability prediction
    def predict_proba(self, X):

        z = np.dot(X, self.weights) + self.bias

        return self.sigmoid(z)

    # Class prediction
    def predict(self, X, threshold=0.5):

        probabilities = self.predict_proba(X)

        return (probabilities >= threshold).astype(int)