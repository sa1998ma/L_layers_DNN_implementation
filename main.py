import numpy as np


# Activation functions and derivative
# sigmoid
def sigmoid(Z):
    return 1 / (1 + np.exp(-Z))


def sigmoid_derivated(Z):
    a = sigmoid(Z)
    return a * (1 - a)


# relu
def relu(Z):
    return np.maximum(0, Z)


def relu_derivative(Z):
    return (Z > 0).astype(float)


# softmax
def softmax(Z):
    Z_shifted = Z - np.max(Z, axis=0, keepdims=True)
    exp_Z = np.exp(Z_shifted)
    return exp_Z / np.sum(exp_Z, axis=0, keepdims=True)


# initializing parameters:
def initialize_parameters(layers):
    W = {}
    b = {}
    L = len(layers) - 1
    for l in range(1, L + 1):
        W[l] = np.random.randn(layers[l], layers[l - 1])
        b[l] = np.zeros((layers[l], 1))
        # print(f"W[{l}] shape:", W[l].shape)
        # print(f"b[{l}] shape:", b[l].shape)
    return W, b


# forward propagation
def forward_propagation(X, W, b):
    L = len(W)
    A = {}
    Z = {}
    A[0] = X
    for l in range(1, L + 1):
        # Z
        Z[l] = np.dot(W[l], A[l - 1]) + b[l]
        # activation
        if l == L:
            A[l] = softmax(Z[l])
        else:
            A[l] = relu(Z[l])

        # print(f"Layer {l}: Z shape = {Z[l].shape}, A shape = {A[l].shape}")
    return A, Z


# loss
def loss(A_L, Y):
    m = Y.shape[1]
    loss = -np.sum(Y * np.log(A_L)) / m
    return loss


# backward propagation
def backward_propagation(A, Z, W, Y):
    L = len(W)
    m = Y.shape[1]

    dW = {}
    db = {}
    dA = {}

    # last layer
    dZ = A[L] - Y
    dW[L] = np.dot(dZ, A[L - 1].T) / m
    db[L] = np.sum(dZ, axis=1, keepdims=True) / m
    dA[L - 1] = np.dot(W[L].T, dZ)

    # hidden layers
    for l in reversed(range(1, L)):
        dZ = dA[l] * relu_derivative(Z[l])
        dW[l] = np.dot(dZ, A[l - 1].T) / m
        db[l] = np.sum(dZ, axis=1, keepdims=True) / m
        if l > 1:
            dA[l - 1] = np.dot(W[l].T, dZ)

    return dW, db


def update_parameters_gradient_descent(W, b, dW, db, learning_rate):
    L = len(W)
    for l in range(1, L + 1):
        W[l] -= learning_rate * dW[l]
        b[l] -= learning_rate * db[l]
    return W, b


# Load MNIST
data = np.load('mnist.npz', allow_pickle=True)
x_train = data['x_train']
y_train = data['y_train']
x_test = data['x_test']
y_test = data['y_test']

# Reshape 28x28 -> 784
x_train = x_train.reshape(x_train.shape[0], 28 * 28).T  # (784, m)
x_test = x_test.reshape(x_test.shape[0], 28 * 28).T

# Normalize
x_train = x_train / 255.0
x_test = x_test / 255.0

# One-hot encoding
num_classes = len(np.unique(y_train))
Y_train = np.zeros((num_classes, y_train.shape[0]))
Y_train[y_train, np.arange(y_train.shape[0])] = 1
Y_test = np.zeros((num_classes, y_test.shape[0]))
Y_test[y_test, np.arange(y_test.shape[0])] = 1

# Initialize
layers = [784, 64, 32, num_classes]  # input, hidden1, hidden2, output
learning_rate = 0.01
epochs = 50

W, b = initialize_parameters(layers)

# Training loop
for epoch in range(1, epochs + 1):
    A, Z = forward_propagation(x_train, W, b)
    current_loss = loss(A[len(layers) - 1], Y_train)
    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss: {current_loss:.4f}")
    dW, db = backward_propagation(A, Z, W, Y_train)
    W, b = update_parameters_gradient_descent(W, b, dW, db, learning_rate)

# Test prediction
x_new = x_test[:, 0:1]
A_test, Z_test = forward_propagation(x_new, W, b)
predicted_label = np.argmax(A_test[len(layers) - 1])
print("Predicted label for first test image:", predicted_label)
