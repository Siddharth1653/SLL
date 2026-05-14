import numpy as np

# ---------------- Activation Function ----------------
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# ---------------- Training Data (XOR) ----------------
X = np.array([[0,0],
              [0,1],
              [1,0],
              [1,1]])

Y = np.array([[0],
              [1],
              [1],
              [0]])

# ---------------- Initialize Weights ----------------
np.random.seed(1)
W1 = np.random.rand(2, 2)   # Input → Hidden
W2 = np.random.rand(2, 1)   # Hidden → Output

b1 = np.zeros((1, 2))
b2 = np.zeros((1, 1))

learning_rate = 0.5
epochs = 10000

# ---------------- Training ----------------
for epoch in range(epochs):

    # ----- Forward Propagation -----
    hidden_input = np.dot(X, W1) + b1
    hidden_output = sigmoid(hidden_input)

    final_input = np.dot(hidden_output, W2) + b2
    output = sigmoid(final_input)

    # ----- Error -----
    error = Y - output

    # ----- Backpropagation -----
    d_output = error * sigmoid_derivative(output)

    error_hidden = d_output.dot(W2.T)
    d_hidden = error_hidden * sigmoid_derivative(hidden_output)

    # ----- Update Weights -----
    W2 += hidden_output.T.dot(d_output) * learning_rate
    W1 += X.T.dot(d_hidden) * learning_rate

    b2 += np.sum(d_output, axis=0, keepdims=True) * learning_rate
    b1 += np.sum(d_hidden, axis=0, keepdims=True) * learning_rate

# ---------------- Output ----------------
print("Final Output after Training:\n")
print(output)
