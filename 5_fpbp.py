import numpy as np

# Input and output
X = np.array([[0,0],
              [0,1],
              [1,0],
              [1,1]])

Y = np.array([[0],
              [1],
              [1],
              [0]])

# Random weights
w1 = np.random.rand(2,2)
w2 = np.random.rand(2,1)

# Sigmoid function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Derivative
def derivative(x):
    return x * (1 - x)

# Training
for i in range(10000):

    # Forward Propagation
    hidden = sigmoid(np.dot(X, w1))
    output = sigmoid(np.dot(hidden, w2))

    # Back Propagation
    error = Y - output
    d_output = error * derivative(output)

    hidden_error = d_output.dot(w2.T)
    d_hidden = hidden_error * derivative(hidden)

    # Update weights
    w2 += hidden.T.dot(d_output)
    w1 += X.T.dot(d_hidden)

# Output
print("Final Output:")
print(output)