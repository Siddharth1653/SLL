import numpy as np

# Sigmoid function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Derivative
def derivative(x):
    return x * (1 - x)

# Input and Output
X = np.array([[0,0],
              [0,1],
              [1,0],
              [1,1]])

Y = np.array([[0],
              [1],
              [1],
              [0]])

# Initialize weights
w1 = np.random.rand(2,2)
w2 = np.random.rand(2,1)

# Training
for i in range(10000):

    # Feed Forward
    hidden = sigmoid(np.dot(X, w1))
    output = sigmoid(np.dot(hidden, w2))

    # Back Propagation
    error = Y - output

    d_output = error * derivative(output)
    d_hidden = d_output.dot(w2.T) * derivative(hidden)

    # Update weights
    w2 += hidden.T.dot(d_output)
    w1 += X.T.dot(d_hidden)

# Final Output
print(output)