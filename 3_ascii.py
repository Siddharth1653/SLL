import numpy as np

# Input numbers from 0 to 9
numbers = np.array([0,1,2,3,4,5,6,7,8,9])

# Target output
# Even = 1 , Odd = 0
target = np.array([1,0,1,0,1,0,1,0,1,0])

# Initialize weight and bias
weight = 0
bias = 0
learning_rate = 0.1

# Step activation function
def activation(x):
    if x >= 0:
        return 1
    else:
        return 0

# Training Perceptron
for epoch in range(20):
    print("Epoch :", epoch+1)

    for i in range(len(numbers)):

        x = numbers[i]
        y = target[i]

        # Net input
        net = weight*x + bias

        # Predicted output
        output = activation(net)

        # Error
        error = y - output

        # Update weight and bias
        weight = weight + learning_rate * error * x
        bias = bias + learning_rate * error

        print("Input =", x,
              "Target =", y,
              "Output =", output,
              "Error =", error)

# Testing
print("\nTesting Perceptron")
for i in range(len(numbers)):
    net = weight*numbers[i] + bias
    output = activation(net)

    if output == 1:
        print(numbers[i], "is Even")
    else:
        print(numbers[i], "is Odd")