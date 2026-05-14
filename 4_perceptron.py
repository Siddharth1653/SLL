import numpy as np
import matplotlib.pyplot as plt

# Input data
X = np.array([
    [0,0],
    [0,1],
    [1,0],
    [1,1]
])

# Target output for AND gate
y = np.array([0,0,0,1])

# Initialize weights and bias
w = np.zeros(2)
b = 0
lr = 0.1

# Step activation function
def activation(z):
    if z >= 0:
        return 1
    else:
        return 0

# Training perceptron
epochs = 10

for epoch in range(epochs):

    for i in range(len(X)):

        z = np.dot(X[i], w) + b
        output = activation(z)

        error = y[i] - output

        # Perceptron learning law
        w = w + lr * error * X[i]
        b = b + lr * error

print("Final Weights:", w)
print("Final Bias:", b)

# Plot decision regions
##x1 = np.linspace(-0.5, 1.5, 100)
#x2 = np.linspace(-0.5, 1.5, 100)

#xx1, xx2 = np.meshgrid(x1, x2)

#Z = w[0]*xx1 + w[1]*xx2 + b
##Z = np.where(Z >= 0, 1, 0)

# Plot regions
#plt.contourf(xx1, xx2, Z, alpha=0.5)

# Plot training points
for i in range(len(X)):
    if y[i] == 0:
        plt.scatter(X[i][0], X[i][1], color='red', marker='o', s=100)
    else:
        plt.scatter(X[i][0], X[i][1], color='blue', marker='x', s=100)

#plt.xlabel("Input X1")
#plt.ylabel("Input X2")
#plt.title("Perceptron Decision Regions for AND Gate")

plt.grid()
plt.show()