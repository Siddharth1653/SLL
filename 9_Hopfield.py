import numpy as np

# 4 vectors
v1 = np.array([1, -1, 1, -1])
v2 = np.array([-1, 1, -1, 1])
v3 = np.array([1, 1, -1, -1])
v4 = np.array([-1, -1, 1, 1])

vectors = [v1, v2, v3, v4]

# Initialize weight matrix
W = np.zeros((4,4))

# Store vectors
for v in vectors:
    W += np.outer(v, v)

# Remove self-connections
np.fill_diagonal(W, 0)

# Display weight matrix
print("Weight Matrix:\n")
print(W)