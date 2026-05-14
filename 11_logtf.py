import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import numpy as np

# Input and Output data
X = np.array([[0,0],
              [0,1],
              [1,0],
              [1,1]])

Y = np.array([[0],
              [1],
              [1],
              [1]])

# Create Neural Network
model = Sequential([
    Dense(1, activation='sigmoid', input_dim=2)
])

# Compile model
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Train model
model.fit(X, Y, epochs=100, verbose=0)

# Evaluate model
loss, accuracy = model.evaluate(X, Y, verbose=0)

print("Accuracy:", accuracy)

# Prediction
print(model.predict(X))