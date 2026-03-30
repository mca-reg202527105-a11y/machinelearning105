# train.py

from sklearn.linear_model import LinearRegression
import numpy as np

# Sample training data
X = np.array([[2], [4], [6], [8], [10]])
y = np.array([4, 8, 12, 16, 20])

# Create and train model
model = LinearRegression()
model.fit(X, y)

# Predict output for new value
prediction = model.predict([[12]])

print("Predicted output for input 12 is:", prediction[0])