
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load existing environmental dataset
data = pd.read_csv("environmental_data.csv")

# Select input features
X = data[["temperature", "humidity", "pm10"]]

# Select target variable
y = data["pm25"]

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict PM2.5 values
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("ENVIRONMENTAL POLLUTION PREDICTION")
print("----------------------------------")
print("Actual PM2.5:", list(y_test))
print("Predicted PM2.5:", predictions.round(2))
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 2))

# Predict for new environmental conditions
new_data = pd.DataFrame({
    "temperature": [28],
    "humidity": [60],
    "pm10": [65]
})

new_prediction = model.predict(new_data)

print("\nNEW ENVIRONMENTAL PREDICTION")
print("Predicted PM2.5:", round(new_prediction[0], 2))


import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))

plt.plot(
    range(len(y_test)),
    list(y_test),
    marker="o",
    label="Actual PM2.5"
)

plt.plot(
    range(len(predictions)),
    predictions,
    marker="s",
    label="Predicted PM2.5"
)

plt.xlabel("Test Data Samples")
plt.ylabel("PM2.5 Level")
plt.title("Actual vs Predicted PM2.5")
plt.legend()
plt.grid(True)

plt.savefig("pm25_prediction_graph.png")
plt.show()

print("Prediction graph saved successfully!")
