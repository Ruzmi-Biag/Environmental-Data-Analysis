
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("environmental_data.csv")

# Create pollution categories
def classify_pollution(pm25):
    if pm25 <= 30:
        return "Low"
    elif pm25 <= 50:
        return "Moderate"
    else:
        return "High"

data["pollution_level"] = data["pm25"].apply(classify_pollution)

# Select input features
X = data[["temperature", "humidity", "pm10"]]

# Select target
y = data["pollution_level"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=42
)
# Train model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, predictions)

print("POLLUTION CLASSIFICATION RESULTS")
print("--------------------------------")
print("Actual categories:", list(y_test))
print("Predicted categories:", list(predictions))

from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    labels=["Low", "Moderate", "High"],
    cmap="Blues"
)

plt.title("Pollution Classification Confusion Matrix")
plt.tight_layout()
plt.savefig("pollution_confusion_matrix.png")
plt.show()

print("Confusion matrix saved successfully!")


print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

# Predict new environmental conditions
new_data = pd.DataFrame({
    "temperature": [28],
    "humidity": [60],
    "pm10": [65]
})

result = model.predict(new_data)

print("\nNEW POLLUTION PREDICTION")
print("Predicted category:", result[0])
