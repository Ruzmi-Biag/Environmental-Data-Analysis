
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
data = pd.read_csv("environmental_data.csv")

# Features and target
X = data[["temperature", "humidity", "pm10"]]
y = data["pm25"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=42
)

# Models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=42
    )
}

# Compare models
results = []

for name, model in models.items():
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": round(mae, 2),
        "R2 Score": round(r2, 2)
    })

# Display results
results_df = pd.DataFrame(results)

print("\nMODEL PERFORMANCE COMPARISON")
print("--------------------------------")
print(results_df.to_string(index=False))

results_df.to_csv("model_comparison_results.csv", index=False)

print("\nComparison results saved successfully!")
