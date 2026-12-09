
import pandas as pd

# Read the CSV dataset
data = pd.read_csv("environmental_data.csv")

# Display first five records
print("FIRST FIVE ROWS")
print(data.head())

# Display dataset dimensions
print("\nDATASET SHAPE")
print(data.shape)

# Calculate average temperature
print("\nAVERAGE TEMPERATURE")
print(data["temperature"].mean())

# Calculate average PM2.5
print("\nAVERAGE PM2.5")
print(data["pm25"].mean())

# Find maximum PM2.5
print("\nHIGHEST PM2.5")
print(data["pm25"].max())

# Check missing values
print("\nMISSING VALUES")
print(data.isnull().sum())


# NUMPY ANALYSIS

import numpy as np

pm25_values = np.array(data["pm25"])

print("\nNUMPY ANALYSIS")
print("PM2.5 Values:", pm25_values)
print("Average:", np.mean(pm25_values))
print("Minimum:", np.min(pm25_values))
print("Maximum:", np.max(pm25_values))
print("Standard Deviation:", np.std(pm25_values))


# MATPLOTLIB VISUALIZATION

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))

plt.plot(
    data["date"],
    data["pm25"],
    marker="o",
    linestyle="-",
    label="PM2.5"
)

plt.title("Environmental PM2.5 Analysis")
plt.xlabel("Date")
plt.ylabel("PM2.5 Level")
plt.xticks(rotation=45)
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig("pm25_graph.png")

plt.show()

print("\nGraph saved successfully!")

print("\nFINAL CHALLENGE")

print("Minimum PM2.5:", np.min(pm25_values))

print("Pollution Level Above 50:", np.sum(pm25_values > 50))

import matplotlib.pyplot as plt
import pandas as pd

# Load environmental dataset
df = pd.read_csv("environmental_data.csv")

# Create PM2.5 line graph
plt.figure(figsize=(10, 5))

plt.plot(df["date"], df["pm25"], marker="o")

plt.title("PM2.5 Air Pollution Analysis")
plt.xlabel("Date")
plt.ylabel("PM2.5 Level")

plt.xticks(rotation=45)
plt.grid(True)

plt.tight_layout()

# Save graph
plt.savefig("pm25_graph.png")

plt.show()

# PM10 Visualization
plt.figure(figsize=(10, 5))

plt.plot(df["date"], df["pm10"], marker="o")

plt.title("PM10 Air Pollution Analysis")
plt.xlabel("Date")
plt.ylabel("PM10 Level")

plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()

plt.savefig("pm10_graph.png")
plt.show()

print("PM10 graph saved successfully!")