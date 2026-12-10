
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

# CORRELATION ANALYSIS

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("environmental_data.csv")

print("\nENVIRONMENTAL DATA")
print(df.head())

print("\nCORRELATION MATRIX")
correlation = df[['temperature', 'humidity', 'pm25', 'pm10']].corr()

print(correlation)

# CORRELATION HEATMAP

correlation = df[['temperature', 'humidity', 'pm25', 'pm10']].corr()

plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)

plt.title("Environmental Data Correlation Heatmap")
plt.savefig("correlation_heatmap.png")

plt.show()

print("Correlation heatmap saved successfully!")

# CORRELATION INTERPRETATION

print("\nCORRELATION INTERPRETATION")

print("Temperature and Humidity:",
      round(correlation.loc['temperature', 'humidity'], 2))

print("Temperature and PM2.5:",
      round(correlation.loc['temperature', 'pm25'], 2))

print("Temperature and PM10:",
      round(correlation.loc['temperature', 'pm10'], 2))

print("Humidity and PM2.5:",
      round(correlation.loc['humidity', 'pm25'], 2))

print("PM2.5 and PM10:",
      round(correlation.loc['pm25', 'pm10'], 2))

print("\nAnalysis completed successfully!")


# DAY 4 - TIME SERIES ANALYSIS

# Convert date column into datetime format
df['date'] = pd.to_datetime(df['date'])

# Create time series graph
plt.figure(figsize=(10, 6))

plt.plot(
    df['date'],
    df['pm25'],
    marker='o',
    label='PM2.5'
)

plt.plot(
    df['date'],
    df['pm10'],
    marker='s',
    label='PM10'
)

plt.title("Daily Air Pollution Trends")
plt.xlabel("Date")
plt.ylabel("Pollution Level")
plt.legend()
plt.grid(True)

plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("pollution_trend.png")

plt.show()

print("Pollution trend graph saved successfully!")


# DAY 5 - STATISTICAL ANALYSIS

import numpy as np

print("\nSTATISTICAL ANALYSIS")

print("PM2.5 Median:", df['pm25'].median())

print("PM2.5 Mode:", df['pm25'].mode().tolist())

print("PM2.5 Variance:", df['pm25'].var())

print("PM2.5 25th Percentile:",
      np.percentile(df['pm25'], 25))

print("PM2.5 75th Percentile:",
      np.percentile(df['pm25'], 75))

print("\nSTATISTICAL SUMMARY")
print(df[['temperature', 'humidity', 'pm25', 'pm10']].describe())


# OUTLIER DETECTION USING IQR

print("\nOUTLIER DETECTION")

Q1 = df['pm25'].quantile(0.25)
Q3 = df['pm25'].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

outliers = df[
    (df['pm25'] < lower_limit) |
    (df['pm25'] > upper_limit)
]

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)

print("Lower Limit:", lower_limit)
print("Upper Limit:", upper_limit)

print("Detected Outliers:")
print(outliers[['date', 'pm25']])

print("\nOutlier Analysis Completed!")

