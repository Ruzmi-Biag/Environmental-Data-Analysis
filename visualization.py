
import pandas as pd
import matplotlib.pyplot as plt

# Load environmental dataset
df = pd.read_csv("environmental_data.csv")

# Convert date column
df["date"] = pd.to_datetime(df["date"])

# Create pollution comparison chart
plt.figure(figsize=(10, 5))

plt.plot(df["date"], df["pm25"], marker="o", label="PM2.5")
plt.plot(df["date"], df["pm10"], marker="s", label="PM10")

plt.title("PM2.5 vs PM10 Pollution Comparison")
plt.xlabel("Date")
plt.ylabel("Pollution Level")
plt.legend()
plt.grid(True)

plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("pollution_comparison.png")
plt.show()

print("Pollution comparison graph saved successfully!")


import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("environmental_data.csv")

# Create temperature and humidity chart
plt.figure(figsize=(10, 5))

plt.plot(df["date"], df["temperature"],
         marker="o", label="Temperature")

plt.plot(df["date"], df["humidity"],
         marker="s", label="Humidity")

plt.title("Temperature and Humidity Analysis")
plt.xlabel("Date")
plt.ylabel("Values")
plt.legend()
plt.grid(True)

plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("temperature_humidity.png")
plt.show()

print("Temperature and humidity graph saved successfully!")


# PM2.5 POLLUTION CLASSIFICATION

def classify_pollution(value):
    if value < 30:
        return "Low"
    elif value <= 50:
        return "Moderate"
    else:
        return "High"

df["pollution_level"] = df["pm25"].apply(classify_pollution)

print("\nPOLLUTION CLASSIFICATION")
print(df[["date", "pm25", "pollution_level"]])

print("\nPOLLUTION CATEGORY COUNT")
print(df["pollution_level"].value_counts())

print("\nPollution classification completed!")


# POLLUTION CATEGORY BAR CHART

category_counts = df["pollution_level"].value_counts()

plt.figure(figsize=(8, 5))

category_counts.plot(kind="bar")

plt.title("Number of Days in Each Pollution Category")
plt.xlabel("Pollution Category")
plt.ylabel("Number of Days")

plt.grid(axis="y")
plt.tight_layout()

plt.savefig("pollution_category_chart.png")
plt.show()

print("Pollution category chart saved successfully!")


# ENVIRONMENTAL INSIGHTS REPORT

print("\n========== ENVIRONMENTAL INSIGHTS REPORT ==========")

print("Total Days Analyzed:", len(df))

print("Average Temperature:",
      round(df["temperature"].mean(), 2))

print("Average Humidity:",
      round(df["humidity"].mean(), 2))

print("Average PM2.5:",
      round(df["pm25"].mean(), 2))

print("Average PM10:",
      round(df["pm10"].mean(), 2))

print("Highest PM2.5:",
      df["pm25"].max())

print("Highest PM10:",
      df["pm10"].max())

print("\nPollution Category Summary:")
print(df["pollution_level"].value_counts())

print("\nEnvironmental report completed!")


# SAVE ENVIRONMENTAL REPORT

with open("environmental_report.txt", "w") as file:

    file.write("ENVIRONMENTAL DATA ANALYSIS REPORT\n")
    file.write("=================================\n\n")

    file.write(f"Total Days Analyzed: {len(df)}\n")

    file.write(f"Average Temperature: {df['temperature'].mean():.2f}\n")

    file.write(f"Average Humidity: {df['humidity'].mean():.2f}\n")

    file.write(f"Average PM2.5: {df['pm25'].mean():.2f}\n")

    file.write(f"Average PM10: {df['pm10'].mean():.2f}\n")

    file.write(f"Highest PM2.5: {df['pm25'].max()}\n")

    file.write(f"Highest PM10: {df['pm10'].max()}\n")

    file.write("\nPOLLUTION CATEGORY SUMMARY\n")

    file.write(df["pollution_level"].value_counts().to_string())

print("Environmental report saved successfully!")
