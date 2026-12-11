
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Page configuration
st.set_page_config(
    page_title="Environmental Monitoring Dashboard",
    page_icon="🌍",
    layout="wide"
)

# Dashboard title
st.title("🌍 Environmental Monitoring Dashboard")
st.write("Air Quality Analysis and Machine Learning Prediction")

# Load dataset
data = pd.read_csv("environmental_data.csv")

# Pollution classification
def classify_pollution(pm25):
    if pm25 <= 30:
        return "Low"
    elif pm25 <= 50:
        return "Moderate"
    else:
        return "High"

data["pollution_level"] = data["pm25"].apply(classify_pollution)

# Environmental overview

# Environmental Data Insights
st.header("Environmental Data Insights")

highest_pollution = data.loc[data["pm25"].idxmax()]
lowest_pollution = data.loc[data["pm25"].idxmin()]
highest_temperature = data.loc[data["temperature"].idxmax()]

col1, col2, col3 = st.columns(3)

col1.metric(
    "Highest PM2.5",
    f"{highest_pollution['pm25']}",
    f"Date: {highest_pollution['date']}"
)

col2.metric(
    "Lowest PM2.5",
    f"{lowest_pollution['pm25']}",
    f"Date: {lowest_pollution['date']}"
)

col3.metric(
    "Highest Temperature",
    f"{highest_temperature['temperature']} °C",
    f"Date: {highest_temperature['date']}"
)

st.write(
    "Overall Pollution Category:",
    classify_pollution(data["pm25"].mean())
)


# Overall Pollution Risk Indicator
average_pm25 = data["pm25"].mean()

st.header("Overall Pollution Risk")

if average_pm25 <= 30:
    st.success("LOW POLLUTION RISK")
elif average_pm25 <= 50:
    st.warning("MODERATE POLLUTION RISK")
else:
    st.error("HIGH POLLUTION RISK")

st.write(f"Average PM2.5 Level: {average_pm25:.2f}")


col1, col2, col3, col4 = st.columns(4)

col1.metric("Average Temperature", f"{data['temperature'].mean():.2f} °C")
col2.metric("Average Humidity", f"{data['humidity'].mean():.2f}%")
col3.metric("Average PM2.5", f"{data['pm25'].mean():.2f}")
col4.metric("Average PM10", f"{data['pm10'].mean():.2f}")

# Dataset
st.header("Environmental Dataset")
st.dataframe(data, width="stretch")

# Interactive date filter
st.header("Environmental Pollution Trends")

selected_dates = st.multiselect(
    "Select dates to view",
    options=data["date"].tolist(),
    default=data["date"].tolist()
)

filtered_data = data[data["date"].isin(selected_dates)]

# Download filtered environmental data
csv = filtered_data.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Environmental Data",
    data=csv,
    file_name="environmental_report.csv",
    mime="text/csv"
)

# PM2.5 graph
st.subheader("PM2.5 Pollution Trend")

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(
    filtered_data["date"],
    filtered_data["pm25"],
    marker="o",
    label="PM2.5"
)
ax.set_xlabel("Date")
ax.set_ylabel("PM2.5 Level")
ax.tick_params(axis="x", rotation=45)
ax.grid(True)
ax.legend()
st.pyplot(fig)
plt.close(fig)

# PM10 graph
st.subheader("PM10 Pollution Trend")

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(
    filtered_data["date"],
    filtered_data["pm10"],
    marker="s",
    label="PM10"
)
ax.set_xlabel("Date")
ax.set_ylabel("PM10 Level")
ax.tick_params(axis="x", rotation=45)
ax.grid(True)
ax.legend()
st.pyplot(fig)
plt.close(fig)

# Pollution classification
st.header("Pollution Classification")

pollution_counts = data["pollution_level"].value_counts()
st.bar_chart(pollution_counts)


# Machine Learning Model Comparison
st.header("Machine Learning Model Comparison")

comparison_data = pd.read_csv("model_comparison_results.csv")

st.dataframe(comparison_data, width="stretch")

st.subheader("Model Accuracy Comparison (R² Score)")

st.bar_chart(
    comparison_data.set_index("Model")["R2 Score"]
)

st.subheader("Model Error Comparison (MAE)")

st.bar_chart(
    comparison_data.set_index("Model")["MAE"]
)

# Machine Learning prediction

# Prediction History
st.header("Prediction History")

history_file = "prediction_history.csv"

if "prediction_history" not in st.session_state:
    try:
        st.session_state.prediction_history = pd.read_csv(history_file)
    except FileNotFoundError:
        st.session_state.prediction_history = pd.DataFrame(
            columns=[
                "Temperature",
                "Humidity",
                "PM10",
                "Predicted PM2.5",
                "Pollution Category"
            ]
        )


# Model Evaluation
st.header("Pollution Classification Model Evaluation")

st.write("Confusion Matrix")

st.image(
    "pollution_confusion_matrix.png",
    caption="Pollution Classification Confusion Matrix",
    width=600
)


X = data[["temperature", "humidity", "pm10"]]
y = data["pm25"]

model = LinearRegression()
model.fit(X, y)

st.write("Enter new environmental conditions:")

temperature = st.number_input(
    "Temperature (°C)", min_value=0.0, value=28.0
)

humidity = st.number_input(
    "Humidity (%)", min_value=0.0, max_value=100.0, value=60.0
)

pm10 = st.number_input(
    "PM10 Level", min_value=0.0, value=65.0
)

if st.button("Predict PM2.5"):
    new_data = pd.DataFrame({
        "temperature": [temperature],
        "humidity": [humidity],
        "pm10": [pm10]
    })

    prediction = model.predict(new_data)[0]

    st.success(f"Predicted PM2.5: {prediction:.2f}")

    category = classify_pollution(prediction)
    st.info(f"Predicted Pollution Category: {category}")
    
    new_record = pd.DataFrame([{
        "Temperature": temperature,
        "Humidity": humidity,
        "PM10": pm10,
        "Predicted PM2.5": round(prediction, 2),
        "Pollution Category": category
    }])

    st.session_state.prediction_history = pd.concat(
        [st.session_state.prediction_history, new_record],
        ignore_index=True
    )

    st.session_state.prediction_history.to_csv(
        history_file, index=False
    )


# PDF Environmental Analysis Report
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from io import BytesIO

def generate_pdf_report():
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)

    pdf.setTitle("Environmental Analysis Report")

    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(50, 800, "Environmental Monitoring Report")

    pdf.setFont("Helvetica", 12)
    pdf.drawString(50, 765, "Environmental Data Analysis")

    pdf.drawString(50, 720, f"Average Temperature: {data['temperature'].mean():.2f} C")
    pdf.drawString(50, 695, f"Average Humidity: {data['humidity'].mean():.2f}%")
    pdf.drawString(50, 670, f"Average PM2.5: {data['pm25'].mean():.2f}")
    pdf.drawString(50, 645, f"Average PM10: {data['pm10'].mean():.2f}")

    pdf.drawString(50, 605, "Pollution Classification:")

    y = 580
    for category, count in pollution_counts.items():
        pdf.drawString(70, y, f"{category}: {count} days")
        y -= 25

    pdf.drawString(50, 520, f"Overall Pollution Risk: {classify_pollution(data['pm25'].mean())}")

    pdf.drawString(50, 480, "Report generated using Environmental Monitoring Dashboard.")

    pdf.save()
    buffer.seek(0)

    return buffer.getvalue()


st.header("Download Environmental PDF Report")

pdf_file = generate_pdf_report()

st.download_button(
    label="Download PDF Report",
    data=pdf_file,
    file_name="Environmental_Analysis_Report.pdf",
    mime="application/pdf"
)


# Display saved predictions
st.subheader("Previous Predictions")

st.dataframe(
    st.session_state.prediction_history,
    width="stretch"
)
