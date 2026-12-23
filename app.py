
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
from datetime import datetime

# Load model
package = joblib.load("predictive_maintenance_final.pkl")
model = package["model"]
threshold = package["threshold"]
features = package["features"]

# Page settings
st.set_page_config(
    page_title="AI Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

# Prediction history
if "history" not in st.session_state:
    st.session_state.history = []

# Header
st.title("⚙️ AI Predictive Maintenance")
st.caption("Machine Failure Prediction | Random Forest ML Model")

st.divider()

# Sidebar
st.sidebar.header("About Project")
st.sidebar.write("AI-powered machine failure prediction using sensor data.")
st.sidebar.write("Model: Random Forest")
st.sidebar.write(f"Risk threshold: {threshold:.0%}")

# Machine input
st.subheader("🛠️ Machine Sensor Details")

col1, col2, col3 = st.columns(3)

with col1:
    machine_type = st.selectbox("Machine Type", ["H", "L", "M"])
    air_temp = st.number_input("Air Temperature (K)", 295.0, 305.0, 300.0)

with col2:
    process_temp = st.number_input("Process Temperature (K)", 305.0, 314.0, 310.0)
    speed = st.number_input("Rotational Speed (rpm)", 1000, 3000, 1500)

with col3:
    torque = st.number_input("Torque (Nm)", 3.0, 80.0, 40.0)
    tool_wear = st.number_input("Tool Wear (min)", 0, 260, 100)

# Prediction
if st.button("🔍 Predict Machine Failure", type="primary"):

    input_data = {
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
        "Type_L": int(machine_type == "L"),
        "Type_M": int(machine_type == "M")
    }

    input_df = pd.DataFrame([input_data])[features]

    probability = float(model.predict_proba(input_df)[0][1])
    prediction = int(probability >= threshold)

    result = {
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Machine Type": machine_type,
        "Failure Probability (%)": round(probability * 100, 2),
        "Prediction": "Failure Risk" if prediction else "Normal"
    }

    st.session_state.history.append(result)

    st.divider()
    st.subheader("📊 Machine Health Overview")

    metric1, metric2, metric3 = st.columns(3)

    with metric1:
        st.metric("Failure Probability", f"{probability * 100:.2f}%")

    with metric2:
        st.metric("Risk Threshold", f"{threshold * 100:.0f}%")

    with metric3:
        st.metric("Machine Status", "At Risk" if prediction else "Normal")

    if prediction:
        st.error("⚠️ Failure risk detected. Please inspect the machine.")
    else:
        st.success("✅ Machine is predicted to be Normal.")

    # Risk gauge
    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        title={"text": "Failure Risk Gauge"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "darkorange"},
            "steps": [
                {"range": [0, threshold * 100], "color": "lightgreen"},
                {"range": [threshold * 100, 100], "color": "mistyrose"}
            ]
        }
    ))

    st.plotly_chart(gauge, use_container_width=True)

# Prediction history
st.divider()
st.subheader("📋 Prediction History")

if st.session_state.history:
    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(history_df, use_container_width=True)


    # Dashboard Summary Cards
    total_predictions = len(history_df)
    normal_count = (history_df["Prediction"] == "Normal").sum()
    risk_count = (history_df["Prediction"] == "Failure Risk").sum()

    st.subheader("📊 Overall Machine Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Predictions", total_predictions)
    col2.metric("Normal Machines", int(normal_count))
    col3.metric("Machines At Risk", int(risk_count))

    st.divider()

    # Machine Risk Distribution
    st.subheader("🍩 Machine Risk Distribution")

    risk_chart = go.Figure(data=[
        go.Pie(
            labels=["Normal", "Failure Risk"],
            values=[normal_count, risk_count],
            hole=0.5
        )
    ])

    risk_chart.update_layout(
        title="Normal vs Failure Risk"
    )

    st.plotly_chart(risk_chart, use_container_width=True)



    # Failure Risk Trend Chart
    st.subheader("📈 Failure Risk Trend")

    st.line_chart(
        history_df,
        x="Date",
        y="Failure Probability (%)"
    )

    csv = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Prediction Report",
        data=csv,
        file_name="machine_prediction_report.csv",
        mime="text/csv"
    )
else:
    st.info("No predictions yet. Enter machine details and click Predict.")