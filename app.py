import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    recall_score,
    precision_score,
    f1_score
)

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Industrial AI Dashboard",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PROFESSIONAL DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #111c30;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1600px;
}

h1, h2, h3 {
    color: #ffffff !important;
}

.kpi {
    background: linear-gradient(135deg,#17243b,#233b5c);
    padding: 23px;
    border-radius: 14px;
    border: 1px solid #36516f;
    min-height: 125px;
}

.kpi-title {
    color: #a9bdd4;
    font-size: 14px;
}

.kpi-value {
    color: white;
    font-size: 27px;
    font-weight: bold;
    margin-top: 12px;
}

.panel {
    background-color: #142238;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #304766;
}

div.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 9px;
    border: none;
    height: 45px;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD DATA AND TRAIN MODEL
# ==========================================

@st.cache_resource
def train_model():

    file_path = Path(__file__).parent / "ai4i2020.csv"

    raw_data = pd.read_csv(file_path)

    model_data = raw_data.drop(
        ["UDI", "Product ID", "TWF", "HDF",
         "PWF", "OSF", "RNF"],
        axis=1
    )

    model_data = pd.get_dummies(
        model_data,
        columns=["Type"],
        drop_first=True,
        dtype=int
    )

    X = model_data.drop("Machine failure", axis=1)
    y = model_data["Machine failure"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]

    threshold = 0.30

    predictions = (probabilities >= threshold).astype(int)

    accuracy = accuracy_score(y_test, predictions)

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    cm = confusion_matrix(y_test, predictions)

    importance = pd.Series(
        model.feature_importances_,
        index=X.columns
    ).sort_values(ascending=True)

    return (
        raw_data, model, X.columns,
        accuracy, recall, precision,
        f1, cm, importance
    )


try:

    (
        raw_data, model, feature_columns,
        accuracy, recall, precision,
        f1, cm, importance
    ) = train_model()

except Exception as error:

    st.error(f"Error loading dataset: {error}")
    st.stop()


# ==========================================
# HEADER
# ==========================================

st.markdown("# ⚙️ INDUSTRIAL AI")

st.markdown(
    "### Predictive Maintenance & Machine Intelligence Platform"
)

st.caption(
    "ADVANCED MACHINE HEALTH MONITORING | RANDOM FOREST AI"
)

st.divider()


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("⚙️ Machine Control Center")

st.sidebar.caption("Configure machine sensor parameters")

machine_type = st.sidebar.selectbox(
    "Machine Type",
    ["L", "M", "H"]
)

air_temp = st.sidebar.slider(
    "Air Temperature (K)",
    295.0, 305.0, 300.0
)

process_temp = st.sidebar.slider(
    "Process Temperature (K)",
    305.0, 315.0, 310.0
)

rotational_speed = st.sidebar.slider(
    "Rotational Speed (rpm)",
    1000, 3000, 1500
)

torque = st.sidebar.slider(
    "Torque (Nm)",
    3.0, 80.0, 40.0
)

tool_wear = st.sidebar.slider(
    "Tool Wear (minutes)",
    0, 300, 100
)

st.sidebar.divider()

st.sidebar.success("AI Model Loaded")

st.sidebar.caption(
    "Dataset: AI4I 2020"
)


# ==========================================
# INPUT DATA
# ==========================================

input_data = pd.DataFrame(
    [[
        air_temp,
        process_temp,
        rotational_speed,
        torque,
        tool_wear,
        machine_type
    ]],
    columns=[
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Type"
    ]
)

input_data = pd.get_dummies(
    input_data,
    columns=["Type"],
    drop_first=True,
    dtype=int
)

input_data = input_data.reindex(
    columns=feature_columns,
    fill_value=0
)


# ==========================================
# KPI CARDS
# ==========================================

st.subheader("📊 Executive Overview")

c1, c2, c3, c4, c5 = st.columns(5)

def show_card(column, title, value):

    column.markdown(f"""
    <div class="kpi">
        <div class="kpi-title">{title}</div>
        <div class="kpi-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


failure_count = int(raw_data["Machine failure"].sum())

normal_count = len(raw_data) - failure_count

show_card(c1, "Total Records", f"{len(raw_data):,}")

show_card(c2, "Normal Records", f"{normal_count:,}")

show_card(c3, "Failure Records", f"{failure_count:,}")

show_card(c4, "Model Accuracy", f"{accuracy * 100:.2f}%")

show_card(c5, "AI Algorithm", "Random Forest")

st.divider()


# ==========================================
# NAVIGATION TABS
# ==========================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏠 Overview",
    "🌡️ Machine Monitoring",
    "🤖 AI Prediction",
    "📈 Advanced Analytics",
    "📋 Reports"
])


# ==========================================
# TAB 1: OVERVIEW
# ==========================================

with tab1:

    st.subheader("Industrial Machine Overview")

    left, right = st.columns(2)

    with left:

        st.markdown("### Machine Health Summary")

        st.metric(
            "Normal Machine Records",
            f"{normal_count:,}"
        )

        st.metric(
            "Failure Records",
            f"{failure_count:,}"
        )

        st.metric(
            "Failure Rate",
            f"{failure_count / len(raw_data) * 100:.2f}%"
        )

    with right:

        st.markdown("### Machine Failure Distribution")

        fig, ax = plt.subplots(figsize=(7, 5))

        raw_data["Machine failure"].value_counts().sort_index().plot(
            kind="bar",
            ax=ax
        )

        ax.set_xticklabels(
            ["Normal", "Failure"],
            rotation=0
        )

        ax.set_ylabel("Number of Records")
        ax.set_title("Machine Condition Distribution")

        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    st.subheader("📌 System Information")

    info1, info2, info3 = st.columns(3)

    info1.info("AI Model: Random Forest")

    info2.info("Dataset: AI4I 2020")

    info3.info("Platform: Streamlit")


# ==========================================
# TAB 2: MACHINE MONITORING
# ==========================================

with tab2:

    st.subheader("🌡️ Machine Sensor Monitoring")

    a, b, c = st.columns(3)

    a.metric("Air Temperature", f"{air_temp:.2f} K")

    b.metric("Process Temperature", f"{process_temp:.2f} K")

    c.metric("Rotational Speed", f"{rotational_speed} rpm")

    d, e, f = st.columns(3)

    d.metric("Torque", f"{torque:.2f} Nm")

    e.metric("Tool Wear", f"{tool_wear} min")

    f.metric("Machine Type", machine_type)

    st.divider()

    st.subheader("📊 Sensor Parameter Analysis")

    sensor_data = pd.DataFrame({
        "Air Temperature": raw_data["Air temperature [K]"].head(100),
        "Process Temperature": raw_data["Process temperature [K]"].head(100)
    })

    st.line_chart(sensor_data, height=400)

    st.caption(
        "The chart displays sample historical records from the dataset, "
        "not live sensor readings."
    )

    st.subheader("Torque and Rotational Speed")

    torque_speed = raw_data[
        ["Torque [Nm]", "Rotational speed [rpm]"]
    ].head(100)

    st.line_chart(torque_speed, height=350)


# ==========================================
# TAB 3: AI PREDICTION
# ==========================================

with tab3:

    st.subheader("🤖 AI-Based Machine Failure Prediction")

    st.write(
        "Use the machine sensor inputs from the sidebar "
        "to estimate machine failure probability."
    )

    if st.button(
        "🔍 ANALYZE MACHINE HEALTH",
        use_container_width=True
    ):

        probability = model.predict_proba(
            input_data
        )[0][1]

        st.metric(
            "Failure Probability",
            f"{probability * 100:.2f}%"
        )

        st.progress(float(probability))

        if probability >= 0.30:

            st.error(
                "🔴 HIGH RISK - Potential Machine Failure"
            )

        elif probability >= 0.15:

            st.warning(
                "🟠 MEDIUM RISK - Machine Needs Attention"
            )

        else:

            st.success(
                "🟢 LOW RISK - Machine Condition: Normal"
            )

        st.divider()

        st.subheader("Maintenance Suggestions")

        if tool_wear > 200:

            st.warning(
                "Inspect tool wear and consider maintenance."
            )

        if torque > 60:

            st.warning(
                "Check torque levels and machine load."
            )

        if rotational_speed > 2500:

            st.warning(
                "Review rotational speed settings."
            )

        if probability < 0.15 and tool_wear <= 200:

            st.success(
                "No additional demo maintenance warning "
                "was triggered by these input rules."
            )

        st.caption(
            "Probability and risk categories are model estimates "
            "using demonstration thresholds, not validated industrial "
            "safety limits."
        )


# ==========================================
# TAB 4: ADVANCED ANALYTICS
# ==========================================

with tab4:

    st.subheader("📈 Feature Importance Analysis")

    fig, ax = plt.subplots(figsize=(11, 6))

    importance.plot(
        kind="barh",
        ax=ax
    )

    ax.set_title("Important Machine Failure Parameters")

    ax.set_xlabel("Importance Score")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("📉 Confusion Matrix")

    fig2, ax2 = plt.subplots(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax2
    )

    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("Actual")

    st.pyplot(fig2)
    plt.close(fig2)

    st.divider()

    st.subheader("Model Evaluation Metrics")

    x1, x2, x3, x4 = st.columns(4)

    x1.metric("Accuracy", f"{accuracy * 100:.2f}%")

    x2.metric("Precision", f"{precision * 100:.2f}%")

    x3.metric("Recall", f"{recall * 100:.2f}%")

    x4.metric("F1 Score", f"{f1 * 100:.2f}%")


# ==========================================
# TAB 5: REPORTS
# ==========================================

with tab5:

    st.subheader("📋 Machine Maintenance Reports")

    st.write("Dataset Preview")

    st.dataframe(
        raw_data.head(100),
        use_container_width=True,
        height=400
    )

    st.divider()

    st.subheader("Failure Records")

    failure_data = raw_data[
        raw_data["Machine failure"] == 1
    ]

    st.dataframe(
        failure_data.head(100),
        use_container_width=True,
        height=350
    )

    csv_file = failure_data.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Failure Report",
        data=csv_file,
        file_name="machine_failure_report.csv",
        mime="text/csv"
    )

    st.divider()

    st.subheader("Dataset Summary")

    st.write("Total Rows:", len(raw_data))

    st.write("Total Columns:", len(raw_data.columns))

    st.write(
        "Missing Values:",
        int(raw_data.isnull().sum().sum())
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    "### ⚙️ INDUSTRIAL AI | Predictive Maintenance Platform"
)

st.caption(
    "Developed using Python | Pandas | Scikit-learn | "
    "Matplotlib | Seaborn | Streamlit"
)

st.caption(
    "AI4I 2020 is a synthetic dataset for educational and research use. "
    "This is a demonstration dashboard, not a live industrial monitoring system."
)
