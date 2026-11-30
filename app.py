
from datetime import date, time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from inference import (
    load_model,
    predict_disruption,
    get_available_categories
)


# ============================================================
# 1. Application configuration
# ============================================================

st.set_page_config(
    page_title="FlightPulse",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent

FIGURES_DIR = (
    ROOT / "artifacts" / "final_evaluation" / "figures"
)

st.markdown("""
<style>
    .block-container {
        max-width: 1400px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    [data-testid="stMetric"] {
        background: #172033;
        border: 1px solid #29364D;
        border-radius: 12px;
        padding: 20px;
    }

    [data-testid="stMetricValue"] {
        font-size: 2rem;
    }

    .hero {
        background: linear-gradient(
            120deg, #172554, #1E3A8A, #0F172A
        );
        border: 1px solid #334E85;
        border-radius: 18px;
        padding: 45px;
        margin-bottom: 25px;
    }

    .hero h1 {
        font-size: 3.2rem;
        margin-bottom: 8px;
        color: #FFFFFF;
    }

    .hero p {
        font-size: 1.15rem;
        color: #CBD5E1;
    }

    .section-card {
        background: #172033;
        border: 1px solid #29364D;
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 16px;
    }

    .stButton > button,
    .stFormSubmitButton > button {
        border-radius: 8px;
        font-weight: 600;
        min-height: 45px;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 2. Cached model resources
# ============================================================

@st.cache_resource
def initialize_model():
    return load_model()


@st.cache_data
def initialize_categories():
    return get_available_categories()


artifact = initialize_model()
categories = initialize_categories()

THRESHOLD = float(
    artifact["classification_threshold"]
)


# ============================================================
# 3. Sidebar navigation
# ============================================================

with st.sidebar:

    st.title("✈️ FlightPulse")

    st.caption(
        "Flight Disruption Intelligence"
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Flight Prediction",
            "Model Performance"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.success("Model loaded")

    st.caption("MODEL")
    st.write("Random Forest")

    st.caption("PREDICTION HORIZON")
    st.write("3 hours before departure")

    st.caption("DECISION THRESHOLD")
    st.write(f"{THRESHOLD:.2%}")

    st.caption("HISTORICAL DATA CUTOFF")
    st.write("October 2024")

    st.divider()

    st.caption(
        "Master of Data Science"
    )

    st.caption(
        "Memorial University of Newfoundland"
    )

    st.caption(
        "Practical Machine Learning · 2026"
    )


# ============================================================
# 4. Home page
# ============================================================

def home_page():

    st.markdown("""
    <div class="hero">
        <h1>✈ FlightPulse</h1>
        <h3>Predict disruptions before departure.</h3>
        <p>
            A machine learning system designed to estimate
            the risk of U.S. domestic flight disruptions
            three hours before scheduled departure.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Historical records",
        "230.9M"
    )

    c2.metric(
        "Data coverage",
        "1987–2025"
    )

    c3.metric(
        "Model predictors",
        "19"
    )

    c4.metric(
        "Independent test flights",
        "7.0M"
    )

    st.divider()

    st.subheader("About FlightPulse")

    st.write("""
    Flight disruptions create operational challenges for
    airlines and uncertainty for passengers.

    FlightPulse estimates the probability of a flight
    experiencing a disruption using scheduled flight
    information and historical operational patterns.
    """)

    st.subheader("What constitutes a disruption?")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="section-card">
            <h3>⏱ Arrival Delay</h3>
            <p>Arrival at least 15 minutes later than
            the scheduled arrival time.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="section-card">
            <h3>❌ Cancellation</h3>
            <p>A scheduled flight that is cancelled
            before completing its operation.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="section-card">
            <h3>↪ Diversion</h3>
            <p>A flight diverted from its originally
            scheduled destination.</p>
        </div>
        """, unsafe_allow_html=True)

    st.subheader("How it works")

    c1, c2, c3, c4 = st.columns(4)

    c1.markdown(
        "**01 — Flight information**\n\n"
        "Enter scheduled flight characteristics."
    )

    c2.markdown(
        "**02 — Feature engineering**\n\n"
        "Generate calendar, timing and historical features."
    )

    c3.markdown(
        "**03 — Machine learning**\n\n"
        "Estimate disruption probability using Random Forest."
    )

    c4.markdown(
        "**04 — Decision policy**\n\n"
        "Apply the frozen cost-sensitive warning threshold."
    )

    st.divider()

    st.subheader("Independent evaluation highlights")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Average Precision",
        "0.3593",
        "+30.44% vs route baseline"
    )

    c2.metric(
        "ROC-AUC",
        "0.6474"
    )

    c3.metric(
        "Relative penalty reduction",
        "17.57%",
        "vs never warn"
    )

    st.info(
        "Select Flight Prediction from the sidebar "
        "to generate an individual prediction."
    )

    st.caption(
        "Research prototype based on historical data. "
        "Not a live flight tracking or operational "
        "decision-making service."
    )


# ============================================================
# 5. Prediction visualizations
# ============================================================

def probability_gauge(probability, threshold):

    color = (
        "#F59E0B"
        if probability >= threshold
        else "#22C55E"
    )

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={
                "suffix": "%",
                "valueformat": ".2f",
                "font": {"size": 46}
            },
            title={
                "text": "Estimated disruption probability"
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "ticksuffix": "%"
                },
                "bar": {
                    "color": color,
                    "thickness": 0.35
                },
                "bgcolor": "#172033",
                "borderwidth": 0,
                "steps": [
                    {
                        "range": [0, threshold * 100],
                        "color": "#123B35"
                    },
                    {
                        "range": [threshold * 100, 100],
                        "color": "#49351D"
                    }
                ],
                "threshold": {
                    "line": {
                        "color": "#F8FAFC",
                        "width": 4
                    },
                    "thickness": 0.85,
                    "value": threshold * 100
                }
            }
        )
    )

    fig.update_layout(
        height=310,
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#F1F5F9"},
        margin=dict(l=35, r=35, t=65, b=20)
    )

    return fig


def historical_rates_chart(rates):

    labels = [
        "Airline",
        "Origin airport",
        "Destination airport",
        "Directional route"
    ]

    values = [
        rates["carrier"] * 100,
        rates["origin"] * 100,
        rates["destination"] * 100,
        rates["route"] * 100
    ]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color="#3B82F6",
            text=[f"{v:.2f}%" for v in values],
            textposition="outside"
        )
    )

    fig.update_layout(
        height=300,
        xaxis=dict(
            range=[0, max(40, max(values) + 10)],
            ticksuffix="%",
            title="Historical disruption rate"
        ),
        yaxis=dict(autorange="reversed"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#F1F5F9"},
        margin=dict(l=10, r=35, t=15, b=40)
    )

    return fig


# ============================================================
# 6. Flight prediction page
# ============================================================

def prediction_page():

    st.title("Flight Disruption Prediction")

    st.caption(
        "Estimate disruption risk using scheduled "
        "flight information."
    )

    st.subheader("Flight information")

    carriers = categories["carriers"]
    origins = categories["origins"]
    destinations = categories["destinations"]

    with st.form("flight_prediction_form"):

        c1, c2 = st.columns(2)

        with c1:

            carrier = st.selectbox(
                "Operating airline",
                carriers,
                index=(
                    carriers.index("AA")
                    if "AA" in carriers else 0
                )
            )

            origin = st.selectbox(
                "Origin airport",
                origins,
                index=(
                    origins.index("JFK")
                    if "JFK" in origins else 0
                )
            )

            departure = st.time_input(
                "Scheduled departure (local time)",
                value=time(14, 30),
                step=60
            )

            distance = st.number_input(
                "Flight distance (miles)",
                min_value=1,
                max_value=10000,
                value=2475,
                step=10
            )

        with c2:

            flight_date = st.date_input(
                "Flight date",
                value=date.today()
            )

            destination = st.selectbox(
                "Destination airport",
                destinations,
                index=(
                    destinations.index("LAX")
                    if "LAX" in destinations else 0
                )
            )

            arrival = st.time_input(
                "Scheduled arrival (local time)",
                value=time(17, 45),
                step=60
            )

            duration = st.number_input(
                "Scheduled duration (minutes)",
                min_value=10,
                max_value=720,
                value=375,
                step=5
            )

        submitted = st.form_submit_button(
            "Predict disruption risk",
            type="primary",
            use_container_width=True
        )

    if submitted:

        if origin == destination:

            st.error(
                "Origin and destination must be different."
            )

            return

        with st.spinner("Estimating disruption risk..."):

            result = predict_disruption(
                flight_date=flight_date,
                carrier=carrier,
                origin=origin,
                destination=destination,
                departure_time=departure,
                arrival_time=arrival,
                distance=distance,
                scheduled_duration=duration
            )

        st.divider()

        st.subheader(
            f"{origin} → {destination}"
        )

        st.caption(
            f"Carrier: {carrier} | "
            f"Date: {flight_date:%B %d, %Y} | "
            f"Departure: {departure:%H:%M} | "
            f"Arrival: {arrival:%H:%M}"
        )

        probability = result["probability"]
        threshold = result["threshold"]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Disruption probability",
            f"{probability:.2%}"
        )

        c2.metric(
            "Decision threshold",
            f"{threshold:.2%}"
        )

        c3.metric(
            "Non-disruption probability",
            f"{1 - probability:.2%}"
        )

        if result["warning"]:

            st.warning(
                "DISRUPTION WARNING — The estimated "
                "probability exceeds or equals the "
                "model's decision threshold."
            )

        else:

            st.success(
                "NO DISRUPTION WARNING — The estimated "
                "probability is below the model's "
                "decision threshold."
            )

        left, right = st.columns(2)

        with left:

            st.plotly_chart(
                probability_gauge(
                    probability,
                    threshold
                ),
                use_container_width=True
            )

        with right:

            st.markdown("**Historical risk profile**")

            st.plotly_chart(
                historical_rates_chart(
                    result["historical_rates"]
                ),
                use_container_width=True
            )

        st.caption(
            "Historical disruption rates provide "
            "context and are not individual feature "
            "contributions to the prediction."
        )

        with st.expander("View model input features"):

            feature_table = (
                result["features"]
                .T
                .reset_index()
            )

            feature_table.columns = [
                "Feature",
                "Value"
            ]

            st.dataframe(
                feature_table,
                use_container_width=True,
                hide_index=True
            )

        st.info(
            "The decision threshold was selected using "
            "a hypothetical false-negative to "
            "false-positive penalty ratio of 3:1."
        )

    st.divider()

    st.caption(
        "Predictions are estimates, not guarantees. "
        "The model uses frozen historical information "
        "and does not incorporate live weather, current "
        "airport congestion or aircraft status."
    )


# ============================================================
# 7. Model performance page
# ============================================================

def performance_page():

    st.title("Model Performance")

    st.caption(
        "Independent evaluation · January–December 2025"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Test observations", "7,001,618")
    c2.metric("Disruption prevalence", "23.66%")
    c3.metric("Average Precision", "0.3593")
    c4.metric("ROC-AUC", "0.6474")

    st.divider()

    st.subheader("Probability estimation performance")

    baseline_results = pd.DataFrame({
        "Model": [
            "Constant probability",
            "Historical route",
            "Random Forest"
        ],
        "Average Precision": [
            0.236627,
            0.275449,
            0.359298
        ],
        "ROC-AUC": [
            0.500000,
            0.565803,
            0.647390
        ],
        "Brier Score": [
            0.180713,
            0.179622,
            0.171924
        ]
    })

    st.dataframe(
        baseline_results.style.format({
            "Average Precision": "{:.4f}",
            "ROC-AUC": "{:.4f}",
            "Brier Score": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    fig = go.Figure()

    colors = [
        "#64748B",
        "#0D9488",
        "#3B82F6"
    ]

    for i, row in baseline_results.iterrows():

        fig.add_trace(
            go.Bar(
                name=row["Model"],
                x=["Average Precision", "ROC-AUC"],
                y=[
                    row["Average Precision"],
                    row["ROC-AUC"]
                ],
                marker_color=colors[i],
                text=[
                    f'{row["Average Precision"]:.4f}',
                    f'{row["ROC-AUC"]:.4f}'
                ],
                textposition="outside"
            )
        )

    fig.update_layout(
        barmode="group",
        height=380,
        yaxis_range=[0, 0.8],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#F1F5F9"},
        legend=dict(
            orientation="h",
            y=-0.15
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.success(
        "The Random Forest exceeded both baseline "
        "models on Average Precision, satisfying "
        "the project's primary success criteria."
    )

    st.divider()

    st.subheader("Classification performance")

    st.caption(
        f"Frozen decision threshold: {THRESHOLD:.4%}"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Precision", "35.04%")
    c2.metric("Recall", "46.00%")
    c3.metric("Specificity", "73.56%")
    c4.metric("F1-score", "39.77%")

    left, right = st.columns(2)

    with left:

        st.markdown("**Confusion matrix**")

        matrix = [
            [3931791, 1413055],
            [894710, 762062]
        ]

        fig_cm = go.Figure(
            go.Heatmap(
                z=matrix,
                x=[
                    "No warning",
                    "Warning"
                ],
                y=[
                    "Non-disrupted",
                    "Disrupted"
                ],
                text=[
                    ["3,931,791", "1,413,055"],
                    ["894,710", "762,062"]
                ],
                texttemplate="%{text}",
                colorscale="Blues",
                showscale=False
            )
        )

        fig_cm.update_layout(
            height=350,
            xaxis_title="Predicted class",
            yaxis_title="Actual class",
            yaxis_autorange="reversed",
            paper_bgcolor="rgba(0,0,0,0)",
            font={"color": "#F1F5F9"},
            margin=dict(
                l=20, r=20, t=20, b=20
            )
        )

        st.plotly_chart(
            fig_cm,
            use_container_width=True
        )

    with right:

        st.markdown("**Decision policy summary**")

        st.metric(
            "Warning rate",
            "31.07%"
        )

        st.metric(
            "Balanced accuracy",
            "59.78%"
        )

        st.metric(
            "Penalty reduction vs never warn",
            "17.57%"
        )

    st.divider()

    st.subheader("Evaluation diagnostics")

    diagnostics = {
        "Discrimination curves":
            "independent_discrimination_curves.png",

        "Probability calibration":
            "independent_probability_calibration.png",

        "Decision policy comparison":
            "independent_decision_policy_costs.png"
    }

    tabs = st.tabs(list(diagnostics.keys()))

    for tab, (label, filename) in zip(
        tabs, diagnostics.items()
    ):

        with tab:

            figure_path = FIGURES_DIR / filename

            if figure_path.exists():

                st.image(
                    str(figure_path),
                    use_container_width=True
                )

            else:

                st.info(
                    f"Figure not found: {filename}"
                )

    st.divider()

    st.subheader("Model configuration")

    hyperparameters = artifact["hyperparameters"]

    st.dataframe(
        pd.DataFrame({
            "Parameter": list(
                hyperparameters.keys()
            ),
            "Value": [
                str(v)
                for v in hyperparameters.values()
            ]
        }),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Limitations")

    st.markdown("""
    - Moderate discrimination performance.
    - Approximately 54% of disrupted flights remain
      undetected at the selected threshold.
    - No live weather or operational information.
    - Historical mappings are frozen through October 2024.
    - Decision penalties are hypothetical, not measured
      financial costs.
    - Independent evaluation is aggregate rather than
      a comprehensive subgroup or temporal analysis.
    """)

    st.caption(
        "All reported evaluation metrics are from the "
        "independent 2025 test population."
    )


# ============================================================
# 8. Application routing
# ============================================================

if page == "Home":

    home_page()

elif page == "Flight Prediction":

    prediction_page()

elif page == "Model Performance":

    performance_page()
