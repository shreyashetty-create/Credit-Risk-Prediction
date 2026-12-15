import html
import os

import joblib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st


# ============================================================
# PAGE CONFIGURATION (MUST BE FIRST STREAMLIT CALL)
# ============================================================

st.set_page_config(
    page_title="Credit Risk Prediction",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# PROJECT PATHS & CONSTANTS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "credit_risk_model.pkl",
)

DECISION_THRESHOLD = 0.50

FEATURE_ORDER = [
    "laufkont",
    "laufzeit",
    "moral",
    "verw",
    "hoehe",
    "sparkont",
    "beszeit",
    "rate",
    "famges",
    "buerge",
    "wohnzeit",
    "verm",
    "alter",
    "weitkred",
    "wohn",
    "bishkred",
    "beruf",
    "pers",
    "telef",
    "gastarb",
]

FEATURE_LABELS = {
    "laufkont": "Checking Account Status",
    "laufzeit": "Credit Duration",
    "moral": "Credit History",
    "verw": "Purpose / Asset Type",
    "hoehe": "Credit Amount",
    "sparkont": "Savings Account",
    "beszeit": "Employment Duration",
    "rate": "Installment Rate",
    "famges": "Family / Marital Status",
    "buerge": "Guarantor / Co-applicant",
    "wohnzeit": "Years at Current Residence",
    "verm": "Property / Asset Ownership",
    "alter": "Age",
    "weitkred": "Other Existing Credit",
    "wohn": "Housing Situation",
    "bishkred": "Number of Existing Credits",
    "beruf": "Employment / Skill Level",
    "pers": "Personal Status / Gender",
    "telef": "Telephone",
    "gastarb": "Foreign Worker",
}


# ============================================================
# HUMAN-READABLE MAPPINGS
# ============================================================

LAUFKONT_OPTIONS = {
    "No checking account": 1,
    "Checking account < 0 DM": 2,
    "Checking account 0–200 DM": 3,
    "Checking account > 200 DM": 4,
}

MORAL_OPTIONS = {
    "No credits taken / all credits paid back": 0,
    "All credits at this bank paid back": 1,
    "Existing credits paid back duly": 2,
    "Delay in paying previous credits": 3,
    "Critical / other existing credits": 4,
    "Very critical account": 5,
}

VERW_OPTIONS = {
    "No known savings / investment": 0,
    "Car or other vehicle": 1,
    "Real estate": 2,
    "Savings agreement / life insurance": 3,
    "Other property": 4,
}

SPARKONT_OPTIONS = {
    "Unknown / no savings": 1,
    "Below 100 DM": 2,
    "100–500 DM": 3,
    "500–1000 DM": 4,
    "Above 1000 DM": 5,
}

BESZEIT_OPTIONS = {
    "Unemployed": 1,
    "Less than 1 year": 2,
    "1–4 years": 3,
    "4–7 years": 4,
    "More than 7 years": 5,
}

RATE_OPTIONS = {
    "Below 20%": 1,
    "20–25%": 2,
    "25–35%": 3,
    "Above 35%": 4,
}

FAMGES_OPTIONS = {
    "Male: divorced/separated": 1,
    "Female: divorced/separated/married": 2,
    "Male: single": 3,
    "Male: married/widowed": 4,
}

BUERGE_OPTIONS = {
    "None": 1,
    "Co-applicant": 2,
    "Guarantor": 3,
}

WOHNZEIT_OPTIONS = {
    "Less than 1 year": 1,
    "1–4 years": 2,
    "4–7 years": 3,
    "More than 7 years": 4,
}

VERM_OPTIONS = {
    "Real estate": 1,
    "Building society savings / life insurance": 2,
    "Car or other": 3,
    "Unknown / no property": 4,
}

WEITKRED_OPTIONS = {
    "None": 1,
    "Bank": 2,
    "Stores": 3,
}

WOHN_OPTIONS = {
    "Rent": 1,
    "Own": 2,
    "For free": 3,
}

BISHKRED_OPTIONS = {
    "No credits": 1,
    "1 credit": 2,
    "2–3 credits": 3,
    "4+ credits": 4,
}

BERUF_OPTIONS = {
    "Unskilled / non-resident": 1,
    "Unskilled / resident": 2,
    "Skilled employee / official": 3,
    "Management / self-employed / highly qualified": 4,
}

PERS_OPTIONS = {
    "Male": 1,
    "Female": 2,
}

TELEF_OPTIONS = {
    "No": 1,
    "Yes": 2,
}

GASTARB_OPTIONS = {
    "No": 1,
    "Yes": 2,
}

FEATURE_OPTIONS_MAP = {
    "laufkont": LAUFKONT_OPTIONS,
    "moral": MORAL_OPTIONS,
    "verw": VERW_OPTIONS,
    "sparkont": SPARKONT_OPTIONS,
    "beszeit": BESZEIT_OPTIONS,
    "rate": RATE_OPTIONS,
    "famges": FAMGES_OPTIONS,
    "buerge": BUERGE_OPTIONS,
    "wohnzeit": WOHNZEIT_OPTIONS,
    "verm": VERM_OPTIONS,
    "weitkred": WEITKRED_OPTIONS,
    "wohn": WOHN_OPTIONS,
    "bishkred": BISHKRED_OPTIONS,
    "beruf": BERUF_OPTIONS,
    "pers": PERS_OPTIONS,
    "telef": TELEF_OPTIONS,
    "gastarb": GASTARB_OPTIONS,
}

REVERSE_FEATURE_OPTIONS = {
    feature: {code: label for label, code in options.items()}
    for feature, options in FEATURE_OPTIONS_MAP.items()
}


# ============================================================
# SAMPLE APPLICANT PROFILES
# ============================================================

SAMPLE_PROFILES = {
    "Custom Input": {
        "description": "Start from baseline defaults and customize any field manually.",
        "values": {
            "laufkont": 1,
            "laufzeit": 18,
            "moral": 0,
            "verw": 0,
            "hoehe": 2500,
            "sparkont": 1,
            "beszeit": 1,
            "rate": 1,
            "famges": 1,
            "buerge": 1,
            "wohnzeit": 1,
            "verm": 1,
            "alter": 30,
            "weitkred": 1,
            "wohn": 1,
            "bishkred": 1,
            "beruf": 1,
            "pers": 1,
            "telef": 1,
            "gastarb": 1,
        },
    },
    "Low-Risk Profile (Strong Applicant)": {
        "description": (
            "Established checking & savings balances, long employment tenure, "
            "and short repayment term."
        ),
        "values": {
            "laufkont": 4,
            "laufzeit": 12,
            "moral": 4,
            "verw": 3,
            "hoehe": 2350,
            "sparkont": 5,
            "beszeit": 5,
            "rate": 1,
            "famges": 3,
            "buerge": 2,
            "wohnzeit": 4,
            "verm": 1,
            "alter": 49,
            "weitkred": 3,
            "wohn": 2,
            "bishkred": 1,
            "beruf": 3,
            "pers": 2,
            "telef": 2,
            "gastarb": 2,
        },
    },
    "Borderline / Medium-Threshold Profile": {
        "description": (
            "Near the 50.0% decision threshold where targeted what-if changes "
            "can flip the outcome."
        ),
        "values": {
            "laufkont": 2,
            "laufzeit": 12,
            "moral": 2,
            "verw": 3,
            "hoehe": 750,
            "sparkont": 3,
            "beszeit": 3,
            "rate": 4,
            "famges": 3,
            "buerge": 1,
            "wohnzeit": 3,
            "verm": 1,
            "alter": 66,
            "weitkred": 3,
            "wohn": 2,
            "bishkred": 1,
            "beruf": 2,
            "pers": 2,
            "telef": 1,
            "gastarb": 2,
        },
    },
    "High-Risk Profile": {
        "description": (
            "No checking or savings cushion, higher credit amount, and longer "
            "repayment duration."
        ),
        "values": {
            "laufkont": 1,
            "laufzeit": 28,
            "moral": 2,
            "verw": 0,
            "hoehe": 4000,
            "sparkont": 1,
            "beszeit": 3,
            "rate": 3,
            "famges": 3,
            "buerge": 1,
            "wohnzeit": 2,
            "verm": 3,
            "alter": 45,
            "weitkred": 3,
            "wohn": 2,
            "bishkred": 1,
            "beruf": 2,
            "pers": 2,
            "telef": 1,
            "gastarb": 2,
        },
    },
}


# ============================================================
# CUSTOM CSS & STYLING HELPERS
# ============================================================

def inject_custom_css():
    """Inject dark fintech CSS theme, cards, badges, and layout constraints."""
    st.markdown(
        """
<style>
.block-container {
    max-width: 1400px;
    padding-top: 2rem;
}

section[data-testid="stSidebar"][aria-expanded="true"] {
    width: 420px !important;
    min-width: 420px !important;
}

section[data-testid="stSidebar"] [data-baseweb="select"] > div {
    min-height: 2.4rem;
    height: auto !important;
}

section[data-testid="stSidebar"] [data-baseweb="select"] > div > div:first-child {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: unset !important;
    line-height: 1.35;
}

#MainMenu, footer {
    visibility: hidden;
}

.hero-header {
    margin-bottom: 1.5rem;
}

.hero-title {
    font-size: 2.35rem;
    font-weight: 800;
    line-height: 1.15;
    margin: 0 0 0.4rem 0;
    background: linear-gradient(90deg, #818CF8 0%, #38BDF8 50%, #34D399 100%);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-subtitle {
    color: #94A3B8;
    font-size: 1rem;
    margin: 0;
}

.card {
    background-color: #1E293B;
    padding: 1.2rem;
    border-radius: 14px;
    border: 1px solid #334155;
    box-shadow: 0 6px 20px rgba(2, 6, 23, 0.35);
    margin-bottom: 0.75rem;
}

.card-approved {
    border-left: 5px solid #10B981;
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.12) 0%, #1E293B 55%);
}

.card-declined {
    border-left: 5px solid #EF4444;
    background: linear-gradient(135deg, rgba(239, 68, 68, 0.12) 0%, #1E293B 55%);
}

.card-title {
    color: #F1F5F9;
    font-size: 1.05rem;
    font-weight: 700;
    margin: 0 0 0.35rem 0;
}

.card-meta {
    color: #94A3B8;
    font-size: 0.9rem;
    margin: 0 0 0.55rem 0;
}

.badge-good {
    display: inline-block;
    padding: 0.22rem 0.7rem;
    border-radius: 9999px;
    font-size: 0.8rem;
    font-weight: 600;
    background-color: rgba(16, 185, 129, 0.16);
    color: #34D399;
    border: 1px solid rgba(16, 185, 129, 0.45);
}

.badge-bad {
    display: inline-block;
    padding: 0.22rem 0.7rem;
    border-radius: 9999px;
    font-size: 0.8rem;
    font-weight: 600;
    background-color: rgba(239, 68, 68, 0.16);
    color: #F87171;
    border: 1px solid rgba(239, 68, 68, 0.45);
}

.driver-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
    flex-wrap: wrap;
}
</style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# DATA & SESSION STATE HELPERS
# ============================================================

def get_numeric_value(options, selected_label):
    return options[selected_label]


def format_feature_value(feature, value):
    """Return a human-readable string for any encoded or numeric feature value."""
    if feature == "hoehe":
        return f"{int(round(value)):,} DM"
    if feature == "laufzeit":
        return f"{int(round(value))} months"
    if feature == "alter":
        return f"{int(round(value))} yrs"
    if feature in REVERSE_FEATURE_OPTIONS:
        return REVERSE_FEATURE_OPTIONS[feature].get(int(value), str(value))
    return str(value)


def _input_key(feature):
    return f"input_{feature}"


def apply_profile_values(profile_name):
    """Populate all input widget keys in session_state from a named preset."""
    profile_values = SAMPLE_PROFILES[profile_name]["values"]
    for feature, value in profile_values.items():
        if feature in REVERSE_FEATURE_OPTIONS:
            st.session_state[_input_key(feature)] = REVERSE_FEATURE_OPTIONS[
                feature
            ][int(value)]
        else:
            st.session_state[_input_key(feature)] = int(value)


def on_sample_profile_change():
    """Update sidebar widgets when a preset profile is selected."""
    selected_profile = st.session_state["sample_profile_selector"]
    apply_profile_values(selected_profile)
    st.session_state["pending_evaluation"] = True
    st.session_state["just_evaluated"] = False


def init_session_state():
    """Initialize form inputs and dashboard state once per session."""
    if st.session_state.get("inputs_initialized"):
        return

    st.session_state["sample_profile_selector"] = "Custom Input"
    apply_profile_values("Custom Input")
    st.session_state["active_input_data"] = dict(
        SAMPLE_PROFILES["Custom Input"]["values"]
    )
    st.session_state["pending_evaluation"] = False
    st.session_state["just_evaluated"] = False
    st.session_state["inputs_initialized"] = True


def collect_current_inputs():
    """Read current sidebar widget values and encode them for the model."""
    input_data = {}
    for feature in FEATURE_ORDER:
        raw_val = st.session_state[_input_key(feature)]
        if feature in FEATURE_OPTIONS_MAP:
            input_data[feature] = get_numeric_value(
                FEATURE_OPTIONS_MAP[feature],
                raw_val,
            )
        else:
            input_data[feature] = int(raw_val)
    return input_data


# ============================================================
# LOAD MODEL & SHAP ENGINE
# ============================================================

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"Production model not found:\n{MODEL_PATH}")
        st.stop()
    return joblib.load(MODEL_PATH)


model = load_model()


@st.cache_resource
def create_shap_explainer():
    if hasattr(model, "named_steps"):
        actual_model = model.named_steps.get("model")
    else:
        actual_model = model

    model_name = actual_model.__class__.__name__

    if model_name in [
        "RandomForestClassifier",
        "GradientBoostingClassifier",
    ]:
        return shap.TreeExplainer(actual_model)

    if model_name == "LogisticRegression":
        return None

    return None


def transform_for_shap(input_df):
    if hasattr(model, "named_steps"):
        X_transformed = input_df.copy()
        for name, step in model.named_steps.items():
            if name != "model":
                X_transformed = step.transform(X_transformed)
    else:
        X_transformed = input_df.copy()

    return X_transformed


def generate_dynamic_shap(input_df):
    """
    Generate SHAP explanation for the exact applicant
    currently entered in the Streamlit interface.
    """
    actual_model = (
        model.named_steps["model"]
        if hasattr(model, "named_steps")
        else model
    )
    model_name = actual_model.__class__.__name__
    X_transformed = transform_for_shap(input_df)

    if model_name in [
        "RandomForestClassifier",
        "GradientBoostingClassifier",
    ]:
        explainer = create_shap_explainer()
        shap_result = explainer(X_transformed)
        values = shap_result.values

        # Some SHAP versions return (samples, features, classes)
        if values.ndim == 3:
            values = values[0, :, 1]
            base_value = shap_result.base_values[0, 1]
        else:
            values = values[0]
            base_value = shap_result.base_values[0]
            if hasattr(base_value, "__len__"):
                base_value = base_value[1]

        return values, base_value

    if model_name == "LogisticRegression":
        explainer = shap.LinearExplainer(actual_model, X_transformed)
        shap_result = explainer(X_transformed)
        values = shap_result.values[0]
        base_value = shap_result.base_values[0]
        if hasattr(base_value, "__len__"):
            base_value = base_value[1]
        return values, base_value

    raise ValueError(f"SHAP explanation not supported for {model_name}")


def generate_counterfactual_suggestions(
    model,
    input_df,
    current_probability,
):
    """
    Test controlled changes to selected applicant features
    and return changes that improve the approval probability.
    """
    suggestions = []

    candidate_changes = {
        "hoehe": {
            "label": "Credit Amount",
            "values": [
                max(250, int(input_df.iloc[0]["hoehe"] * 0.90)),
                max(250, int(input_df.iloc[0]["hoehe"] * 0.80)),
            ],
        },
        "laufzeit": {
            "label": "Credit Duration",
            "values": [
                max(4, int(input_df.iloc[0]["laufzeit"]) - 6),
                max(4, int(input_df.iloc[0]["laufzeit"]) - 12),
            ],
        },
        "sparkont": {
            "label": "Savings Account",
            "values": [2, 3, 4, 5],
        },
        "beszeit": {
            "label": "Employment Duration",
            "values": [2, 3, 4, 5],
        },
        "moral": {
            "label": "Credit History",
            "values": [1, 2, 3, 4, 5],
        },
    }

    for feature, config in candidate_changes.items():
        current_value = input_df.iloc[0][feature]
        best_probability = current_probability
        best_value = current_value

        for new_value in config["values"]:
            if new_value == current_value:
                continue

            test_df = input_df.copy()
            test_df.loc[test_df.index[0], feature] = new_value

            try:
                new_probability = model.predict_proba(test_df)[0][1]
            except Exception:
                continue

            if new_probability > best_probability:
                best_probability = new_probability
                best_value = new_value

        if best_value != current_value:
            improvement = best_probability - current_probability
            suggestions.append({
                "feature": feature,
                "label": config["label"],
                "current_value": current_value,
                "suggested_value": best_value,
                "current_probability": current_probability,
                "new_probability": best_probability,
                "improvement": improvement,
            })

    suggestions.sort(key=lambda x: x["improvement"], reverse=True)
    return suggestions


# ============================================================
# VISUALIZATION & CARD RENDERING HELPERS
# ============================================================

def build_approval_gauge(probability_percentage, threshold_percentage):
    """Build a dark-themed Plotly gauge indicator for approval probability."""
    bar_color = (
        "#10B981"
        if probability_percentage >= threshold_percentage
        else "#EF4444"
    )

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability_percentage,
            number={
                "suffix": "%",
                "valueformat": ".1f",
                "font": {"size": 40, "color": "#F1F5F9"},
            },
            title={
                "text": "Approval Probability",
                "font": {"size": 16, "color": "#CBD5E1"},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": "#64748B",
                    "tickfont": {"color": "#94A3B8", "size": 12},
                },
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#0F172A",
                "borderwidth": 1,
                "bordercolor": "#334155",
                "steps": [
                    {"range": [0, threshold_percentage], "color": "rgba(239, 68, 68, 0.24)"},
                    {"range": [threshold_percentage, 100], "color": "rgba(16, 185, 129, 0.24)"},
                ],
                "threshold": {
                    "line": {"color": "#FACC15", "width": 4},
                    "thickness": 0.85,
                    "value": threshold_percentage,
                },
            },
        )
    )

    fig.update_layout(
        height=280,
        margin=dict(l=24, r=24, t=48, b=16),
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font={"color": "#F1F5F9"},
    )
    return fig


def render_decision_card(
    prediction,
    probability_percentage,
    threshold_percentage,
    threshold_delta,
):
    """Render the colored credit decision card and metric tiles."""
    is_approved = prediction == 1
    card_variant = "card-approved" if is_approved else "card-declined"
    badge_class = "badge-good" if is_approved else "badge-bad"
    badge_text = "Low Risk • Approved" if is_approved else "High Risk • Declined"
    headline = (
        "✅ Credit Application Approved"
        if is_approved
        else "⚠️ Credit Application Declined"
    )
    summary = (
        f"Estimated approval probability ({probability_percentage:.1f}%) exceeds "
        f"the {threshold_percentage:.1f}% lending decision threshold."
        if is_approved
        else f"Estimated approval probability ({probability_percentage:.1f}%) falls "
        f"below the {threshold_percentage:.1f}% lending decision threshold."
    )

    st.markdown(
        (
            f'<div class="card {card_variant}">'
            f'<div style="display:flex;justify-content:space-between;'
            f'align-items:center;gap:0.75rem;flex-wrap:wrap;margin-bottom:0.5rem;">'
            f'<span class="card-title" style="margin:0;font-size:1.25rem;">'
            f'{html.escape(headline)}</span>'
            f'<span class="{badge_class}">{html.escape(badge_text)}</span>'
            f'</div>'
            f'<p class="card-meta" style="margin:0;color:#CBD5E1;">'
            f'{html.escape(summary)}</p>'
            f'</div>'
        ),
        unsafe_allow_html=True,
    )

    mcol1, mcol2, mcol3 = st.columns(3)
    with mcol1:
        st.metric(
            "Approval Probability",
            f"{probability_percentage:.1f}%",
        )
    with mcol2:
        st.metric(
            "Decision Threshold",
            f"{threshold_percentage:.1f}%",
        )
    with mcol3:
        st.metric(
            "Delta vs Threshold",
            f"{threshold_delta:+.1f} pp",
            delta="Approved" if is_approved else "Declined",
            delta_color="normal",
        )

    if not is_approved:
        st.error(
            f"Decline Alert: Applicant sits {abs(threshold_delta):.1f} percentage "
            "points below the approval cutoff. Review **What-If Counterfactuals** "
            "for targeted approval levers."
        )


def render_driver_cards(drivers_df, is_positive):
    """Render SHAP risk drivers inside styled dark cards with pill badges."""
    if len(drivers_df) == 0:
        empty_msg = (
            "No strong approval-supporting factors."
            if is_positive
            else "No strong risk-increasing factors."
        )
        st.markdown(
            f'<div class="card"><p class="card-meta" style="margin:0;">'
            f'{html.escape(empty_msg)}</p></div>',
            unsafe_allow_html=True,
        )
        return

    badge_class = "badge-good" if is_positive else "badge-bad"
    for _, row in drivers_df.iterrows():
        feature_name = html.escape(str(row["Feature"]))
        applicant_val = html.escape(str(row["Applicant Value"]))
        shap_val = float(row["SHAP Value"])
        shap_str = f"{shap_val:+.4f}"

        st.markdown(
            (
                '<div class="card">'
                '<div class="driver-row">'
                '<div>'
                f'<div class="card-title">{feature_name}</div>'
                f'<div class="card-meta" style="margin:0;">{applicant_val}</div>'
                '</div>'
                f'<span class="{badge_class}">{shap_str}</span>'
                '</div>'
                '</div>'
            ),
            unsafe_allow_html=True,
        )


def build_shap_bar_chart(shap_df, top_n=10):
    """Build a dark-themed Plotly horizontal bar chart of top SHAP drivers."""
    top_df = shap_df.head(top_n).iloc[::-1]
    colors = [
        "#10B981" if val >= 0 else "#EF4444"
        for val in top_df["SHAP Value"]
    ]
    labels = [
        f"{feat} ({val})"
        for feat, val in zip(top_df["Feature"], top_df["Applicant Value"])
    ]

    fig = go.Figure(
        go.Bar(
            x=top_df["SHAP Value"],
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:+.4f}" for v in top_df["SHAP Value"]],
            textposition="outside",
            textfont=dict(color="#E2E8F0", size=12),
            hovertemplate="%{y}<br>SHAP Impact: %{x:+.4f}<extra></extra>",
        )
    )

    fig.add_vline(x=0, line_width=1.2, line_color="#64748B")
    fig.update_layout(
        title=dict(
            text=f"Top {len(top_df)} Feature Impacts (Sorted by Magnitude)",
            font=dict(color="#F1F5F9", size=15),
        ),
        height=max(340, 36 * len(top_df) + 80),
        margin=dict(l=16, r=56, t=48, b=24),
        paper_bgcolor="#1E293B",
        plot_bgcolor="#1E293B",
        font=dict(color="#CBD5E1"),
        xaxis=dict(
            title="SHAP Value (Impact on Approval Odds)",
            gridcolor="#334155",
            zerolinecolor="#64748B",
            tickfont=dict(color="#CBD5E1"),
        ),
        yaxis=dict(
            tickfont=dict(color="#F1F5F9", size=12),
        ),
    )
    return fig


def build_shap_waterfall_figure(explanation):
    """Render a dark-themed 10x6 SHAP waterfall plot readable on #1E293B."""
    dark_rc = {
        "figure.facecolor": "#1E293B",
        "axes.facecolor": "#1E293B",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#CBD5E1",
        "text.color": "#F1F5F9",
        "xtick.color": "#CBD5E1",
        "ytick.color": "#F1F5F9",
        "font.size": 11,
    }
    with plt.rc_context(dark_rc):
        plt.figure(figsize=(10, 6))
        shap.plots.waterfall(explanation, show=False)
        fig = plt.gcf()
        fig.set_size_inches(10, 6)
        fig.patch.set_facecolor("#1E293B")

        for ax in fig.axes:
            ax.set_facecolor("#1E293B")
            ax.tick_params(colors="#CBD5E1", labelsize=10)
            for spine in ax.spines.values():
                spine.set_color("#334155")
            for text_obj in ax.texts:
                try:
                    rgb = mcolors.to_rgb(text_obj.get_color())
                    is_neutral_dark = (
                        max(rgb) < 0.55
                        or (
                            max(rgb) - min(rgb) < 0.08
                            and max(rgb) < 0.70
                        )
                    )
                    if is_neutral_dark:
                        text_obj.set_color("#E2E8F0")
                except Exception:
                    pass

        plt.tight_layout()
    return fig


# ============================================================
# SIDEBAR APPLICANT INPUTS
# ============================================================

def render_sidebar_inputs():
    """Render collapsible applicant profile inputs grouped in the sidebar."""
    with st.sidebar:
        st.markdown("## 📋 Applicant Assessment")
        with st.expander("Applicant Profile Inputs", expanded=True):
            st.selectbox(
                "Load Sample Profile",
                options=list(SAMPLE_PROFILES.keys()),
                key="sample_profile_selector",
                on_change=on_sample_profile_change,
                help=(
                    "Auto-populate all 20 fields with a preset applicant scenario, "
                    "then adjust any input manually."
                ),
            )
            selected_preset = st.session_state["sample_profile_selector"]
            st.caption(SAMPLE_PROFILES[selected_preset]["description"])

            with st.form("credit_risk_form"):
                # ------------------------------------------------
                # 1. FINANCIAL
                # ------------------------------------------------
                st.subheader("💰 Financial")
                st.selectbox(
                    "Checking Account Status",
                    list(LAUFKONT_OPTIONS.keys()),
                    key=_input_key("laufkont"),
                    help="Applicant's current checking account status.",
                )
                st.selectbox(
                    "Savings Account Status",
                    list(SPARKONT_OPTIONS.keys()),
                    key=_input_key("sparkont"),
                    help="Approximate savings available to the applicant.",
                )
                st.selectbox(
                    "Property / Asset Ownership",
                    list(VERM_OPTIONS.keys()),
                    key=_input_key("verm"),
                    help="Type of property or assets owned by the applicant.",
                )
                st.selectbox(
                    "Employment / Skill Level",
                    list(BERUF_OPTIONS.keys()),
                    key=_input_key("beruf"),
                    help="Applicant's employment and professional skill category.",
                )
                st.selectbox(
                    "Employment Duration",
                    list(BESZEIT_OPTIONS.keys()),
                    key=_input_key("beszeit"),
                    help="How long the applicant has been employed.",
                )
                st.selectbox(
                    "Installment Rate",
                    list(RATE_OPTIONS.keys()),
                    key=_input_key("rate"),
                    help="Percentage of disposable income used for installments.",
                )

                st.divider()

                # ------------------------------------------------
                # 2. CREDIT HISTORY
                # ------------------------------------------------
                st.subheader("📜 Credit History")
                st.selectbox(
                    "Credit History",
                    list(MORAL_OPTIONS.keys()),
                    key=_input_key("moral"),
                    help="How the applicant handled previous credit obligations.",
                )
                st.selectbox(
                    "Other Existing Credit",
                    list(WEITKRED_OPTIONS.keys()),
                    key=_input_key("weitkred"),
                    help="Existing credit from another bank or store.",
                )
                st.selectbox(
                    "Number of Existing Credits",
                    list(BISHKRED_OPTIONS.keys()),
                    key=_input_key("bishkred"),
                    help="Number of existing credit agreements.",
                )
                st.selectbox(
                    "Guarantor / Co-applicant",
                    list(BUERGE_OPTIONS.keys()),
                    key=_input_key("buerge"),
                    help="Whether another person guarantees or shares the credit.",
                )

                st.divider()

                # ------------------------------------------------
                # 3. PERSONAL
                # ------------------------------------------------
                st.subheader("👤 Personal")
                st.slider(
                    "Age",
                    min_value=18,
                    max_value=75,
                    step=1,
                    key=_input_key("alter"),
                    help="Applicant's age in years.",
                )
                st.selectbox(
                    "Family / Marital Status",
                    list(FAMGES_OPTIONS.keys()),
                    key=_input_key("famges"),
                    help="Applicant's family or marital status.",
                )
                st.selectbox(
                    "Personal Status / Gender",
                    list(PERS_OPTIONS.keys()),
                    key=_input_key("pers"),
                    help="Encoded personal-status information used by the dataset.",
                )
                st.selectbox(
                    "Housing Situation",
                    list(WOHN_OPTIONS.keys()),
                    key=_input_key("wohn"),
                    help="Applicant's current housing situation.",
                )
                st.selectbox(
                    "Years at Current Residence",
                    list(WOHNZEIT_OPTIONS.keys()),
                    key=_input_key("wohnzeit"),
                    help="How long the applicant has lived at their residence.",
                )
                st.selectbox(
                    "Telephone",
                    list(TELEF_OPTIONS.keys()),
                    key=_input_key("telef"),
                    help="Whether the applicant has a registered telephone.",
                )
                st.selectbox(
                    "Foreign Worker",
                    list(GASTARB_OPTIONS.keys()),
                    key=_input_key("gastarb"),
                    help="Whether the applicant is classified as a foreign worker.",
                )

                st.divider()

                # ------------------------------------------------
                # 4. LOAN DETAILS
                # ------------------------------------------------
                st.subheader("🏦 Loan Details")
                st.selectbox(
                    "Purpose / Asset Type",
                    list(VERW_OPTIONS.keys()),
                    key=_input_key("verw"),
                    help="Main purpose or asset associated with the credit.",
                )
                st.number_input(
                    "Credit Amount (DM)",
                    min_value=250,
                    max_value=20000,
                    step=50,
                    key=_input_key("hoehe"),
                    help="Amount of credit being requested.",
                )
                st.slider(
                    "Credit Duration (months)",
                    min_value=4,
                    max_value=72,
                    step=1,
                    key=_input_key("laufzeit"),
                    help="Repayment duration in months.",
                )

                st.divider()
                submitted = st.form_submit_button(
                    "Evaluate Applicant",
                    type="primary",
                    use_container_width=True,
                )

                if submitted:
                    st.session_state["active_input_data"] = collect_current_inputs()
                    st.session_state["pending_evaluation"] = False
                    st.session_state["just_evaluated"] = True
                    st.rerun()


# ============================================================
# APPLICATION INITIALIZATION & SIDEBAR
# ============================================================

inject_custom_css()
init_session_state()
render_sidebar_inputs()


# ============================================================
# HERO HEADER
# ============================================================

st.markdown(
    """
<div class="hero-header">
    <h1 class="hero-title">💳 Credit Risk Prediction</h1>
    <p class="hero-subtitle">
        Real-time underwriting assessment with SHAP explainability and
        actionable what-if counterfactual simulations.
    </p>
</div>
    """,
    unsafe_allow_html=True,
)

if st.session_state.get("pending_evaluation"):
    st.info(
        "Sample profile loaded in the sidebar. Adjust any fields if needed, "
        "then click **Evaluate Applicant** to update the dashboard."
    )


# ============================================================
# PREDICTION & RESULTS DASHBOARD
# ============================================================

active_input_data = st.session_state.get("active_input_data")
input_df = pd.DataFrame([active_input_data], columns=FEATURE_ORDER)

try:
    if hasattr(model, "feature_names_in_"):
        expected_features = list(model.feature_names_in_)
        input_df = input_df[expected_features]
except Exception:
    pass

actual_model = (
    model.named_steps["model"]
    if hasattr(model, "named_steps")
    else model
)
actual_model_name = actual_model.__class__.__name__

try:
    probability = float(model.predict_proba(input_df)[0][1])
    prediction = int(model.predict(input_df)[0])
    probability_percentage = probability * 100
    threshold_percentage = DECISION_THRESHOLD * 100
    threshold_delta = probability_percentage - threshold_percentage
    decision_label = (
        "Low Risk (Approved)" if prediction == 1 else "High Risk (Declined)"
    )

    if st.session_state.get("just_evaluated"):
        if prediction == 1:
            st.toast(
                f"Applicant Approved ({probability_percentage:.1f}% probability)",
                icon="🎉",
            )
            st.balloons()
        st.session_state["just_evaluated"] = False

    # --------------------------------------------------------
    # RESULT SECTION: GAUGE (LEFT) + DECISION CARD (RIGHT)
    # --------------------------------------------------------
    col_gauge, col_decision = st.columns([1, 1.5], gap="large")

    with col_gauge:
        with st.container(border=True):
            gauge_fig = build_approval_gauge(
                probability_percentage,
                threshold_percentage,
            )
            st.plotly_chart(gauge_fig, width="stretch", theme=None)

    with col_decision:
        render_decision_card(
            prediction=prediction,
            probability_percentage=probability_percentage,
            threshold_percentage=threshold_percentage,
            threshold_delta=threshold_delta,
        )

    st.divider()

    # --------------------------------------------------------
    # COMPUTE SHAP & COUNTERFACTUALS
    # --------------------------------------------------------
    with st.spinner("Generating SHAP explanation and what-if scenarios..."):
        shap_values, shap_base_value = generate_dynamic_shap(input_df)

    shap_df = pd.DataFrame({
        "feature_key": list(input_df.columns),
        "Feature": [
            FEATURE_LABELS.get(feature, feature)
            for feature in input_df.columns
        ],
        "Applicant Value": [
            format_feature_value(feature, input_df.iloc[0][feature])
            for feature in input_df.columns
        ],
        "SHAP Value": shap_values,
    })
    shap_df["Absolute SHAP"] = shap_df["SHAP Value"].abs()
    shap_df = shap_df.sort_values("Absolute SHAP", ascending=False)

    suggestions = generate_counterfactual_suggestions(
        model,
        input_df,
        probability,
    )

    # --------------------------------------------------------
    # TABBED WORKSPACE
    # --------------------------------------------------------
    tab_shap, tab_whatif = st.tabs([
        "Risk Assessment & SHAP",
        "What-If Counterfactuals",
    ])

    with tab_shap:
        st.subheader("🔎 Key Risk Drivers")
        st.caption(
            "Positive SHAP values push the assessment toward Low Risk (Approved); "
            "negative SHAP values push toward High Risk (Declined)."
        )

        top_positive = shap_df[shap_df["SHAP Value"] > 0].head(5)
        top_negative = (
            shap_df[shap_df["SHAP Value"] < 0]
            .sort_values("SHAP Value")
            .head(5)
        )

        col_pos, col_neg = st.columns(2, gap="medium")
        with col_pos:
            st.markdown("#### 🟢 Supporting Approval")
            render_driver_cards(top_positive, is_positive=True)

        with col_neg:
            st.markdown("#### 🔴 Increasing Risk")
            render_driver_cards(top_negative, is_positive=False)

        st.divider()
        st.subheader("📊 Top Feature Impact Chart")
        shap_bar_fig = build_shap_bar_chart(shap_df, top_n=10)
        st.plotly_chart(shap_bar_fig, width="stretch", theme=None)

        st.divider()
        st.subheader("📈 SHAP Waterfall Plot")
        st.caption(
            "Step-by-step contribution showing how individual features shift "
            "the applicant score from the baseline expectation."
        )

        explanation = shap.Explanation(
            values=shap_values,
            base_values=shap_base_value,
            data=input_df.iloc[0].values,
            feature_names=[
                FEATURE_LABELS.get(feature, feature)
                for feature in input_df.columns
            ],
        )

        waterfall_fig = build_shap_waterfall_figure(explanation)
        st.pyplot(waterfall_fig, width="stretch", clear_figure=True)
        plt.close(waterfall_fig)

        with st.expander("📋 View detailed feature contributions"):
            st.dataframe(
                shap_df[["Feature", "Applicant Value", "SHAP Value"]],
                width="stretch",
                hide_index=True,
            )

        with st.expander("🔧 View technical model details"):
            st.write("**Pipeline type:**", type(model).__name__)
            st.write("**Estimator:**", actual_model_name)
            st.write("**Predicted class:**", f"{prediction} ({decision_label})")
            st.write("**Approval probability:**", f"{probability:.4f}")
            st.write("**Decision threshold:**", f"{DECISION_THRESHOLD:.2f}")
            st.write("**SHAP baseline value:**", f"{float(shap_base_value):.4f}")
            st.write("**Number of input features:**", len(input_df.columns))
            st.dataframe(input_df, width="stretch")

    with tab_whatif:
        st.subheader("💡 What-If Counterfactual Scenarios")
        st.caption(
            "Controlled single-feature simulations showing which changes "
            "increase Approval Probability. These are model-based scenarios, "
            "not financial advice."
        )

        if len(suggestions) == 0:
            st.info(
                "No single-feature change among the tested levers increased "
                "the Approval Probability for this applicant."
            )
        else:
            top_suggestions = suggestions[:6]
            for row_start in range(0, len(top_suggestions), 3):
                row_items = top_suggestions[row_start:row_start + 3]
                cols = st.columns(3, gap="medium")
                for col, suggestion in zip(cols, row_items):
                    feature_key = suggestion["feature"]
                    current_label = format_feature_value(
                        feature_key,
                        suggestion["current_value"],
                    )
                    suggested_label = format_feature_value(
                        feature_key,
                        suggestion["suggested_value"],
                    )
                    new_prob_pct = suggestion["new_probability"] * 100
                    delta_pct = suggestion["improvement"] * 100
                    flips_to_approved = (
                        probability < DECISION_THRESHOLD
                        and suggestion["new_probability"] >= DECISION_THRESHOLD
                    )

                    with col:
                        with st.container(border=True):
                            st.markdown(f"**🔹 {suggestion['label']}**")
                            st.caption(
                                f"{current_label} → **{suggested_label}**"
                            )
                            st.metric(
                                "New Approval Probability",
                                f"{new_prob_pct:.1f}%",
                                delta=f"+{delta_pct:.1f}%",
                            )
                            if flips_to_approved:
                                st.markdown(
                                    '<span class="badge-good">Reaches Approved Threshold</span>',
                                    unsafe_allow_html=True,
                                )

    st.divider()
    st.caption(
        f"Model: {actual_model_name} (scikit-learn Pipeline) • "
        "Dataset: South German Credit Dataset (1,000 applicants, 20 features) • "
        "Decision Threshold: 50.0%"
    )

except Exception as e:
    st.error("Unable to generate the credit-risk assessment.")
    st.write(
        "This usually means that the input feature structure or SHAP "
        "explanation does not match the saved production model."
    )
    with st.expander("View technical error"):
        st.exception(e)
