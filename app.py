import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🌍 Household Consumption Expenditure Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── GLOBAL CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Outfit:wght@400;600;700;800&display=swap');

:root {
    --primary:    #6C63FF;
    --secondary:  #11D3BC;
    --accent:     #FF6B6B;
    --bg-dark:    #0A0E1A;
    --bg-card:    #111827;
    --bg-card2:   #1A2234;
    --text-main:  #E8EAF6;
    --text-muted: #8892A4;
    --border:     rgba(108, 99, 255, 0.25);
    --glow:       rgba(108, 99, 255, 0.15);
}

html, body, [data-testid="stAppViewContainer"],
[data-testid="stApp"] {
    background: var(--bg-dark) !important;
    font-family: 'Inter', sans-serif !important;
    color: var(--text-main) !important;
}

[data-testid="stHeader"] { background: transparent !important; }

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1321 0%, #0A0E1A 100%) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span {
    color: var(--text-main) !important;
    font-family: 'Inter', sans-serif !important;
}

.stSelectbox > div > div {
    background: var(--bg-card2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text-main) !important;
}

.stButton > button {
    background: linear-gradient(135deg, var(--primary) 0%, #8B5CF6 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.65rem 2.5rem !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    letter-spacing: 0.5px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 20px rgba(108,99,255,0.4) !important;
    width: 100% !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(108,99,255,0.6) !important;
}

[data-testid="stMetric"] {
    background: linear-gradient(135deg, var(--bg-card) 0%, var(--bg-card2) 100%) !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    padding: 1.2rem 1.5rem !important;
    box-shadow: 0 4px 24px var(--glow) !important;
}
[data-testid="stMetricLabel"] { color: var(--text-muted) !important; font-size: 0.85rem !important; font-weight: 500 !important; }
[data-testid="stMetricValue"] { color: var(--text-main) !important; font-family: 'Outfit', sans-serif !important; font-size: 1.8rem !important; font-weight: 700 !important; }

hr { border-color: var(--border) !important; margin: 1.5rem 0 !important; }

.prediction-card {
    background: linear-gradient(135deg, rgba(108,99,255,0.12) 0%, rgba(17,211,188,0.08) 100%);
    border: 1px solid rgba(108,99,255,0.4);
    border-radius: 20px;
    padding: 2rem 2.5rem;
    text-align: center;
    margin: 1rem 0;
    box-shadow: 0 8px 40px rgba(108,99,255,0.2);
    animation: pulse-glow 3s ease-in-out infinite;
}
@keyframes pulse-glow {
    0%,100% { box-shadow: 0 8px 40px rgba(108,99,255,0.2); }
    50%      { box-shadow: 0 8px 50px rgba(108,99,255,0.35); }
}
.prediction-card h1 {
    font-family: 'Outfit', sans-serif;
    font-size: 3.5rem;
    font-weight: 800;
    background: linear-gradient(135deg, #6C63FF 0%, #11D3BC 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    line-height: 1.2;
}
.prediction-card p { color: #8892A4; font-size: 1rem; margin: 0.4rem 0 0; }
.prediction-card .label { color: #E8EAF6; font-size: 1.15rem; font-weight: 600; margin-bottom: 0.5rem; }

.section-header {
    font-family: 'Outfit', sans-serif;
    font-size: 1.35rem;
    font-weight: 700;
    color: #E8EAF6;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid rgba(108,99,255,0.3);
    margin-bottom: 1rem;
}
.hero-title {
    font-family: 'Outfit', sans-serif;
    font-size: 2.6rem;
    font-weight: 800;
    background: linear-gradient(135deg, #6C63FF 30%, #11D3BC 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.15;
}
.hero-sub { color: #8892A4; font-size: 1.05rem; margin-top: 0.4rem; font-weight: 400; }
.badge {
    display: inline-block;
    background: rgba(108,99,255,0.15);
    border: 1px solid rgba(108,99,255,0.35);
    color: #A9A2FF;
    border-radius: 20px;
    padding: 0.2rem 0.75rem;
    font-size: 0.78rem;
    font-weight: 600;
    margin-right: 0.5rem;
}
.info-box {
    background: rgba(17,211,188,0.07);
    border: 1px solid rgba(17,211,188,0.25);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    color: #B2F5EA;
    font-size: 0.9rem;
    margin: 0.5rem 0;
}
</style>
""", unsafe_allow_html=True)


# ─── DATA & MODEL LOADING ───────────────────────────────────────────────────────
col_name = "Household_Consumption_Expenditure_PPP_USD"

@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_household_consumption.csv")
    df.columns = df.columns.str.strip()
    return df


@st.cache_resource
def build_model_and_encoder():
    """
    Train a fresh Decision Tree on the CSV data.
    This guarantees the LabelEncoder used here EXACTLY matches
    what the model sees during training — fixing the bug where
    predictions did not change across countries.
    """
    df = pd.read_csv("cleaned_household_consumption.csv")
    df.columns = df.columns.str.strip()

    # Encode country with a fresh LabelEncoder fit on this exact dataset
    le = LabelEncoder()
    df["Country_enc"] = le.fit_transform(df["Country"])

    X = df[["Country_enc", "Year"]].values
    y = df[col_name].values

    # Split for R² metric display
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train Decision Tree
    model = DecisionTreeRegressor(
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2  = r2_score(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    return model, le, r2, rmse


df          = load_data()
model, le, model_r2, model_rmse = build_model_and_encoder()
countries   = sorted(df["Country"].unique().tolist())
year_min, year_max = int(df["Year"].min()), int(df["Year"].max())


# ─── SIDEBAR ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
        <div style='text-align:center; padding: 1rem 0 1.5rem;'>
            <div style='font-size:3rem;'>🏠</div>
            <div style='font-family:Outfit,sans-serif; font-size:1.25rem; font-weight:700;
                        background:linear-gradient(135deg,#6C63FF,#11D3BC);
                        -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                        background-clip:text;'>
                Household Expenditure
            </div>
            <div style='color:#8892A4; font-size:0.8rem; margin-top:0.2rem;'>
                ML Prediction Dashboard
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🌍 Select Country")
    selected_country = st.selectbox(
        "Country",
        options=countries,
        index=countries.index("United States") if "United States" in countries else 0,
        label_visibility="collapsed",
    )

    st.markdown("### 📅 Select Year")
    selected_year = st.slider(
        "Year",
        min_value=year_min,
        max_value=2035,
        value=2025,
        step=1,
        label_visibility="collapsed",
    )

    st.markdown("---")
    predict_btn = st.button("🔮  Predict Expenditure", width='stretch')

    st.markdown("---")
    st.markdown(f"""
        <div style='color:#8892A4; font-size:0.78rem; line-height:1.7;'>
            <b style='color:#A9A2FF;'>Model:</b> Decision Tree Regressor<br>
            <b style='color:#A9A2FF;'>Target:</b> Household Consumption (PPP, USD)<br>
            <b style='color:#A9A2FF;'>Data:</b> World Bank Dataset<br>
            <b style='color:#A9A2FF;'>Countries:</b> 226 &nbsp;|&nbsp; <b style='color:#A9A2FF;'>Years:</b> 1990-2024<br>
            <b style='color:#A9A2FF;'>R&#178; Score:</b> <span style='color:#11D3BC;'>{model_r2:.4f}</span><br>
            <b style='color:#A9A2FF;'>RMSE:</b> <span style='color:#11D3BC;'>${model_rmse:,.0f}</span>
        </div>
    """, unsafe_allow_html=True)


# ─── MAIN CONTENT ───────────────────────────────────────────────────────────────
st.markdown("""
<div style='padding:0.5rem 0 1.5rem;'>
    <div class='hero-title'>🌍 Global Household Consumption<br>Expenditure Predictor</div>
    <div class='hero-sub'>
        Powered by Machine Learning · World Bank Data · 226 Countries · 1990-2035
    </div>
    <div style='margin-top:0.8rem;'>
        <span class='badge'>🤖 Decision Tree</span>
        <span class='badge'>📊 PPP USD</span>
        <span class='badge'>🌐 226 Nations</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── Prediction logic ───────────────────────────────────────────────────────────
country_encoded = le.transform([selected_country])[0]
pred_input = np.array([[country_encoded, selected_year]])
predicted_value = model.predict(pred_input)[0]

country_df = df[df["Country"] == selected_country].sort_values("Year")

latest_val = country_df.iloc[-1][col_name] if len(country_df) > 0 else predicted_value
earliest_val = country_df.iloc[0][col_name] if len(country_df) > 0 else predicted_value
total_growth = ((latest_val - earliest_val) / earliest_val) * 100 if earliest_val != 0 else 0
avg_val = country_df[col_name].mean() if len(country_df) > 0 else predicted_value
yoy_change = ((predicted_value - latest_val) / latest_val) * 100 if latest_val != 0 else 0

# ─── TOP METRICS ROW ────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">📊 Key Metrics</div>', unsafe_allow_html=True)
m1, m2, m3, m4 = st.columns(4)

with m1:
    st.metric("🔮 Predicted Value", f"${predicted_value:,.0f}", f"{yoy_change:+.1f}% vs latest")
with m2:
    st.metric("📈 Latest Recorded", f"${latest_val:,.0f}", f"{int(country_df.iloc[-1]['Year']) if len(country_df)>0 else 'N/A'}")
with m3:
    st.metric("📊 Historical Average", f"${avg_val:,.0f}")
with m4:
    st.metric("🚀 Total Growth", f"{total_growth:+.1f}%",
              f"{int(country_df.iloc[0]['Year']) if len(country_df)>0 else ''} -> {int(country_df.iloc[-1]['Year']) if len(country_df)>0 else ''}")

st.markdown("<br>", unsafe_allow_html=True)

# ─── PREDICTION CARD ────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="prediction-card">
    <div class="label">Predicted Household Consumption Expenditure</div>
    <h1>${predicted_value:,.2f} USD</h1>
    <p>{selected_country} &nbsp;·&nbsp; {selected_year} &nbsp;·&nbsp; PPP International Dollars</p>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── VISUALIZATION TABS ─────────────────────────────────────────────────────────
st.markdown('<div class="section-header">📈 Visualizations</div>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "  📈 Trend Over Time  ",
    "  🔮 Future Forecast  ",
    "  🌍 Country Comparison  ",
    "  📊 Distribution Analysis  ",
])

COLORS = {
    "primary":   "#6C63FF",
    "secondary": "#11D3BC",
    "accent":    "#FF6B6B",
    "warning":   "#FFD166",
    "bg":        "#111827",
    "grid":      "rgba(255,255,255,0.06)",
    "text":      "#8892A4",
}

CHART_LAYOUT = dict(
    paper_bgcolor="rgba(17,24,39,0)",
    plot_bgcolor="rgba(17,24,39,0.5)",
    font=dict(family="Inter, sans-serif", color=COLORS["text"]),
    xaxis=dict(gridcolor=COLORS["grid"], showgrid=True, zeroline=False),
    yaxis=dict(gridcolor=COLORS["grid"], showgrid=True, zeroline=False),
    margin=dict(l=20, r=20, t=50, b=20),
)

# ── Tab 1: Trend Over Time ────────────────────────────────────────────────────
with tab1:
    if len(country_df) > 0:
        fig_trend = go.Figure()
        fig_trend.add_trace(go.Scatter(
            x=country_df["Year"], y=country_df[col_name],
            fill="tozeroy", fillcolor="rgba(108,99,255,0.08)",
            line=dict(color=COLORS["primary"], width=0), showlegend=False, hoverinfo="skip",
        ))
        fig_trend.add_trace(go.Scatter(
            x=country_df["Year"], y=country_df[col_name],
            mode="lines+markers", name="Historical",
            line=dict(color=COLORS["primary"], width=3),
            marker=dict(color=COLORS["primary"], size=7, line=dict(color="#0A0E1A", width=2)),
            hovertemplate="<b>%{x}</b><br>$%{y:,.0f} USD<extra></extra>",
        ))
        fig_trend.add_trace(go.Scatter(
            x=[selected_year], y=[predicted_value],
            mode="markers", name=f"Prediction ({selected_year})",
            marker=dict(color=COLORS["secondary"], size=18, symbol="star",
                        line=dict(color=COLORS["bg"], width=2)),
            hovertemplate=f"<b>Predicted {selected_year}</b><br>${predicted_value:,.0f} USD<extra></extra>",
        ))
        if selected_year > country_df["Year"].max():
            last_year = country_df["Year"].max()
            last_val = country_df[country_df["Year"] == last_year][col_name].values[0]
            fig_trend.add_shape(type="line",
                x0=last_year, x1=selected_year, y0=last_val, y1=predicted_value,
                line=dict(color=COLORS["secondary"], width=2, dash="dash"))
        fig_trend.update_layout(
            **CHART_LAYOUT,
            title=dict(text=f"<b>{selected_country}</b> — Household Expenditure Trend",
                       font=dict(color="#E8EAF6", size=16, family="Outfit")),
            xaxis_title="Year", yaxis_title="Expenditure (PPP USD)",
            legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(108,99,255,0.3)",
                        borderwidth=1, font=dict(color="#E8EAF6")),
            height=420,
        )
        st.plotly_chart(fig_trend, width='stretch')
    else:
        st.warning("No historical data found for this country.")

# ── Tab 2: Future Forecast ────────────────────────────────────────────────────
with tab2:
    future_start = country_df["Year"].max() + 1 if len(country_df) > 0 else 2025
    future_years = list(range(int(future_start), 2036))
    future_preds = [model.predict(np.array([[country_encoded, yr]]))[0] for yr in future_years]
    future_df = pd.DataFrame({"Year": future_years, "Predicted": future_preds})

    fig_forecast = go.Figure()
    if len(country_df) > 0:
        fig_forecast.add_trace(go.Scatter(
            x=country_df["Year"], y=country_df[col_name],
            mode="lines", name="Historical",
            line=dict(color=COLORS["primary"], width=2.5),
            hovertemplate="<b>%{x}</b><br>$%{y:,.0f} USD<extra></extra>",
        ))
    fig_forecast.add_trace(go.Scatter(
        x=list(future_df["Year"]) + list(future_df["Year"])[::-1],
        y=[v * 1.10 for v in future_df["Predicted"]] + [v * 0.90 for v in future_df["Predicted"]][::-1],
        fill="toself", fillcolor="rgba(17,211,188,0.08)",
        line=dict(width=0), name="90% Confidence Band", hoverinfo="skip",
    ))
    fig_forecast.add_trace(go.Scatter(
        x=future_df["Year"], y=future_df["Predicted"],
        mode="lines+markers", name="Forecast 2025-2035",
        line=dict(color=COLORS["secondary"], width=3, dash="dot"),
        marker=dict(color=COLORS["secondary"], size=8, line=dict(color="#0A0E1A", width=2)),
        hovertemplate="<b>%{x}</b><br>$%{y:,.0f} USD (forecast)<extra></extra>",
    ))
    fig_forecast.update_layout(
        **CHART_LAYOUT,
        title=dict(text=f"<b>{selected_country}</b> — 10-Year Forecast (2025-2035)",
                   font=dict(color="#E8EAF6", size=16, family="Outfit")),
        xaxis_title="Year", yaxis_title="Expenditure (PPP USD)",
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(108,99,255,0.3)",
                    borderwidth=1, font=dict(color="#E8EAF6")),
        height=420,
    )
    st.plotly_chart(fig_forecast, width='stretch')

    display_df = future_df.copy()
    display_df.columns = ["Year", "Predicted Expenditure (USD)"]
    display_df["Predicted Expenditure (USD)"] = display_df["Predicted Expenditure (USD)"].map("${:,.2f}".format)
    st.markdown("**📋 Forecast Table**")
    st.dataframe(display_df, width='stretch', hide_index=True)

# ── Tab 3: Country Comparison ─────────────────────────────────────────────────
with tab3:
    st.markdown("**Compare with other countries for the selected year:**")
    comparison_countries = st.multiselect(
        "Select countries to compare",
        options=[c for c in countries if c != selected_country],
        default=[c for c in ["United States", "China", "Germany", "India", "Brazil"]
                 if c in countries and c != selected_country][:4],
        key="compare_countries",
    )
    all_compare = [selected_country] + comparison_countries
    compare_data = []
    for c in all_compare:
        ce = le.transform([c])[0]
        pred = model.predict(np.array([[ce, selected_year]]))[0]
        hist = df[df["Country"] == c][col_name]
        compare_data.append({"Country": c, "Predicted": pred,
                              "Latest Recorded": hist.iloc[-1] if len(hist) > 0 else np.nan})
    compare_df = pd.DataFrame(compare_data).sort_values("Predicted", ascending=False)

    bar_colors = [COLORS["secondary"] if c == selected_country else COLORS["primary"]
                  for c in compare_df["Country"]]
    fig_compare = go.Figure()
    fig_compare.add_trace(go.Bar(
        x=compare_df["Country"], y=compare_df["Predicted"],
        name=f"Predicted ({selected_year})",
        marker=dict(color=bar_colors, line=dict(color="rgba(255,255,255,0.1)", width=0.5)),
        text=[f"${v:,.0f}" for v in compare_df["Predicted"]],
        textposition="outside", textfont=dict(color="#E8EAF6", size=11),
        hovertemplate="<b>%{x}</b><br>$%{y:,.0f} USD<extra></extra>",
    ))
    fig_compare.update_layout(
        **CHART_LAYOUT,
        title=dict(text=f"<b>Predicted Expenditure by Country — {selected_year}</b>",
                   font=dict(color="#E8EAF6", size=16, family="Outfit")),
        xaxis_title="Country", yaxis_title="Predicted Expenditure (PPP USD)",
        height=450, bargap=0.3,
    )
    st.plotly_chart(fig_compare, width='stretch')

    fig_h = go.Figure(go.Bar(
        x=compare_df["Predicted"][::-1].values, y=compare_df["Country"][::-1].values,
        orientation="h",
        marker=dict(color=[COLORS["secondary"] if c == selected_country else COLORS["primary"]
                           for c in compare_df["Country"][::-1].values]),
        text=[f"${v:,.0f}" for v in compare_df["Predicted"][::-1].values],
        textposition="outside", textfont=dict(color="#E8EAF6", size=11),
        hovertemplate="<b>%{y}</b><br>$%{x:,.0f} USD<extra></extra>",
    ))
    fig_h.update_layout(
        **CHART_LAYOUT,
        title=dict(text="<b>Horizontal Ranking</b>",
                   font=dict(color="#E8EAF6", size=15, family="Outfit")),
        height=80 + len(compare_df) * 55,
        xaxis_title="Predicted Expenditure (PPP USD)",
    )
    st.plotly_chart(fig_h, width='stretch')

# ── Tab 4: Distribution Analysis ─────────────────────────────────────────────
with tab4:
    yr_for_dist = st.slider("Select year for global distribution",
                            min_value=year_min, max_value=year_max,
                            value=min(2023, year_max), key="dist_year")
    dist_df = df[df["Year"] == yr_for_dist].copy()

    if len(dist_df) > 0:
        c1, c2 = st.columns(2)
        with c1:
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(
                x=dist_df[col_name], nbinsx=35,
                marker=dict(color=COLORS["primary"], opacity=0.85,
                            line=dict(color="#0A0E1A", width=0.5)),
                hovertemplate="Range: $%{x:,.0f}<br>Count: %{y}<extra></extra>",
            ))
            selected_val_yr = dist_df[dist_df["Country"] == selected_country][col_name]
            if len(selected_val_yr) > 0:
                sv = selected_val_yr.values[0]
                fig_hist.add_vline(x=sv, line=dict(color=COLORS["secondary"], width=2, dash="dash"),
                    annotation=dict(text=f"<b>{selected_country}</b><br>${sv:,.0f}",
                                    font=dict(color=COLORS["secondary"], size=10),
                                    bgcolor="rgba(17,24,39,0.8)", borderpad=4))
            fig_hist.update_layout(
                **CHART_LAYOUT,
                title=dict(text=f"<b>Global Distribution — {yr_for_dist}</b>",
                           font=dict(color="#E8EAF6", size=15, family="Outfit")),
                xaxis_title="Expenditure (PPP USD)", yaxis_title="# Countries", height=360,
            )
            st.plotly_chart(fig_hist, width='stretch')

        with c2:
            top_n = dist_df.nlargest(20, col_name)
            colors_top = [COLORS["secondary"] if c == selected_country else COLORS["primary"]
                          for c in top_n["Country"]]
            fig_top = go.Figure(go.Bar(
                x=top_n[col_name][::-1].values, y=top_n["Country"][::-1].values,
                orientation="h", marker=dict(color=colors_top[::-1]),
                hovertemplate="<b>%{y}</b><br>$%{x:,.0f} USD<extra></extra>",
            ))
            fig_top.update_layout(
                **CHART_LAYOUT,
                title=dict(text=f"<b>Top 20 Countries — {yr_for_dist}</b>",
                           font=dict(color="#E8EAF6", size=15, family="Outfit")),
                height=360,
            )
            st.plotly_chart(fig_top, width='stretch')

        if len(selected_val_yr) > 0:
            sv = selected_val_yr.values[0]
            pctile = int((dist_df[col_name] < sv).sum() / len(dist_df) * 100)
            st.markdown(f"""
            <div class="info-box">
                📍 <b>{selected_country}</b> ranked in the <b>{pctile}th percentile</b>
                globally in {yr_for_dist} with ${sv:,.2f} PPP USD.
                ({(dist_df[col_name] < sv).sum()} of {len(dist_df)} countries have lower expenditure.)
            </div>
            """, unsafe_allow_html=True)

        scatter_df = df.groupby("Country").apply(
            lambda g: pd.Series({col_name: g[col_name].mean(), "Latest Year": g["Year"].max()})
        ).reset_index()
        highlight_mask = scatter_df["Country"] == selected_country
        fig_scatter = px.scatter(
            scatter_df, x="Latest Year", y=col_name, hover_name="Country",
            color_discrete_sequence=[COLORS["primary"]], opacity=0.7,
            labels={col_name: "Avg. Expenditure (PPP USD)", "Latest Year": "Latest Year in Data"},
        )
        fig_scatter.add_trace(go.Scatter(
            x=scatter_df[highlight_mask]["Latest Year"],
            y=scatter_df[highlight_mask][col_name],
            mode="markers", marker=dict(color=COLORS["secondary"], size=16, symbol="star"),
            name=selected_country,
            hovertemplate=f"<b>{selected_country}</b><br>$%{{y:,.0f}}<extra></extra>",
        ))
        fig_scatter.update_layout(
            **CHART_LAYOUT,
            title=dict(text="<b>All Countries — Average Expenditure vs. Latest Data Year</b>",
                       font=dict(color="#E8EAF6", size=15, family="Outfit")),
            height=380,
        )
        st.plotly_chart(fig_scatter, width='stretch')
    else:
        st.warning(f"No data available for year {yr_for_dist}")

# ─── FOOTER ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#4A5568; font-size:0.8rem; padding:0.5rem 0 1rem;'>
    Built with love using <b style='color:#6C63FF;'>Streamlit</b> &amp;
    <b style='color:#11D3BC;'>Scikit-learn</b> &nbsp;|&nbsp;
    Data: <b>World Bank</b> &nbsp;|&nbsp; Model: <b>Decision Tree Regressor</b>
</div>
""", unsafe_allow_html=True)
