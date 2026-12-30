import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import LabelEncoder

st.set_page_config(
    page_title="HydroPulse | Telangana & AP Groundwater GIS",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# 1. CUSTOM DARK GIS THEME CSS
# ==========================================
st.markdown("""
<style>
    .stApp {
        background-color: #061325;
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] {
        background-color: #0A1B33;
        border-right: 1px solid #1E3A5F;
    }
    .gis-card {
        background: linear-gradient(145deg, #0C2240, #091A30);
        border: 1px solid #1E4976;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35);
    }
    .gis-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #38BDF8;
        letter-spacing: 0.4px;
        margin-bottom: 2px;
    }
    .gis-subtitle {
        font-size: 0.85rem;
        color: #94A3B8;
        margin-bottom: 12px;
    }
    .metric-label {
        font-size: 0.78rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.6px;
    }
    .metric-val {
        font-size: 1.9rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.2;
    }
    .badge-safe { color: #34D399; font-weight: 700; font-size: 1.05rem; }
    .badge-mod  { color: #FBBF24; font-weight: 700; font-size: 1.05rem; }
    .badge-crit { color: #F87171; font-weight: 700; font-size: 1.05rem; }
</style>
""", unsafe_allow_html=True)

# Approximate district centroids (Lat, Lon) for Telangana & Andhra Pradesh
DISTRICT_COORDS = {
    "Adilabad": (19.66, 78.53), "Anakapalli": (17.69, 83.00), "Ananthapuramu": (14.68, 77.60),
    "Annamayya": (14.06, 78.75), "Bapatla": (15.90, 80.47), "Bhadradri Kothagudem": (17.55, 80.62),
    "Chittoor": (13.22, 79.10), "Dr. B.R. Ambedkar Konaseema": (16.58, 82.00), "East Godavari": (17.00, 81.80),
    "Eluru": (16.71, 81.10), "Guntur": (16.31, 80.44), "Hanumakonda": (18.01, 79.56),
    "Hyderabad": (17.39, 78.49), "Jagityal": (18.79, 78.91), "Jangaon": (17.72, 79.15),
    "Jayashankar Bhupalpally": (18.43, 79.86), "Jogulamba Gadwal": (16.23, 77.80), "Kakinada": (16.99, 82.25),
    "Kamareddy": (18.32, 78.34), "Karimnagar": (18.44, 79.13), "Khammam": (17.25, 80.15),
    "Krishna": (16.19, 81.13), "Kumuram Bheem Asifabad": (19.36, 79.29), "Kurnool": (15.83, 78.04),
    "Mahabubabad": (17.60, 80.00), "Mahabubnagar": (16.75, 77.98), "Mancherial": (18.87, 79.46),
    "Medak": (18.05, 78.26), "Medchal-Malkajgiri": (17.55, 78.57), "Mulugu": (18.19, 79.94),
    "Nagarkurnool": (16.49, 78.32), "Nalgonda": (17.06, 79.27), "Nandyal": (15.48, 78.48),
    "Narayanpet": (16.74, 77.50), "Nirmal": (19.10, 78.34), "Nizamabad": (18.67, 78.09),
    "Ntr": (16.51, 80.65), "Palnadu": (16.24, 80.04), "Parvathipuram Manyam": (18.78, 83.43),
    "Peddapalli": (18.62, 79.38), "Prakasam": (15.51, 80.05), "Rangareddy": (17.30, 78.35),
    "Sangareddy": (17.62, 78.08), "Sri Potti Sriramulu Nellore": (14.44, 79.99), "Srikakulam": (18.30, 83.90),
    "Suryapet": (17.14, 79.62), "Tirupati": (13.63, 79.42), "Visakhapatnam": (17.69, 83.22),
    "Vizianagaram": (18.11, 83.40), "Wanaparthy": (16.36, 78.06), "Warangal": (17.97, 79.59),
    "West Godavari": (16.71, 81.53), "YSR Kadapa": (14.47, 78.82), "Yadadri Bhuvanagiri": (17.51, 78.89),
}

# ==========================================
# 2. LOAD DATA & TRAIN MODEL (CACHED)
# ==========================================
@st.cache_data
def load_data():
    return pd.read_csv("master_groundwater_rainfall_1995_2026.csv")

@st.cache_resource
def load_or_train_model(data):
    df_m = data.copy()
    s_enc = LabelEncoder()
    d_enc = LabelEncoder()
    df_m["State_Encoded"] = s_enc.fit_transform(df_m["State"])
    df_m["District_Encoded"] = d_enc.fit_transform(df_m["District"])

    feats = ["State_Encoded", "District_Encoded", "Year", "Month", "Rainfall", "Humidity"]
    target = "Groundwater_Level_mbgl"

    train = df_m[df_m["Year"] <= 2021]
    test = df_m[df_m["Year"] >= 2022]

    rf = RandomForestRegressor(n_estimators=150, max_depth=15, random_state=42, n_jobs=-1)
    rf.fit(train[feats], train[target])
    mae = mean_absolute_error(test[target], rf.predict(test[feats]))
    return rf, s_enc, d_enc, mae

raw_df = load_data()
model, state_encoder, district_encoder, model_mae = load_or_train_model(raw_df)

# ==========================================
# 3. LEFT SIDEBAR (FILTERS & SCENARIOS)
# ==========================================
st.sidebar.markdown("### 💧 FILTERS & SCENARIO")
uploaded = st.sidebar.file_uploader("Upload Custom CSV (optional)", type=["csv"])
df = pd.read_csv(uploaded) if uploaded else raw_df

state = st.sidebar.selectbox("State", sorted(df["State"].unique()))
districts = sorted(df[df["State"] == state]["District"].unique())
district = st.sidebar.selectbox("District", districts)

year = st.sidebar.slider("Forecast Year", 2025, 2035, 2026)
month_map = {"January (Post-Monsoon)": 1, "May (Pre-Monsoon)": 5, "August (Monsoon)": 8}
month_label = st.sidebar.selectbox("Season / Month", list(month_map.keys()))
month = month_map[month_label]

dist_hist = df[df["District"] == district]
rainfall = st.sidebar.number_input("Rainfall (mm)", 0.0, 100.0, round(float(dist_hist["Rainfall"].median()), 2))
humidity = st.sidebar.number_input("Humidity (%)", 0.0, 100.0, round(float(dist_hist["Humidity"].median()), 2))

# Predict selected district
input_df = pd.DataFrame([{
    "State_Encoded": state_encoder.transform([state])[0],
    "District_Encoded": district_encoder.transform([district])[0],
    "Year": year,
    "Month": month,
    "Rainfall": rainfall,
    "Humidity": humidity,
}])
pred_mbgl = float(model.predict(input_df)[0])
hist_mean = float(dist_hist["Groundwater_Level_mbgl"].mean())

def get_risk(pred, avg):
    if pred <= avg * 0.90:
        return "Safe / Normal", "badge-safe", "#34D399"
    elif pred <= avg * 1.15:
        return "Moderate Stress", "badge-mod", "#FBBF24"
    return "Critical Drought Risk", "badge-crit", "#F87171"

risk_label, risk_cls, risk_hex = get_risk(pred_mbgl, hist_mean)

# ==========================================
# 4. TOP HEADER
# ==========================================
st.markdown('<div class="gis-title">💧 HydroPulse — Telangana & Andhra Pradesh Groundwater GIS</div>', unsafe_allow_html=True)
st.markdown('<div class="gis-subtitle">Centralized AI Groundwater Level Predictor & Drought-Risk Intelligence (1995–2026)</div>', unsafe_allow_html=True)

# ==========================================
# 5. MAIN 2-COLUMN COMMAND CENTER
# ==========================================
map_col, right_col = st.columns([2.2, 1])

with map_col:
    # Build map dataframe for all 54 districts (latest/average risk)
    map_rows = []
    for d_name, grp in df.groupby("District"):
        lat, lon = DISTRICT_COORDS.get(d_name, (17.0, 79.0))
        d_state = grp["State"].iloc[0]
        d_avg = float(grp["Groundwater_Level_mbgl"].mean())
        d_recent = float(grp.sort_values(["Year", "Month"])["Groundwater_Level_mbgl"].iloc[-1])
        r_txt, _, r_col = get_risk(d_recent, d_avg)
        map_rows.append({
            "District": d_name,
            "State": d_state,
            "Lat": lat,
            "Lon": lon,
            "Latest_mbgl": round(d_recent, 2),
            "Avg_mbgl": round(d_avg, 2),
            "Risk": r_txt,
        })
    map_df = pd.DataFrame(map_rows)

    fig_map = px.scatter_mapbox(
        map_df,
        lat="Lat",
        lon="Lon",
        color="Risk",
        size="Latest_mbgl",
        hover_name="District",
        hover_data={"State": True, "Latest_mbgl": True, "Avg_mbgl": True, "Lat": False, "Lon": False},
        color_discrete_map={
            "Safe / Normal": "#34D399",
            "Moderate Stress": "#FBBF24",
            "Critical Drought Risk": "#F87171",
        },
        zoom=5.7,
        center={"lat": 16.5, "lon": 79.5},
        height=470,
    )
    fig_map.update_layout(
        mapbox_style="carto-darkmatter",
        margin={"r": 0, "t": 0, "l": 0, "b": 0},
        paper_bgcolor="#091A30",
        legend=dict(
            orientation="h", yanchor="bottom", y=0.02, xanchor="left", x=0.02,
            bgcolor="rgba(6,19,37,0.8)", font=dict(color="#E2E8F0")
        ),
    )
    st.plotly_chart(fig_map, use_container_width=True)

with right_col:
    # Card 1: Prediction Output
    st.markdown(f"""
    <div class="gis-card">
        <div class="metric-label">Predicted Depth — {district} ({year})</div>
        <div class="metric-val">{pred_mbgl:.2f} <span style="font-size:1rem;color:#94A3B8;">mbgl</span></div>
        <div style="margin-top:6px;" class="{risk_cls}">● {risk_label}</div>
        <div style="font-size:0.8rem;color:#94A3B8;margin-top:4px;">Historical avg: {hist_mean:.2f} mbgl ({pred_mbgl - hist_mean:+.2f} m)</div>
    </div>
    """, unsafe_allow_html=True)

    # Card 2: Dataset Overview
    st.markdown(f"""
    <div class="gis-card">
        <div class="metric-label">Dataset & Model Overview</div>
        <div style="display:flex;justify-content:space-between;margin-top:8px;">
            <div><div class="metric-val" style="font-size:1.45rem;color:#38BDF8;">{df['District'].nunique()}</div><div style="font-size:0.75rem;color:#94A3B8;">Districts</div></div>
            <div><div class="metric-val" style="font-size:1.45rem;color:#34D399;">{len(df):,}</div><div style="font-size:0.75rem;color:#94A3B8;">Records</div></div>
            <div><div class="metric-val" style="font-size:1.45rem;color:#FBBF24;">{model_mae:.2f}m</div><div style="font-size:0.75rem;color:#94A3B8;">Test MAE</div></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Card 3: Top 5 Deepest Districts
    top5 = df.groupby("District")["Groundwater_Level_mbgl"].mean().sort_values(ascending=False).head(5)
    rows_html = "".join(
        f'<div style="display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid #163253;font-size:0.85rem;">'
        f'<span>{d}</span><span style="color:#38BDF8;font-weight:600;">{v:.2f} mbgl</span></div>'
        for d, v in top5.items()
    )
    st.markdown(f"""
    <div class="gis-card">
        <div class="metric-label" style="margin-bottom:6px;">Top 5 Deepest Districts (Avg)</div>
        {rows_html}
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# 6. BOTTOM TREND & FORECAST CHART
# ==========================================
season_hist = dist_hist[dist_hist["Month"] == month].sort_values("Year")
fig_trend = go.Figure()
fig_trend.add_trace(go.Scatter(
    x=season_hist["Year"], y=season_hist["Groundwater_Level_mbgl"],
    mode="lines+markers", name=f"Historical ({month_label})",
    line=dict(color="#38BDF8", width=2.5), marker=dict(size=6, color="#38BDF8")
))
fig_trend.add_trace(go.Scatter(
    x=[year], y=[pred_mbgl],
    mode="markers+text", name=f"Forecast ({year})",
    marker=dict(size=14, color=risk_hex, symbol="star"),
    text=[f"{pred_mbgl:.2f} m"], textposition="top center", textfont=dict(color=risk_hex)
))
fig_trend.add_hline(y=hist_mean, line_dash="dash", line_color="#94A3B8", annotation_text=f"Avg: {hist_mean:.2f} m")
fig_trend.update_layout(
    title=f"Historical Trend & Forecast — {district} ({state})",
    template="plotly_dark",
    paper_bgcolor="#091A30",
    plot_bgcolor="#061325",
    height=320,
    yaxis=dict(title="Depth (mbgl)", autorange="reversed"),
    xaxis=dict(title="Year"),
    margin=dict(l=40, r=20, t=45, b=40),
)
st.plotly_chart(fig_trend, use_container_width=True)
