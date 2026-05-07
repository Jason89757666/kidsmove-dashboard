"""
KidsMoveAU — Child Health Behaviour Dashboard
==============================================
Interactive dashboard for parents to track and understand
their child's daily health habits.

Tech stack (data-science friendly):
  - Streamlit : web framework
  - Plotly    : interactive charts
  - Pandas    : data processing
  - Session state : temporary in-session storage

Data sources:
  - WHO BMI-for-age reference (5-19 years)
  - NHSD state-level BMI & fruit/veg proportions
  - AusPlay participation rates by age group & state
  - Australian 24-Hour Movement Guidelines (2019)
"""

import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from datetime import datetime, timedelta

# ─────────────────────────────────────────────────────────────
# 1. PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="KidsMoveAU | Health Tracker",
    page_icon="🏃",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────
# 2. CONSTANTS & GUIDELINES
# Australian 24-Hour Movement Guidelines for Children (5-17 y)
# Dept of Health, 2019 · Australian Dietary Guidelines, 2013
# ─────────────────────────────────────────────────────────────
ACTIVITY_TARGET_MIN = 60    # minutes / day
SCREEN_TARGET_MIN   = 120   # minutes / day (recreational only)

def fv_target(age: int) -> float:
    """Age-specific fruit + vegetable serves per day."""
    if age <= 8:    return 6.0   # 1.5 fruit + 4.5 veg
    elif age <= 11: return 7.0   # 2.0 fruit + 5.0 veg
    else:           return 7.5

def sleep_range(age: int) -> tuple:
    """Recommended sleep range in hours."""
    return (9, 11) if age <= 12 else (8, 10)

# Tip bank — one tip per metric shown on action card
TIPS = {
    "activity": [
        "Try 20 minutes of outdoor play after school 🏃",
        "A family walk after dinner is a great start 🚶",
        "Kicking a ball in the backyard counts as exercise ⚽",
        "Dancing to 4 songs is about 15 minutes of activity 💃",
    ],
    "screen": [
        "Swap 30 min of screens for a board game tonight 🎲",
        "Set a visible countdown timer — kids respond well ⏰",
        "Outdoor play is the best screen-time replacement 🌳",
        "Try drawing, Lego, or puzzles instead 🎨",
    ],
    "fruitveg": [
        "Add carrot sticks or cherry tomatoes as a snack 🥕",
        "Try a banana + spinach smoothie — it tastes great! 🥤",
        "Add one extra vegetable to tonight's dinner 🥦",
        "Frozen peas or corn are quick and easy sides 🌽",
    ],
    "sleep": [
        "Start the bedtime routine 30 minutes earlier tonight 🌙",
        "Dim lights and turn off screens 1 hour before bed 📵",
        "A consistent wake-up time helps regulate sleep ⏰",
        "A warm bath before bed can help children wind down 🛁",
    ],
}

# Colour palette
C_GREEN   = "#2ECC71"
C_YELLOW  = "#F5A623"
C_RED     = "#E74C3C"
C_BLUE    = "#3498DB"
C_GREY    = "#ECEFF1"
C_LGREY   = "#D0D0D0"   # no-data grey for heatmap
C_PRIMARY = "#2E7D52"

STATES = ["NSW", "VIC", "QLD", "SA", "WA", "TAS", "NT", "ACT"]

# Quick-log option → representative minutes / serves / hours
ACTIVITY_MAP = {"🛋️  < 15 min": 7,   "🚶  15–30 min": 22,
                "🏃  30–60 min": 45,  "⚽  60 + min":  75}
SCREEN_MAP   = {"Almost none": 10, "< 1 hour": 30,
                "1–2 hours": 90,   "> 2 hours": 150}
FRUITVEG_MAP = {"0–1 serves": 0.5, "1–3 serves": 2.0,
                "3–5 serves": 4.0, "5 + serves": 6.0}
SLEEP_MAP    = {"< 8 hours": 7.0,  "8–9 hours": 8.5,
                "9–10 hours": 9.5, "> 10 hours": 10.5}
NOTE_TAGS    = {
    "No special notes":  "",
    "😷  Sick today":    "😷 Sick today",
    "📚  Exam / Study":  "📚 Exam / Study",
    "🌧️  Bad weather":   "🌧️ Bad weather",
    "🎉  Special day":   "🎉 Special day",
    "🏖️  Holiday":       "🏖️ Holiday",
    "✏️  Other…":        "__custom__",
}

# ─────────────────────────────────────────────────────────────
# 3. DATA LOADING  (cached — CSVs read once per session)
# ─────────────────────────────────────────────────────────────
@st.cache_data
def load_who():
    p = "data/bmi_for_age_combined_total_5_19years.csv"
    return pd.read_csv(p) if os.path.exists(p) else None

@st.cache_data
def load_bmi_state():
    p = "data/children_bmi_combined_four_tables.csv"
    return pd.read_csv(p) if os.path.exists(p) else None

@st.cache_data
def load_fv_state():
    p = "data/children_fruit_vegetable_proportions_by_state.csv"
    return pd.read_csv(p) if os.path.exists(p) else None

@st.cache_data
def load_ausplay_demo():
    p = "data/ausplay_demographics_children_agegroup_participation_by_state.csv"
    return pd.read_csv(p) if os.path.exists(p) else None

@st.cache_data
def load_ausplay_freq():
    p = "data/ausplay_children_frequency_of_participation_total_by_state.csv"
    return pd.read_csv(p) if os.path.exists(p) else None

# ─────────────────────────────────────────────────────────────
# 4. BMI CLASSIFICATION  (WHO BMI-for-age z-scores)
# ─────────────────────────────────────────────────────────────
def classify_bmi(bmi: float, age_years: int, who_df) -> str:
    """Return WHO category label using sex-averaged reference."""
    months = max(61, min(int(age_years * 12), 228))
    if who_df is not None:
        row = who_df[who_df["Months"] == months]
        if not row.empty:
            if bmi < row["-2 SD"].values[0]: return "Underweight"
            if bmi < row["1 SD"].values[0]:  return "Healthy weight"
            if bmi < row["2 SD"].values[0]:  return "Overweight"
            return "Obese range"
    # Fallback if WHO file unavailable
    if bmi < 14.5: return "Underweight"
    if bmi < 20:   return "Healthy weight"
    if bmi < 25:   return "Overweight"
    return "Obese range"

# ─────────────────────────────────────────────────────────────
# 5. SCORE CALCULATIONS  (equal 25 % weights, all metrics 0–1)
# ─────────────────────────────────────────────────────────────
def compute_scores(activity_min, screen_min, fv_serves, sleep_hr, age) -> dict:
    """Return 0–1 scores for each metric + combined daily score."""
    act = min(activity_min / ACTIVITY_TARGET_MIN, 1.0)

    if screen_min <= SCREEN_TARGET_MIN:
        scr = 1.0
    else:
        scr = max(0.0, 1.0 - (screen_min - SCREEN_TARGET_MIN) / 120)

    fv = min(fv_serves / fv_target(age), 1.0)

    lo, hi = sleep_range(age)
    if lo <= sleep_hr <= hi:
        slp = 1.0
    elif sleep_hr < lo:
        slp = max(0.0, sleep_hr / lo)
    else:
        slp = max(0.0, 1.0 - (sleep_hr - hi) / 3.0)

    daily = 0.25 * (act + scr + fv + slp)
    return {"activity": act, "screen": scr, "fruitveg": fv,
            "sleep": slp, "daily": daily}

def score_color(s: float) -> str:
    if s >= 0.80: return C_GREEN
    if s >= 0.50: return C_YELLOW
    return C_RED

# ─────────────────────────────────────────────────────────────
# 6. CHART HELPERS
# ─────────────────────────────────────────────────────────────
def small_donut(score: float, center_text: str, sub: str = ""):
    """Single small donut ring for activity / screen / fruit&veg / sleep."""
    pct   = round(score * 100)
    color = score_color(score)
    fig = go.Figure(go.Pie(
        values=[pct, 100 - pct], hole=0.70,
        marker_colors=[color, C_GREY],
        showlegend=False, textinfo="none", hoverinfo="skip",
        direction="clockwise", sort=False,
    ))
    fig.update_layout(
        annotations=[dict(
            text=(f"<b>{center_text}</b>"
                  + (f"<br><span style='font-size:10px;color:#888'>{sub}</span>" if sub else "")),
            font_size=13, showarrow=False,
        )],
        margin=dict(l=4, r=4, t=4, b=4),
        height=165, width=165,
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def bmi_ring(bmi_val: float, lifestyle_7d: float, bmi_cat: str):
    """
    Dual-layer BMI ring:
      Outer (thin) : 7-day Healthy Habits Score — changes daily with log entries
      Inner (wide) : fixed 4-colour BMI category band showing WHO position
    """
    outer_pct   = round(lifestyle_7d * 100)
    outer_color = score_color(lifestyle_7d)
    cat_color   = {"Underweight": C_BLUE, "Healthy weight": C_GREEN,
                   "Overweight": C_YELLOW, "Obese range": C_RED}.get(bmi_cat, C_YELLOW)

    fig = go.Figure()
    # Outer ring: Lifestyle Score
    fig.add_trace(go.Pie(
        values=[outer_pct, 100 - outer_pct], hole=0.82,
        marker_colors=[outer_color, C_GREY],
        showlegend=False, textinfo="none",
        hovertemplate=f"Healthy Habits Score (7-day avg): {outer_pct}%<extra></extra>",
        direction="clockwise", sort=False,
    ))
    # Inner ring: BMI category bands
    pulls = [0.10 if cat == bmi_cat else 0.0
             for cat in ["Underweight", "Healthy weight", "Overweight", "Obese range"]]
    fig.add_trace(go.Pie(
        values=[12, 50, 25, 13], hole=0.60,
        marker_colors=[C_BLUE, C_GREEN, C_YELLOW, C_RED],
        labels=["Underweight", "Healthy weight", "Overweight", "Obese range"],
        showlegend=False, textinfo="none",
        hovertemplate="%{label}<extra></extra>",
        direction="clockwise", sort=False, pull=pulls,
        domain=dict(x=[0.12, 0.88], y=[0.12, 0.88]),
    ))
    fig.update_layout(
        annotations=[dict(
            text=(f"<b style='font-size:18px'>BMI {bmi_val:.1f}</b><br>"
                  f"<span style='color:{cat_color};font-size:13px'>{bmi_cat}</span>"),
            showarrow=False, font_size=15, x=0.5, y=0.5,
        )],
        margin=dict(l=10, r=10, t=10, b=10),
        height=300, width=300,
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def bar_7day(hist: pd.DataFrame, col: str, target: float, higher_better: bool = True):
    """Colour-coded 7-day bar chart with target line."""
    if hist.empty:
        return go.Figure()
    vals   = hist[col].tolist()
    dates  = hist["date"].tolist()
    colors = [C_GREEN if (v >= target if higher_better else v <= target)
              else C_RED for v in vals]
    fig = go.Figure(go.Bar(
        x=dates, y=vals, marker_color=colors,
        text=[f"{v:.0f}" for v in vals], textposition="outside",
    ))
    fig.add_hline(y=target, line_dash="dash", line_color="#555",
                  annotation_text="Target", annotation_position="top right")
    fig.update_layout(height=190, showlegend=False,
                      margin=dict(l=0, r=40, t=10, b=0),
                      xaxis=dict(tickformat="%m/%d", tickangle=-30))
    return fig

# ─────────────────────────────────────────────────────────────
# 7. CALENDAR HEATMAP  (4 metrics × 7 days)
# ─────────────────────────────────────────────────────────────
def calendar_heatmap_fig(hist_df: pd.DataFrame, child_age: int):
    """
    Returns a Plotly heatmap showing 4 health metrics over 7 calendar days.
    Colour scale:
      Grey  → no data logged
      Red   → score < 0.50  (needs attention)
      Yellow→ score 0.50–0.79 (approaching target)
      Green → score ≥ 0.80  (on target)
    """
    today   = datetime.now().date()
    dates7  = [str(today - timedelta(days=i)) for i in range(6, -1, -1)]
    day_map = {"Mon":"Mon","Tue":"Tue","Wed":"Wed","Thu":"Thu",
               "Fri":"Fri","Sat":"Sat","Sun":"Sun"}
    DAY_ABBR = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]

    x_labels = []
    for d in dates7:
        dt  = datetime.strptime(d, "%Y-%m-%d")
        lbl = f"{DAY_ABBR[dt.weekday()]}<br>{d[5:]}"
        x_labels.append(lbl)

    # Metrics: (col_name, score_key, display_label, unit)
    METRICS = [
        ("activity_min",     "activity",  "🏃 Activity",    "min"),
        ("screen_min",       "screen",    "📱 Screen",      "min"),
        ("fruit_veg_serves", "fruitveg",  "🥦 Fruit & Veg", "srv"),
        ("sleep_hours",      "sleep",     "😴 Sleep",       "hr"),
    ]

    date_to_row = {r["date"]: r for _, r in hist_df.iterrows()}

    z, text_grid, hover_grid = [], [], []

    for col_name, score_key, label, unit in METRICS:
        z_row, t_row, h_row = [], [], []
        for d in dates7:
            if d in date_to_row:
                row   = date_to_row[d]
                val   = row[col_name]
                score = compute_scores(
                    row["activity_min"], row["screen_min"],
                    row["fruit_veg_serves"], row["sleep_hours"], child_age
                )[score_key]
                # Shift score into 0.1–1.0 so 0.0 stays reserved for no-data
                z_row.append(0.1 + score * 0.9)
                t_row.append(f"{val:.0f} {unit}")
                note = row.get("note", "")
                h_row.append(
                    f"<b>{label}</b>  {d}<br>"
                    f"Value: {val:.0f} {unit}<br>"
                    f"Score: {round(score*100)}%"
                    + (f"<br>📌 {note}" if note else "")
                )
            else:
                z_row.append(0.0)        # sentinel → grey
                t_row.append("—")
                h_row.append(f"<b>{label}</b>  {d}<br>No data logged")
        z.append(z_row)
        text_grid.append(t_row)
        hover_grid.append(h_row)

    # Colour scale: 0.0 = grey, 0.1 = red start, 0.55 = yellow, 0.82 = green
    colorscale = [
        [0.00, C_LGREY],   # no data
        [0.08, C_LGREY],   # no data boundary
        [0.09, C_RED],     # score ≈ 0 (red)
        [0.55, C_YELLOW],  # score ≈ 0.50 (yellow)
        [0.82, C_GREEN],   # score ≈ 0.80 (green)
        [1.00, "#27AE60"], # score = 1.0 (bright green)
    ]

    fig = go.Figure(go.Heatmap(
        z=z,
        x=x_labels,
        y=[m[2] for m in METRICS],
        text=text_grid,
        texttemplate="<b>%{text}</b>",
        customdata=hover_grid,
        hovertemplate="%{customdata}<extra></extra>",
        colorscale=colorscale,
        zmin=0.0, zmax=1.0,
        showscale=False,
        xgap=4, ygap=4,
    ))
    fig.update_layout(
        height=230,
        margin=dict(l=100, r=10, t=10, b=10),
        yaxis=dict(autorange="reversed"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=13),
    )
    return fig


# ─────────────────────────────────────────────────────────────
# 8. PATTERN INSIGHTS  (rule-based, from weekly data)
# ─────────────────────────────────────────────────────────────
def pattern_insights(hist_df: pd.DataFrame, child_age: int) -> list:
    """
    Detect simple behavioural patterns and return plain-English insight strings.
    Works with as few as 2 days of data.
    """
    if len(hist_df) < 2:
        return ["📅 Log more days to unlock pattern insights."]

    df = hist_df.copy()
    df["weekday"]    = pd.to_datetime(df["date"]).dt.dayofweek
    df["is_weekend"] = df["weekday"] >= 5

    wknd = df[df["is_weekend"]]
    wkdy = df[~df["is_weekend"]]
    insights = []

    # ── Weekend vs weekday screen time ───────────────────────
    if len(wknd) > 0 and len(wkdy) > 0:
        ws = wknd["screen_min"].mean()
        ds = wkdy["screen_min"].mean()
        if ws > ds * 1.25:
            insights.append(
                f"📱 Screen time is higher on weekends "
                f"({ws:.0f} min) than school days ({ds:.0f} min). "
                f"Try planning a weekend outdoor activity."
            )

    # ── Weekend vs weekday activity ───────────────────────────
    if len(wknd) > 0 and len(wkdy) > 0:
        wa = wknd["activity_min"].mean()
        da = wkdy["activity_min"].mean()
        if da > 0 and wa < da * 0.70:
            insights.append(
                f"🏃 Activity is lower on weekends ({wa:.0f} min vs "
                f"{da:.0f} min on school days). "
                f"Try scheduling a park visit or sport on Saturdays."
            )
        elif wa > da * 1.30:
            insights.append(
                f"🏃 Your child is more active on weekends — great! "
                f"Try to keep that energy going on school days too."
            )

    # ── Bad weather → low activity ────────────────────────────
    rain_days = df[df["note"].str.contains("weather|rain", case=False, na=False)]
    if len(rain_days) > 0:
        avg_act_rain   = rain_days["activity_min"].mean()
        avg_act_normal = df[~df.index.isin(rain_days.index)]["activity_min"].mean()
        if avg_act_normal > 0 and avg_act_rain < avg_act_normal * 0.65:
            insights.append(
                f"🌧️ Activity is lower on bad-weather days "
                f"({avg_act_rain:.0f} min vs {avg_act_normal:.0f} min normally). "
                f"Try indoor activities like dancing or yoga!"
            )

    # ── Notes explain dips ───────────────────────────────────
    df["daily"] = [
        compute_scores(r.activity_min, r.screen_min,
                       r.fruit_veg_serves, r.sleep_hours, child_age)["daily"]
        for _, r in df.iterrows()
    ]
    noted_low = df[(df["daily"] < 0.50) & (df["note"].str.strip() != "")]
    if len(noted_low) > 0:
        insights.append(
            f"💡 {len(noted_low)} lower-score day(s) have notes "
            f"(e.g. \"{noted_low.iloc[0]['note']}\") — "
            f"context helps you understand the pattern, not judge it."
        )

    # ── Strengths ────────────────────────────────────────────
    if df["sleep_hours"].ge(sleep_range(child_age)[0]).mean() >= 0.80:
        insights.append("😴 Excellent sleep consistency — the bedtime routine is working!")

    if df["activity_min"].ge(60).mean() >= 0.70:
        insights.append("🏃 Strong activity performance this week — above target most days!")

    fvt = fv_target(child_age)
    if df["fruit_veg_serves"].mean() < fvt * 0.50:
        insights.append(
            f"🥦 Fruit & veg intake is the biggest gap this week. "
            f"Even one extra serving per day makes a difference."
        )

    return insights[:3]   # cap at 3 to avoid overload

# ─────────────────────────────────────────────────────────────
# 9. STATE BENCHMARK TEXT
# ─────────────────────────────────────────────────────────────
def state_benchmark(metric, state, age, bmi_df, fv_df, ap_demo, ap_freq) -> str:
    try:
        if metric == "bmi" and bmi_df is not None:
            ow   = bmi_df.loc[(bmi_df["Measure_Type"] == "Proportion") &
                               (bmi_df["Indicator"] == "Overweight / Obese"), state].values[0]
            norm = bmi_df.loc[(bmi_df["Measure_Type"] == "Proportion") &
                               (bmi_df["Indicator"] == "Normal"), state].values[0]
            return (f"In **{state}**: {norm:.1f}% of children have a healthy BMI; "
                    f"{ow:.1f}% are in the overweight/obese range *(Source: NHSD)*")

        if metric == "fruitveg" and fv_df is not None:
            veg = fv_df.loc[fv_df["Indicator"] == "Vegetables - Met recommendation",
                            state].values[0]
            frt = fv_df.loc[fv_df["Indicator"] == "Fruit - Met recommendation",
                            state].values[0]
            return (f"In **{state}**: only **{veg:.1f}%** of children meet the veg guideline; "
                    f"{frt:.1f}% meet the fruit guideline *(Source: NHSD)*")

        if metric == "activity" and ap_demo is not None and ap_freq is not None:
            grp  = "5-8" if age <= 8 else "9-11"
            rate = ap_demo.loc[(ap_demo["State"] == state) &
                                (ap_demo["Age group"] == grp),
                                "Participation rate"].values[0]
            wkly = ap_freq.loc[ap_freq["State"] == state, "1+ per week"].values[0]
            return (f"In **{state}**: {rate*100:.0f}% of {grp}-year-olds participate "
                    f"in sport/activity; {wkly*100:.0f}% are active at least once a week "
                    f"*(Source: AusPlay)*")
    except Exception:
        pass
    return ""

# ─────────────────────────────────────────────────────────────
# 10. DEMO DATA
# ─────────────────────────────────────────────────────────────
def init_demo():
    today = datetime.now().date()

    st.session_state["children"] = [
        {"id": 0, "name": "Emma",  "age": 7,  "gender": "F",
         "height_cm": 122.0, "weight_kg": 24.5, "state": "VIC",
         "prev_weight": 24.1, "prev_weight_date": str(today - timedelta(days=30))},
        {"id": 1, "name": "Liam",  "age": 10, "gender": "M",
         "height_cm": 140.0, "weight_kg": 38.0, "state": "VIC",
         "prev_weight": 37.5, "prev_weight_date": str(today - timedelta(days=30))},
    ]

    # (days_ago, activity_min, screen_min, fv_serves, sleep_hr, note)
    emma_rows = [
        (6, 65,  90, 4.5, 10.0, ""),
        (5, 15, 150, 1.5,  7.5, "😷 Sick today"),
        (4, 45, 110, 3.0,  9.5, ""),
        (3, 60,  95, 5.0, 10.0, ""),
        (2, 30, 130, 2.0,  9.0, "📚 Exam / Study"),
        (1, 75,  60, 6.0, 10.5, ""),
        (0, 42,  45, 2.0,  9.5, ""),
    ]
    liam_rows = [
        (6, 70,  80, 5.0,  9.0, ""),
        (5, 40, 100, 2.0,  8.5, ""),
        (4, 20, 160, 1.5,  7.5, "🌧️ Bad weather"),
        (3, 55,  95, 4.5,  9.5, ""),
        (2, 35, 140, 2.5,  8.0, "📚 Exam / Study"),
        (1, 65,  75, 5.5,  9.0, ""),
        (0, 25, 110, 1.5,  8.5, ""),
    ]

    history = []
    for cid, rows in [(0, emma_rows), (1, liam_rows)]:
        for d, a, s, f, sl, n in rows:
            history.append({
                "child_id": cid,
                "date": str(today - timedelta(days=d)),
                "activity_min": a, "screen_min": s,
                "fruit_veg_serves": f, "sleep_hours": sl,
                "note": n,
            })

    st.session_state["history"]        = history
    st.session_state["selected_child"] = 0
    st.session_state["detail_day"]     = None
    st.session_state["show_add_child"] = False
    st.session_state["confirm_delete"] = False

# ─────────────────────────────────────────────────────────────
# 11. SESSION-STATE HELPERS
# ─────────────────────────────────────────────────────────────
def child_history(child_id: int) -> pd.DataFrame:
    rows = [r for r in st.session_state["history"] if r["child_id"] == child_id]
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

def trend_arrow(hist: pd.DataFrame) -> tuple:
    if len(hist) < 4:
        return "→  Log more days to see your trend", "#888"
    recent  = hist["daily_score"].iloc[-3:].mean()
    earlier = hist["daily_score"].iloc[-6:-3].mean() if len(hist) >= 6 \
              else hist["daily_score"].iloc[:-3].mean()
    if earlier == 0:
        return "→  Stable", "#888"
    chg = (recent - earlier) / earlier * 100
    if chg > 5:
        return f"↑  +{chg:.0f}%  improving this week", C_GREEN
    if chg < -5:
        return f"↓  {abs(chg):.0f}%  — let's refocus", C_RED
    return "→  Stable this week", "#888"

# ─────────────────────────────────────────────────────────────
# 12. CUSTOM CSS
# ─────────────────────────────────────────────────────────────
CUSTOM_CSS = """
<style>
[data-testid="stAppViewContainer"] { background-color: #F8FFFE; }
[data-testid="stHeader"]           { background-color: #F8FFFE; }

.bmi-stat-card {
    background: white;
    border-radius: 10px;
    padding: 12px 16px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    margin-bottom: 10px;
}
.action-card {
    background: linear-gradient(135deg,#E8F5E9,#F1F8E9);
    border-left: 5px solid #2E7D52;
    border-radius: 10px; padding: 16px 20px; margin-bottom:12px;
}
.insight-box {
    background: #EEF7FF;
    border-left: 4px solid #3498DB;
    border-radius: 8px; padding: 10px 14px; margin: 4px 0;
    font-size: 14px;
}
.streak-card {
    background: linear-gradient(135deg,#FFF8E1,#FFF3E0);
    border-radius: 10px; padding: 16px 20px;
}
.detail-card {
    background: white; border-radius: 10px;
    padding: 14px 18px; box-shadow: 0 2px 10px rgba(0,0,0,0.08);
    margin-top: 8px;
}
h1,h2,h3 { color: #2E7D52; }
.stButton > button { border-radius: 22px !important; font-size:13px !important; }
.stButton > button[kind="primary"] { background-color:#2E7D52 !important; }
</style>
"""

# ─────────────────────────────────────────────────────────────
# 13. MAIN APP
# ─────────────────────────────────────────────────────────────
def main():
    # ── Bootstrap ────────────────────────────────────────────
    if "children" not in st.session_state:
        init_demo()

    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    who_df  = load_who()
    bmi_df  = load_bmi_state()
    fv_df   = load_fv_state()
    ap_demo = load_ausplay_demo()
    ap_freq = load_ausplay_freq()

    children = st.session_state["children"]

    # ════════════════════════════════════════════════════════
    # HEADER — profile selector + add / delete child
    # ════════════════════════════════════════════════════════
    h_left, h_mid, h_right = st.columns([2, 5, 2])
    with h_left:
        st.markdown(
            "<h2 style='margin-bottom:0'>🏃 KidsMoveAU</h2>"
            "<p style='color:#555;margin-top:0;font-size:13px'>"
            "Child Health Behaviour Tracker</p>",
            unsafe_allow_html=True,
        )
    with h_mid:
        labels = [f"👤  {c['name']}, {c['age']} y" for c in children]
        chosen = st.radio("Select child profile", labels,
                          horizontal=True, label_visibility="collapsed",
                          key="profile_sel")
        cidx = labels.index(chosen)
        st.session_state["selected_child"] = cidx

    with h_right:
        btn_add, btn_del = st.columns(2)
        with btn_add:
            if st.button("➕ Add"):
                st.session_state["show_add_child"] = not st.session_state.get("show_add_child", False)
                st.session_state["confirm_delete"]  = False
        with btn_del:
            if len(children) > 1:
                if st.button("🗑️ Delete"):
                    st.session_state["confirm_delete"] = not st.session_state.get("confirm_delete", False)
                    st.session_state["show_add_child"] = False

    # ── Delete confirmation ───────────────────────────────────
    if st.session_state.get("confirm_delete") and len(children) > 1:
        child_to_del = children[st.session_state["selected_child"]]
        st.warning(
            f"⚠️  Delete **{child_to_del['name']}** and all their logged data? "
            f"This cannot be undone."
        )
        c1, c2, _ = st.columns([1, 1, 5])
        with c1:
            if st.button("✅ Yes, delete", type="primary"):
                del_id = child_to_del["id"]
                st.session_state["history"] = [
                    r for r in st.session_state["history"] if r["child_id"] != del_id
                ]
                st.session_state["children"] = [
                    c for c in children if c["id"] != del_id
                ]
                st.session_state["selected_child"] = 0
                st.session_state["confirm_delete"]  = False
                st.rerun()
        with c2:
            if st.button("❌ Cancel"):
                st.session_state["confirm_delete"] = False
                st.rerun()

    # ── Add-child form ────────────────────────────────────────
    if st.session_state.get("show_add_child"):
        with st.container():
            st.markdown("#### 👶  Add a new child profile")
            a1, a2, a3, a4, a5 = st.columns(5)
            new_name  = a1.text_input("Name")
            new_age   = a2.number_input("Age", 5, 17, 8)
            new_ht    = a3.number_input("Height (cm)", 80.0, 200.0, 120.0)
            new_wt    = a4.number_input("Weight (kg)", 15.0, 120.0, 25.0)
            new_state = a5.selectbox("State", STATES)
            if st.button("💾  Save profile", type="primary"):
                if new_name.strip():
                    nid = max(c["id"] for c in children) + 1
                    children.append({
                        "id": nid, "name": new_name.strip(), "age": new_age,
                        "gender": "N/A", "height_cm": new_ht,
                        "weight_kg": new_wt, "state": new_state,
                        "prev_weight": None, "prev_weight_date": None,
                    })
                    st.session_state["children"]      = children
                    st.session_state["show_add_child"] = False
                    st.rerun()
                else:
                    st.error("Please enter a name.")

    st.divider()

    child    = children[st.session_state["selected_child"]]
    child_id = child["id"]

    # ════════════════════════════════════════════════════════
    # QUICK LOG  — date selector + metrics + F&V note + notes tag
    # ════════════════════════════════════════════════════════
    today_date = datetime.now().date()
    with st.expander(f"📝  Log data for **{child['name']}**", expanded=True):

        # ── Date selector (for demo: pick any date in past 30 days) ──
        st.markdown("**📅 Select the date you are logging for:**")
        date_options = [today_date - timedelta(days=i) for i in range(30)]
        date_labels  = []
        for d in date_options:
            if d == today_date:
                date_labels.append(f"Today — {d.strftime('%d %b %Y')}")
            elif d == today_date - timedelta(days=1):
                date_labels.append(f"Yesterday — {d.strftime('%d %b %Y')}")
            else:
                date_labels.append(d.strftime("%A, %d %b %Y"))

        chosen_date_lbl = st.selectbox("Log date", date_labels,
                                        label_visibility="collapsed")
        log_date     = date_options[date_labels.index(chosen_date_lbl)]
        log_date_str = str(log_date)

        st.markdown("---")

        ql1, ql2 = st.columns(2)
        with ql1:
            act_sel = st.radio("🏃  How active was your child today?",
                               list(ACTIVITY_MAP.keys()), horizontal=True)
            scr_sel = st.radio("📱  Recreational screen time:",
                               list(SCREEN_MAP.keys()), horizontal=True)
        with ql2:
            fv_sel  = st.radio("🥦  Fruit & veg intake:",
                               list(FRUITVEG_MAP.keys()), horizontal=True)
            # ── Fruit & veg serves explanation note ──────────
            st.caption(
                "💡 **What is 1 serve?**  "
                "Fruit: 1 medium apple / banana / orange / 2 small kiwi fruits.  "
                "Veg: ½ cup cooked veg, or 1 cup raw salad leaves, or 1 medium tomato.  "
                f"Target for age {child['age']}: **{fv_target(child['age']):.0f} serves/day** "
                f"(~{1.5 if child['age'] <= 8 else 2.0:.1f} fruit + "
                f"{4.5 if child['age'] <= 8 else 5.0:.1f} veg)"
            )
            slp_sel = st.radio("😴  Sleep last night:",
                               list(SLEEP_MAP.keys()), horizontal=True)

        st.markdown("**📌 Any notes for today?** *(optional — helps explain the data later)*")
        note_sel = st.radio("Note tag", list(NOTE_TAGS.keys()),
                            horizontal=True, label_visibility="collapsed")
        note = NOTE_TAGS[note_sel]
        if note == "__custom__":
            note = st.text_input("Describe:", max_chars=80,
                                 placeholder="e.g. Sports carnival, dentist visit…")

        if st.button(f"✅  Save record for {child['name']} on {log_date.strftime('%d %b')}",
                     type="primary"):
            new_entry = {
                "child_id": child_id, "date": log_date_str,
                "activity_min":     ACTIVITY_MAP[act_sel],
                "screen_min":       SCREEN_MAP[scr_sel],
                "fruit_veg_serves": FRUITVEG_MAP[fv_sel],
                "sleep_hours":      SLEEP_MAP[slp_sel],
                "note":             note,
            }
            kept = [r for r in st.session_state["history"]
                    if not (r["child_id"] == child_id and r["date"] == log_date_str)]
            st.session_state["history"] = kept + [new_entry]
            st.success(
                f"✅  Saved!  Data for {child['name']} on "
                f"{log_date.strftime('%d %b %Y')} recorded."
            )
            st.rerun()

    # ── Prepare display data ──────────────────────────────────
    hist      = child_history(child_id)
    today_str = str(today_date)

    # Show latest logged entry in rings
    if not hist.empty:
        display = hist.iloc[-1]
    else:
        display = None

    scores = (compute_scores(display["activity_min"], display["screen_min"],
                              display["fruit_veg_serves"], display["sleep_hours"],
                              child["age"])
              if display is not None
              else {"activity": 0, "screen": 0, "fruitveg": 0, "sleep": 0, "daily": 0})

    # 7-day lifestyle scores
    lifestyle_7d = 0.0
    if not hist.empty:
        ds = [compute_scores(r.activity_min, r.screen_min,
                             r.fruit_veg_serves, r.sleep_hours,
                             child["age"])["daily"]
              for _, r in hist.iterrows()]
        hist = hist.copy()
        hist["daily_score"] = ds
        lifestyle_7d = float(np.mean(ds[-7:]))

    bmi_val = child["weight_kg"] / (child["height_cm"] / 100) ** 2
    bmi_cat = classify_bmi(bmi_val, child["age"], who_df)
    cat_color = {"Underweight": C_BLUE, "Healthy weight": C_GREEN,
                 "Overweight": C_YELLOW, "Obese range": C_RED}.get(bmi_cat, C_YELLOW)

    arrow_txt, arrow_col = (trend_arrow(hist) if not hist.empty
                            else ("→  Log a few days to see your trend", "#888"))

    st.divider()

    # ════════════════════════════════════════════════════════
    # MAIN ROW: BMI ring (left)  |  Today's Focus card (right)
    # ════════════════════════════════════════════════════════
    bmi_col, focus_col = st.columns([5, 4])

    # ── LEFT: BMI Ring + always-visible stats + benchmark ────
    with bmi_col:
        st.markdown(
            f"<p style='text-align:center;font-size:16px;color:{arrow_col}'>"
            f"<b>{arrow_txt}</b></p>",
            unsafe_allow_html=True,
        )

        ring_col, stat_col = st.columns([1, 1])

        with ring_col:
            st.plotly_chart(bmi_ring(bmi_val, lifestyle_7d, bmi_cat),
                            use_container_width=True,
                            config={"displayModeBar": False})
            outer_pct = round(lifestyle_7d * 100)
            st.markdown(
                f"<p style='text-align:center;font-size:11px;color:#777'>"
                f"Outer ring: <b style='color:{score_color(lifestyle_7d)}'>"
                f"{outer_pct}%</b> Healthy Habits (7-day)<br>"
                f"Inner ring: BMI category band</p>",
                unsafe_allow_html=True,
            )

        # ── Always-visible BMI stat card ─────────────────────
        with stat_col:
            st.markdown("<div class='bmi-stat-card'>", unsafe_allow_html=True)
            st.markdown("**📊 BMI Details**")

            st.markdown(
                f"| | |\n|---|---|\n"
                f"| **Current BMI** | {bmi_val:.1f} kg/m² |\n"
                f"| **BMI-for-age status** | "
                f"<span style='color:{cat_color}'><b>{bmi_cat}</b></span> |\n"
                f"| **Last recorded weight** | {child['weight_kg']} kg |\n"
                f"| **Height** | {child['height_cm']} cm |\n",
                unsafe_allow_html=True,
            )

            # Weight change since previous record
            prev_wt   = child.get("prev_weight")
            prev_date = child.get("prev_weight_date")
            if prev_wt and prev_date:
                diff = child["weight_kg"] - prev_wt
                diff_str = f"+{diff:.1f}" if diff >= 0 else f"{diff:.1f}"
                diff_col = C_RED if diff > 0.5 else (C_GREEN if diff < -0.5 else "#555")
                st.markdown(
                    f"| **Change from last record** | "
                    f"<span style='color:{diff_col}'><b>{diff_str} kg</b></span> "
                    f"*(since {prev_date})* |",
                    unsafe_allow_html=True,
                )

            st.markdown("</div>", unsafe_allow_html=True)

            if bmi_cat in ("Overweight", "Obese range"):
                st.caption("ℹ️ BMI is a screening tool, not a diagnosis. "
                           "Consult your GP for personalised guidance.")

            # State benchmark (collapsible)
            with st.expander("🌏 State benchmark"):
                state_sel = st.selectbox(
                    "Compare with:", STATES,
                    index=STATES.index(child.get("state", "VIC")),
                    key="bmi_state_sel",
                )
                bench = state_benchmark("bmi", state_sel, child["age"],
                                        bmi_df, fv_df, ap_demo, ap_freq)
                if bench:
                    st.info(bench)

    # ── RIGHT: Today's Focus + quick tips ────────────────────
    with focus_col:
        sub_scores = {k: v for k, v in scores.items() if k != "daily"}
        worst_key  = min(sub_scores, key=sub_scores.get)
        worst_lbl  = {"activity": "Activity 🏃",
                      "screen":   "Screen Time 📱",
                      "fruitveg": "Fruit & Veg 🥦",
                      "sleep":    "Sleep 😴"}[worst_key]

        # Show which date's data is being displayed
        disp_date = display["date"] if display is not None else "—"
        st.markdown(
            f"<p style='color:#888;font-size:12px'>Showing data for: <b>{disp_date}</b></p>",
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""<div class="action-card">
            <h4 style='margin:0 0 8px 0'>🎯 Today's Focus</h4>
            <p style='font-size:15px;margin:0 0 4px 0'><b>{worst_lbl}</b></p>
            <p style='margin:0;font-size:14px'>{TIPS[worst_key][0]}</p>
            </div>""",
            unsafe_allow_html=True,
        )

        # Extra tips for the worst metric
        with st.expander("💡 More tips for this area"):
            for tip in TIPS[worst_key][1:]:
                st.markdown(f"- {tip}")

        # Today's scores summary
        st.markdown("**Today's scores:**")
        sc1, sc2 = st.columns(2)
        for col_widget, (key, lbl) in zip(
            [sc1, sc2, sc1, sc2],
            [("activity","🏃 Activity"), ("screen","📱 Screen"),
             ("fruitveg","🥦 Fruit&Veg"), ("sleep","😴 Sleep")]
        ):
            pct = round(scores[key] * 100)
            col_widget.metric(lbl, f"{pct}%",
                              "✅" if pct >= 80 else ("⚠️" if pct >= 50 else "❌"))

    st.divider()

    # ════════════════════════════════════════════════════════
    # 4 SMALL RINGS  (full width, with sparkline + detail)
    # ════════════════════════════════════════════════════════
    ring_meta = [
        ("activity",  "🏃 Activity",
         f"{int(display['activity_min']) if display is not None else 0}"
         f" / {ACTIVITY_TARGET_MIN} min",
         "activity_min", ACTIVITY_TARGET_MIN, True),
        ("screen",    "📱 Screen Time",
         f"{int(display['screen_min']) if display is not None else 0}"
         f" / {SCREEN_TARGET_MIN} min",
         "screen_min", SCREEN_TARGET_MIN, False),
        ("fruitveg",  "🥦 Fruit & Veg",
         (f"{display['fruit_veg_serves']:.1f} / {fv_target(child['age']):.0f} srv")
         if display is not None else "— srv",
         "fruit_veg_serves", fv_target(child["age"]), True),
        ("sleep",     "😴 Sleep",
         (f"{display['sleep_hours']:.1f} / "
          f"{sleep_range(child['age'])[0]}–{sleep_range(child['age'])[1]} hr")
         if display is not None else "— hr",
         "sleep_hours", sleep_range(child["age"])[0], True),
    ]

    ring_cols = st.columns(4)
    for i, (key, label, ctext, col_name, tgt, higher) in enumerate(ring_meta):
        with ring_cols[i]:
            st.markdown(f"**{label}**")
            st.plotly_chart(small_donut(scores[key], ctext),
                            use_container_width=True,
                            config={"displayModeBar": False})

            # Sparkline dots
            if not hist.empty:
                last7 = hist.tail(7)
                dots, met = [], 0
                for _, row in last7.iterrows():
                    ok = (row[col_name] >= tgt) if higher else (row[col_name] <= tgt)
                    if ok: met += 1
                    dots.append("🟢" if ok else "🔴")
                while len(dots) < 7:
                    dots.insert(0, "⚪")
                icon = " ✅" if met >= 6 else (" ⚠️" if met <= 2 else "")
                st.markdown("  ".join(dots) + f"  **{met}/7**{icon}")

            with st.expander("Details ▸"):
                if not hist.empty and display is not None:
                    last7    = hist.tail(7)
                    avg7     = last7[col_name].mean()
                    days_met = int((last7[col_name] >= tgt if higher
                                    else last7[col_name] <= tgt).sum())
                    today_v  = float(display[col_name])
                    gap      = tgt - today_v if higher else today_v - tgt

                    dc1, dc2 = st.columns([1, 2])
                    with dc1:
                        st.metric("Latest entry", f"{today_v:.0f}")
                        if gap > 0:
                            st.caption(f"Need {gap:.0f} more to hit target")
                        else:
                            st.caption("✅ Target met!")
                        st.metric("7-day avg",     f"{avg7:.1f}")
                        st.metric("Days on target", f"{days_met} / 7")
                    with dc2:
                        st.plotly_chart(
                            bar_7day(last7, col_name, tgt, higher_better=higher),
                            use_container_width=True,
                            config={"displayModeBar": False},
                        )
                else:
                    st.caption("No data yet — log a day to see details.")

    st.divider()

    # ════════════════════════════════════════════════════════
    # CALENDAR HEATMAP  (4 metrics × 7 days)
    # ════════════════════════════════════════════════════════
    st.markdown("### 📅 Calendar Heatmap — Weekly Health Overview")
    st.caption(
        "🟢 On target  &nbsp; 🟡 Approaching target  &nbsp; "
        "🔴 Needs attention  &nbsp; ⬜ No data logged"
    )

    if not hist.empty:
        st.plotly_chart(calendar_heatmap_fig(hist, child["age"]),
                        use_container_width=True,
                        config={"displayModeBar": False})

        # ── Day-click detail ──────────────────────────────────
        st.markdown("**Click a date to see details:**")
        today_local = datetime.now().date()
        dates7 = [str(today_local - timedelta(days=i)) for i in range(6, -1, -1)]
        date_to_row = {r["date"]: r for _, r in hist.iterrows()}
        DAY_ABBR = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]

        day_btn_cols = st.columns(7)
        for i, d in enumerate(dates7):
            dt  = datetime.strptime(d, "%Y-%m-%d")
            lbl = f"{DAY_ABBR[dt.weekday()]}\n{d[5:]}"
            has_data = d in date_to_row
            if has_data:
                row = date_to_row[d]
                s   = compute_scores(row["activity_min"], row["screen_min"],
                                     row["fruit_veg_serves"], row["sleep_hours"],
                                     child["age"])
                dot = "🟢" if s["daily"] >= 0.80 else ("🟡" if s["daily"] >= 0.50 else "🔴")
                pin = "📌" if row.get("note") else ""
                btn_lbl = f"{dot} {pin}\n{d[5:]}"
            else:
                btn_lbl = f"⬜\n{d[5:]}"

            with day_btn_cols[i]:
                if st.button(btn_lbl, key=f"hm_day_{i}",
                             use_container_width=True, disabled=not has_data):
                    st.session_state["detail_day"] = date_to_row[d] if has_data else None

        # Clicked-day detail card
        if st.session_state.get("detail_day"):
            row = st.session_state["detail_day"]
            st.markdown("<div class='detail-card'>", unsafe_allow_html=True)
            dd_head, dd_metrics = st.columns([1, 3])
            with dd_head:
                dt_obj = datetime.strptime(row["date"], "%Y-%m-%d")
                st.markdown(f"#### {DAY_ABBR[dt_obj.weekday()]}, {row['date']}")
                if row.get("note"):
                    st.info(f"📌 **Note:** {row['note']}")
                    st.caption("This note explains today's results.")
                else:
                    st.caption("No note recorded.")
            with dd_metrics:
                dm1, dm2, dm3, dm4 = st.columns(4)
                dm1.metric("🏃 Activity",
                           f"{row['activity_min']:.0f} min",
                           "✅" if row["activity_min"] >= 60 else "❌")
                dm2.metric("📱 Screen",
                           f"{row['screen_min']:.0f} min",
                           "✅" if row["screen_min"] <= 120 else "❌")
                dm3.metric("🥦 Fruit & Veg",
                           f"{row['fruit_veg_serves']:.1f} srv",
                           "✅" if row["fruit_veg_serves"] >= fv_target(child["age"]) else "❌")
                dm4.metric("😴 Sleep",
                           f"{row['sleep_hours']:.1f} hr",
                           "✅" if row["sleep_hours"] >= sleep_range(child["age"])[0] else "❌")
            st.markdown("</div>", unsafe_allow_html=True)

        # ── Pattern insights ──────────────────────────────────
        insights = pattern_insights(hist, child["age"])
        if insights:
            st.markdown("**💡 Patterns this week:**")
            for ins in insights:
                st.markdown(
                    f"<div class='insight-box'>{ins}</div>",
                    unsafe_allow_html=True,
                )
    else:
        st.info("No data yet. Log your first day above to see the heatmap.")

    st.divider()

    # ════════════════════════════════════════════════════════
    # STREAK & HIGHLIGHTS  (bottom)
    # ════════════════════════════════════════════════════════
    if not hist.empty:
        last7 = hist.tail(7)

        streak = 0
        for v in reversed(hist["activity_min"].tolist()):
            if v >= ACTIVITY_TARGET_MIN: streak += 1
            else: break

        st.markdown("### 🔥 This Week's Highlights")
        hl1, hl2 = st.columns(2)
        with hl1:
            if streak >= 3:
                st.success(f"🔥 **{streak}-day activity streak!** Keep it going!")
            checks = [
                ("🏃 Activity",    (last7["activity_min"] >= 60).sum()),
                ("📱 Screen",      (last7["screen_min"] <= 120).sum()),
                ("🥦 Fruit & Veg", (last7["fruit_veg_serves"] >= fv_target(child["age"])).sum()),
                ("😴 Sleep",       (last7["sleep_hours"] >= sleep_range(child["age"])[0]).sum()),
            ]
            for lbl, met in checks:
                icon = "✅" if met >= 5 else ("⚠️" if met <= 2 else "")
                st.markdown(f"{icon}  **{lbl}** — on target {met} / 7 days")
        with hl2:
            best  = max(checks, key=lambda x: x[1])
            worst = min(checks, key=lambda x: x[1])
            st.markdown("<div class='streak-card'>", unsafe_allow_html=True)
            if (7 - streak) == 1 and streak > 0:
                st.markdown(
                    "*\"One more active day completes your best week! "
                    "Try a 20-min walk this evening.\"*"
                )
            elif best[1] >= 6:
                st.markdown(
                    f"*\"Amazing {best[0]} consistency! "
                    f"Focus on {worst[0]} next — small steps matter.\"*"
                )
            else:
                st.markdown(
                    f"*\"Every day counts. Tomorrow, focus on {worst[0]} "
                    f"— just one small improvement builds the habit.\"*"
                )
            st.markdown("</div>", unsafe_allow_html=True)

    # ── Footer ────────────────────────────────────────────────
    st.divider()
    st.caption(
        "⚠️ This tracker is an educational tool, not medical advice.  "
        "Data is stored for this browser session only.  \n"
        "Sources: Australian 24-Hour Movement Guidelines (Dept of Health, 2019) · "
        "WHO BMI-for-age reference · NHSD (AIHW) · AusPlay (Sport Australia)."
    )


if __name__ == "__main__":
    main()
