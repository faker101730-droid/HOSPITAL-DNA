import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="病院DNA", layout="wide")

DNA_ORDER = [
    "収益DNA",
    "集患DNA",
    "急性期DNA",
    "手術DNA",
    "地域連携DNA",
    "成長DNA",
    "リスク耐性DNA",
]

DEFAULT_WEIGHTS = {
    "収益DNA": {
        "inpatient_revenue_yoy": 0.30,
        "dpc_revenue_yoy": 0.25,
        "revenue_per_day_yoy": 0.20,
        "surgery_revenue_yoy": 0.15,
        "cumulative_inpatient_yoy": 0.10,
    },
    "集患DNA": {
        "referral_count_yoy": 0.35,
        "sr_yoy": 0.20,
        "new_admissions_yoy": 0.25,
        "area_balance": 0.10,
        "facility_spread": 0.10,
    },
    "急性期DNA": {
        "new_admissions_yoy": 0.30,
        "alos_fit": 0.20,
        "patient_days_yoy": 0.20,
        "revenue_per_day_yoy": 0.15,
        "bed_occupancy_fit": 0.15,
    },
    "手術DNA": {
        "surgery_count_yoy": 0.35,
        "surgery_revenue_yoy": 0.35,
        "surgery_unit_price_yoy": 0.15,
        "surgery_stability": 0.15,
    },
    "地域連携DNA": {
        "referral_count_yoy": 0.25,
        "sr_yoy": 0.20,
        "facility_spread": 0.20,
        "area_balance": 0.15,
        "facility_stability": 0.20,
    },
    "成長DNA": {
        "latest_improvement": 0.30,
        "cumulative_growth": 0.30,
        "three_month_trend": 0.20,
        "improved_metrics_ratio": 0.20,
    },
    "リスク耐性DNA": {
        "dept_dependency": 0.30,
        "facility_dependency": 0.25,
        "surgery_dependency_balance": 0.20,
        "monthly_stability": 0.15,
        "bed_capacity_buffer": 0.10,
    },
}

METRIC_LABELS = {
    "inpatient_revenue_yoy": "入院収入 前年同月比",
    "dpc_revenue_yoy": "DPC収入 前年同月比",
    "revenue_per_day_yoy": "日当円 前年同月比",
    "surgery_revenue_yoy": "手術収入 前年同月比",
    "cumulative_inpatient_yoy": "累計入院収入 前年同期間比",
    "referral_count_yoy": "紹介件数 前年同月比",
    "sr_yoy": "SR 前年同月比",
    "new_admissions_yoy": "新入院数 前年同月比",
    "area_balance": "エリア分散度",
    "facility_spread": "施設分散度",
    "alos_fit": "平均在院日数 適正度",
    "patient_days_yoy": "延べ患者数 前年同月比",
    "bed_occupancy_fit": "病床稼働 適正度",
    "surgery_count_yoy": "手術件数 前年同月比",
    "surgery_unit_price_yoy": "手術単価 前年同月比",
    "surgery_stability": "手術安定性",
    "facility_stability": "紹介元安定性",
    "latest_improvement": "直近改善度",
    "cumulative_growth": "累計成長度",
    "three_month_trend": "3か月トレンド",
    "improved_metrics_ratio": "改善項目比率",
    "dept_dependency": "診療科依存の低さ",
    "facility_dependency": "紹介元依存の低さ",
    "surgery_dependency_balance": "手術依存バランス",
    "monthly_stability": "月次安定性",
    "bed_capacity_buffer": "病床余力",
}


def safe_div(a, b, default=np.nan):
    try:
        if b is None or pd.isna(b) or b == 0:
            return default
        return a / b
    except Exception:
        return default


@st.cache_data(show_spinner=False)
def read_any(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(uploaded_file)
    raise ValueError("CSVまたはExcelファイルをアップロードしてください。")


def prep_month_col(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "year_month" not in out.columns:
        raise ValueError("year_month列が必要です。")
    out["year_month"] = pd.to_datetime(out["year_month"].astype(str), errors="coerce")
    out = out.dropna(subset=["year_month"]).copy()
    out["year"] = out["year_month"].dt.year
    out["month"] = out["year_month"].dt.month
    out["ym_label"] = out["year_month"].dt.strftime("%Y-%m")
    return out.sort_values("year_month")


def latest_available_month(dfs):
    months = []
    for df in dfs:
        if df is not None and not df.empty and "year_month" in df.columns:
            months.extend(df["year_month"].dropna().tolist())
    return max(months) if months else None


def aggregate_month(df: pd.DataFrame, target_month: pd.Timestamp, group_col: str | None = None) -> pd.DataFrame:
    cur = df[df["year_month"] == target_month].copy()
    if cur.empty:
        return pd.DataFrame()
    num_cols = cur.select_dtypes(include=[np.number]).columns.tolist()
    if group_col and group_col in cur.columns:
        return cur.groupby(group_col, as_index=False)[num_cols].sum()
    return pd.DataFrame([cur[num_cols].sum()])


def yoy_from_df(df: pd.DataFrame | None, target_month: pd.Timestamp, value_col: str, group_col: str | None = None):
    if df is None or df.empty or value_col not in df.columns:
        return np.nan
    cur = df[df["year_month"] == target_month].copy()
    prev = df[df["year_month"] == target_month - pd.DateOffset(years=1)].copy()
    if cur.empty or prev.empty:
        return np.nan
    if group_col and group_col in df.columns:
        cur_val = cur.groupby(group_col)[value_col].sum().sum()
        prev_val = prev.groupby(group_col)[value_col].sum().sum()
    else:
        cur_val = cur[value_col].sum()
        prev_val = prev[value_col].sum()
    return safe_div(cur_val, prev_val)


def cumulative_yoy(df: pd.DataFrame | None, target_month: pd.Timestamp, value_col: str):
    if df is None or df.empty or value_col not in df.columns:
        return np.nan
    cur = df[(df["year"] == target_month.year) & (df["month"] <= target_month.month)][value_col].sum()
    prev = df[(df["year"] == target_month.year - 1) & (df["month"] <= target_month.month)][value_col].sum()
    return safe_div(cur, prev)


def score_ratio(value: float, center: float = 1.0, spread: float = 0.10) -> float:
    if pd.isna(value):
        return np.nan
    return float(np.clip(50 + ((value - center) / spread) * 25, 0, 100))


def score_range_fit(value: float, low: float, high: float, soft_margin: float) -> float:
    if pd.isna(value):
        return np.nan
    if low <= value <= high:
        return 100.0
    diff = low - value if value < low else value - high
    return float(np.clip(100 - (diff / soft_margin) * 50, 0, 100))


def normalized_hhi(values):
    arr = np.array([v for v in values if pd.notna(v) and v >= 0], dtype=float)
    if len(arr) == 0:
        return np.nan
    total = arr.sum()
    if total <= 0:
        return np.nan
    shares = arr / total
    hhi = np.sum(shares**2)
    min_hhi = 1 / len(arr)
    return float((hhi - min_hhi) / (1 - min_hhi)) if (1 - min_hhi) != 0 else 1.0


def dispersion_to_score(values):
    hhi = normalized_hhi(values)
    if pd.isna(hhi):
        return np.nan
    return float(np.clip(100 - hhi * 100, 0, 100))


def stability_score(values: pd.Series) -> float:
    s = pd.to_numeric(values, errors="coerce").dropna()
    if len(s) < 4:
        return np.nan
    cv = safe_div(s.std(ddof=0), s.mean())
    if pd.isna(cv):
        return np.nan
    return float(np.clip(100 - cv * 120, 0, 100))


def linear_trend_score(values: pd.Series):
    s = pd.to_numeric(values, errors="coerce").dropna()
    if len(s) < 3:
        return np.nan
    x = np.arange(len(s))
    slope = np.polyfit(x, s.values, 1)[0]
    mean = s.mean()
    rate = safe_div(slope, mean, default=0)
    return score_ratio(1 + rate * 6, center=1.0, spread=0.08)


def weighted_score(metric_scores: dict, weights: dict):
    usable = [(k, v) for k, v in metric_scores.items() if k in weights and pd.notna(v)]
    if not usable:
        return np.nan
    weight_sum = sum(weights[k] for k, _ in usable)
    return float(sum(v * weights[k] for k, v in usable) / weight_sum) if weight_sum else np.nan


def score_label(score: float):
    if pd.isna(score):
        return "判定不可"
    if score >= 85:
        return "非常に強い"
    if score >= 70:
        return "強い"
    if score >= 55:
        return "標準以上"
    if score >= 40:
        return "課題あり"
    return "要改善"


def overall_type(scores: dict):
    valid = {k: v for k, v in scores.items() if pd.notna(v)}
    if not valid:
        return "判定不可"
    top = sorted(valid.items(), key=lambda x: x[1], reverse=True)
    top_names = [name for name, _ in top[:2]]
    mapping = {
        frozenset(["収益DNA", "急性期DNA"]): "高回転急性期・収益牽引型",
        frozenset(["収益DNA", "手術DNA"]): "手術牽引・高収益型",
        frozenset(["集患DNA", "地域連携DNA"]): "紹介拡大・地域連携型",
        frozenset(["成長DNA", "急性期DNA"]): "成長加速・急性期強化型",
        frozenset(["リスク耐性DNA", "収益DNA"]): "安定運用・高収益型",
    }
    return mapping.get(frozenset(top_names), f"{top_names[0].replace('DNA', '')}優位型")


def top_strengths(scores: dict, n: int = 3):
    valid = [(k, v) for k, v in scores.items() if pd.notna(v)]
    return [f"{k}（{v:.0f}点）" for k, v in sorted(valid, key=lambda x: x[1], reverse=True)[:n]]


def top_issues(scores: dict, n: int = 3):
    valid = [(k, v) for k, v in scores.items() if pd.notna(v)]
    return [f"{k}（{v:.0f}点）" for k, v in sorted(valid, key=lambda x: x[1])[:n]]


def priority_actions(scores: dict):
    actions = []
    low = sorted([(k, v) for k, v in scores.items() if pd.notna(v)], key=lambda x: x[1])
    for name, _ in low[:3]:
        if name == "集患DNA":
            actions.append("紹介件数・SR・新入院流入の強化を優先")
        elif name == "地域連携DNA":
            actions.append("紹介元の偏在是正と新規施設開拓を優先")
        elif name == "急性期DNA":
            actions.append("新入院確保と在院日数の適正化を優先")
        elif name == "手術DNA":
            actions.append("重点術式の件数増と手術単価の維持を優先")
        elif name == "収益DNA":
            actions.append("入院収入と日当円の改善を優先")
        elif name == "成長DNA":
            actions.append("改善速度の高いKPIへ資源集中を優先")
        elif name == "リスク耐性DNA":
            actions.append("依存分散と月次変動の平準化を優先")
    return actions


def format_ratio_text(value: float) -> str:
    return "-" if pd.isna(value) else f"{value * 100:.1f}%"


def card(title: str, value: str, caption: str = ""):
    st.markdown(
        f"""
        <div style="padding:16px 18px;border:1px solid rgba(120,120,120,0.22);border-radius:18px;background:rgba(250,250,250,0.03);height:100%;">
            <div style="font-size:14px;color:#6b7280;margin-bottom:8px;">{title}</div>
            <div style="font-size:28px;font-weight:700;line-height:1.1;">{value}</div>
            <div style="font-size:13px;color:#6b7280;margin-top:8px;">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def radar_figure(scores_now: dict, scores_prev: dict | None = None):
    categories = DNA_ORDER + [DNA_ORDER[0]]
    now_vals = [scores_now.get(k, np.nan) for k in DNA_ORDER] + [scores_now.get(DNA_ORDER[0], np.nan)]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=now_vals, theta=categories, fill="toself", name="評価月", line=dict(width=2)))
    if scores_prev:
        prev_vals = [scores_prev.get(k, np.nan) for k in DNA_ORDER] + [scores_prev.get(DNA_ORDER[0], np.nan)]
        fig.add_trace(go.Scatterpolar(r=prev_vals, theta=categories, fill="none", name="前年同月", line=dict(width=2, dash="dash")))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=True,
        height=520,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig


def calc_hospital_dna(hospital_df, dept_df, referral_df, facility_df, target_month, alos_low, alos_high, occupancy_low, occupancy_high):
    metric_scores = {}

    metric_scores["inpatient_revenue_yoy"] = score_ratio(yoy_from_df(hospital_df, target_month, "inpatient_revenue"))
    metric_scores["dpc_revenue_yoy"] = score_ratio(yoy_from_df(hospital_df, target_month, "dpc_revenue"))
    metric_scores["revenue_per_day_yoy"] = score_ratio(yoy_from_df(hospital_df, target_month, "revenue_per_day"))
    metric_scores["surgery_revenue_yoy"] = score_ratio(yoy_from_df(hospital_df, target_month, "surgery_revenue"))
    metric_scores["cumulative_inpatient_yoy"] = score_ratio(cumulative_yoy(hospital_df, target_month, "inpatient_revenue"))
    metric_scores["referral_count_yoy"] = score_ratio(yoy_from_df(referral_df, target_month, "referral_count"))
    metric_scores["sr_yoy"] = score_ratio(yoy_from_df(referral_df, target_month, "sr"))
    metric_scores["new_admissions_yoy"] = score_ratio(yoy_from_df(hospital_df, target_month, "new_admissions"))
    metric_scores["patient_days_yoy"] = score_ratio(yoy_from_df(hospital_df, target_month, "patient_days"))
    metric_scores["surgery_count_yoy"] = score_ratio(yoy_from_df(hospital_df, target_month, "surgery_count"))

    if hospital_df is not None and not hospital_df.empty:
        cur = hospital_df[hospital_df["year_month"] == target_month]
        prev = hospital_df[hospital_df["year_month"] == target_month - pd.DateOffset(years=1)]
        if not cur.empty and not prev.empty:
            cur_price = safe_div(cur["surgery_revenue"].sum(), cur["surgery_count"].sum())
            prev_price = safe_div(prev["surgery_revenue"].sum(), prev["surgery_count"].sum())
            metric_scores["surgery_unit_price_yoy"] = score_ratio(safe_div(cur_price, prev_price))
        else:
            metric_scores["surgery_unit_price_yoy"] = np.nan
    else:
        metric_scores["surgery_unit_price_yoy"] = np.nan

    latest_h = aggregate_month(hospital_df, target_month)
    if not latest_h.empty:
        latest_h = latest_h.iloc[0]
        metric_scores["alos_fit"] = score_range_fit(latest_h.get("alos", np.nan), alos_low, alos_high, soft_margin=2.0)
        metric_scores["bed_occupancy_fit"] = score_range_fit(latest_h.get("bed_occupancy", np.nan), occupancy_low, occupancy_high, soft_margin=5.0)
    else:
        metric_scores["alos_fit"] = np.nan
        metric_scores["bed_occupancy_fit"] = np.nan

    if referral_df is not None and not referral_df.empty and "area" in referral_df.columns:
        area_cur = referral_df[referral_df["year_month"] == target_month]
        metric_scores["area_balance"] = dispersion_to_score(area_cur.groupby("area")["referral_count"].sum().tolist())
    else:
        metric_scores["area_balance"] = np.nan

    if facility_df is not None and not facility_df.empty and "facility_name" in facility_df.columns:
        fac_cur = facility_df[facility_df["year_month"] == target_month]
        metric_scores["facility_spread"] = dispersion_to_score(fac_cur.groupby("facility_name")["referral_count"].sum().tolist())
        fac_month = facility_df[facility_df["year_month"] <= target_month].groupby("year_month")["referral_count"].sum()
        metric_scores["facility_stability"] = stability_score(fac_month)
    else:
        metric_scores["facility_spread"] = np.nan
        metric_scores["facility_stability"] = np.nan

    if hospital_df is not None and not hospital_df.empty:
        recent_h = hospital_df[hospital_df["year_month"] <= target_month].sort_values("year_month").tail(6)
        metric_scores["surgery_stability"] = stability_score(recent_h["surgery_count"])
        trend_base = recent_h.groupby("year_month")["inpatient_revenue"].sum()
        metric_scores["three_month_trend"] = linear_trend_score(trend_base.tail(3))
        metric_scores["monthly_stability"] = stability_score(recent_h["inpatient_revenue"])

        yoy_metrics = [
            yoy_from_df(hospital_df, target_month, "inpatient_revenue"),
            yoy_from_df(hospital_df, target_month, "dpc_revenue"),
            yoy_from_df(hospital_df, target_month, "new_admissions"),
            yoy_from_df(hospital_df, target_month, "patient_days"),
            yoy_from_df(hospital_df, target_month, "revenue_per_day"),
            yoy_from_df(hospital_df, target_month, "surgery_revenue"),
        ]
        clean = [x for x in yoy_metrics if pd.notna(x)]
        improved_ratio = np.mean([1 if x >= 1 else 0 for x in clean]) if clean else np.nan
        metric_scores["improved_metrics_ratio"] = np.nan if pd.isna(improved_ratio) else improved_ratio * 100
        avg_yoy = np.mean(clean) if clean else np.nan
        metric_scores["latest_improvement"] = score_ratio(avg_yoy)
        cum_vals = [
            cumulative_yoy(hospital_df, target_month, "inpatient_revenue"),
            cumulative_yoy(hospital_df, target_month, "dpc_revenue"),
        ]
        cum_clean = [x for x in cum_vals if pd.notna(x)]
        metric_scores["cumulative_growth"] = score_ratio(np.mean(cum_clean)) if cum_clean else np.nan
    else:
        metric_scores["surgery_stability"] = np.nan
        metric_scores["three_month_trend"] = np.nan
        metric_scores["monthly_stability"] = np.nan
        metric_scores["improved_metrics_ratio"] = np.nan
        metric_scores["latest_improvement"] = np.nan
        metric_scores["cumulative_growth"] = np.nan

    if dept_df is not None and not dept_df.empty and "department" in dept_df.columns:
        dept_cur = dept_df[dept_df["year_month"] == target_month].groupby("department")["inpatient_revenue"].sum()
        metric_scores["dept_dependency"] = dispersion_to_score(dept_cur.tolist())
        surg_by_dept = dept_df[dept_df["year_month"] == target_month].groupby("department")["surgery_revenue"].sum()
        metric_scores["surgery_dependency_balance"] = dispersion_to_score(surg_by_dept.tolist())
    else:
        metric_scores["dept_dependency"] = np.nan
        metric_scores["surgery_dependency_balance"] = np.nan

    if facility_df is not None and not facility_df.empty:
        fac_cur = facility_df[facility_df["year_month"] == target_month].groupby("facility_name")["referral_count"].sum()
        metric_scores["facility_dependency"] = dispersion_to_score(fac_cur.tolist())
    else:
        metric_scores["facility_dependency"] = np.nan

    if hospital_df is not None and not hospital_df.empty and "bed_occupancy" in hospital_df.columns:
        latest_occ = hospital_df[hospital_df["year_month"] == target_month]["bed_occupancy"].mean()
        metric_scores["bed_capacity_buffer"] = float(np.clip(100 - max(latest_occ - occupancy_high, 0) * 8, 0, 100)) if pd.notna(latest_occ) else np.nan
    else:
        metric_scores["bed_capacity_buffer"] = np.nan

    dna_scores = {}
    detail = {}
    for dna in DNA_ORDER:
        weights = DEFAULT_WEIGHTS[dna]
        dna_metric_scores = {k: metric_scores.get(k, np.nan) for k in weights.keys()}
        dna_scores[dna] = weighted_score(dna_metric_scores, weights)
        detail[dna] = dna_metric_scores

    return dna_scores, detail, metric_scores


def calc_prev_scores(hospital_df, dept_df, referral_df, facility_df, target_month, alos_low, alos_high, occupancy_low, occupancy_high):
    prev_month = target_month - pd.DateOffset(years=1)
    all_months = []
    for df in [hospital_df, dept_df, referral_df, facility_df]:
        if df is not None and not df.empty:
            all_months.extend(df["year_month"].unique().tolist())
    if prev_month not in all_months:
        return None
    scores, _, _ = calc_hospital_dna(hospital_df, dept_df, referral_df, facility_df, prev_month, alos_low, alos_high, occupancy_low, occupancy_high)
    return scores


def build_summary(scores: dict):
    s = sorted([(k, v) for k, v in scores.items() if pd.notna(v)], key=lambda x: x[1], reverse=True)
    if not s:
        return "判定可能なデータが不足しています。"
    top = s[0][0]
    low = sorted(s, key=lambda x: x[1])[0][0]
    return f"{top}が強みとして表れており、全体としては{overall_type(scores)}です。一方で{low}は改善余地があり、ここを強化すると病院全体のバランスがさらに良くなります。"


def metric_text(metric_key: str, score: float):
    label = METRIC_LABELS.get(metric_key, metric_key)
    return f"{label}：{score:.0f}点" if pd.notna(score) else f"{label}：-"


def calc_dept_scores(dept_df, target_month, alos_low, alos_high):
    if dept_df is None or dept_df.empty or "department" not in dept_df.columns:
        return pd.DataFrame()
    depts = sorted(dept_df["department"].dropna().unique().tolist())
    rows = []
    for dept in depts:
        part = dept_df[dept_df["department"] == dept].copy()
        if part.empty:
            continue
        metrics = {}
        metrics["inpatient_revenue_yoy"] = score_ratio(yoy_from_df(part, target_month, "inpatient_revenue"))
        metrics["dpc_revenue_yoy"] = score_ratio(yoy_from_df(part, target_month, "dpc_revenue"))
        metrics["revenue_per_day_yoy"] = score_ratio(yoy_from_df(part, target_month, "revenue_per_day"))
        metrics["surgery_revenue_yoy"] = score_ratio(yoy_from_df(part, target_month, "surgery_revenue"))
        metrics["new_admissions_yoy"] = score_ratio(yoy_from_df(part, target_month, "new_admissions"))
        metrics["patient_days_yoy"] = score_ratio(yoy_from_df(part, target_month, "patient_days"))
        metrics["surgery_count_yoy"] = score_ratio(yoy_from_df(part, target_month, "surgery_count"))
        metrics["cumulative_inpatient_yoy"] = score_ratio(cumulative_yoy(part, target_month, "inpatient_revenue"))

        cur = part[part["year_month"] == target_month]
        prev = part[part["year_month"] == target_month - pd.DateOffset(years=1)]
        if not cur.empty and not prev.empty:
            cur_price = safe_div(cur["surgery_revenue"].sum(), cur["surgery_count"].sum())
            prev_price = safe_div(prev["surgery_revenue"].sum(), prev["surgery_count"].sum())
            metrics["surgery_unit_price_yoy"] = score_ratio(safe_div(cur_price, prev_price))
        else:
            metrics["surgery_unit_price_yoy"] = np.nan

        latest = aggregate_month(part, target_month)
        metrics["alos_fit"] = score_range_fit(latest.iloc[0]["alos"], alos_low, alos_high, 2.0) if not latest.empty else np.nan
        recent = part[part["year_month"] <= target_month].sort_values("year_month").tail(6)
        metrics["surgery_stability"] = stability_score(recent["surgery_count"])
        metrics["three_month_trend"] = linear_trend_score(recent.groupby("year_month")["inpatient_revenue"].sum().tail(3))
        metrics["monthly_stability"] = stability_score(recent["inpatient_revenue"])

        yoy_metrics = [
            yoy_from_df(part, target_month, "inpatient_revenue"),
            yoy_from_df(part, target_month, "dpc_revenue"),
            yoy_from_df(part, target_month, "new_admissions"),
            yoy_from_df(part, target_month, "patient_days"),
            yoy_from_df(part, target_month, "revenue_per_day"),
            yoy_from_df(part, target_month, "surgery_revenue"),
        ]
        clean = [x for x in yoy_metrics if pd.notna(x)]
        metrics["improved_metrics_ratio"] = np.mean([1 if x >= 1 else 0 for x in clean]) * 100 if clean else np.nan
        metrics["latest_improvement"] = score_ratio(np.mean(clean)) if clean else np.nan
        cum_vals = [cumulative_yoy(part, target_month, "inpatient_revenue"), cumulative_yoy(part, target_month, "dpc_revenue")]
        cum_clean = [x for x in cum_vals if pd.notna(x)]
        metrics["cumulative_growth"] = score_ratio(np.mean(cum_clean)) if cum_clean else np.nan

        dna_scores = {
            "収益DNA": weighted_score(metrics, DEFAULT_WEIGHTS["収益DNA"]),
            "集患DNA": weighted_score(metrics, {"new_admissions_yoy": 0.60, "latest_improvement": 0.40}),
            "急性期DNA": weighted_score(metrics, {"new_admissions_yoy": 0.35, "alos_fit": 0.25, "patient_days_yoy": 0.20, "revenue_per_day_yoy": 0.20}),
            "手術DNA": weighted_score(metrics, DEFAULT_WEIGHTS["手術DNA"]),
            "地域連携DNA": weighted_score(metrics, {"latest_improvement": 0.50, "new_admissions_yoy": 0.50}),
            "成長DNA": weighted_score(metrics, DEFAULT_WEIGHTS["成長DNA"]),
            "リスク耐性DNA": weighted_score(metrics, {"monthly_stability": 0.50, "surgery_stability": 0.30, "alos_fit": 0.20}),
        }
        overall = np.nanmean(list(dna_scores.values())) if any(pd.notna(v) for v in dna_scores.values()) else np.nan
        row = {"department": dept, "総合DNA": overall}
        row.update(dna_scores)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("総合DNA", ascending=False)


# -------------------------
# Sidebar
# -------------------------
st.title("🧬 病院DNA")
st.caption("病院の体質を、収益・集患・急性期・手術・地域連携・成長・リスク耐性の7軸で可視化")

with st.sidebar:
    st.header("データ入力")
    hospital_file = st.file_uploader("1. hospital_monthly", type=["csv", "xlsx", "xls"])
    dept_file = st.file_uploader("2. dept_monthly", type=["csv", "xlsx", "xls"])
    referral_file = st.file_uploader("3. referral_monthly", type=["csv", "xlsx", "xls"])
    facility_file = st.file_uploader("4. referral_facility_monthly", type=["csv", "xlsx", "xls"])

    st.header("評価設定")
    alos_low = st.number_input("在院日数 適正下限", value=12.0, step=0.1)
    alos_high = st.number_input("在院日数 適正上限", value=16.0, step=0.1)
    occupancy_low = st.number_input("病床稼働 適正下限", value=85.0, step=0.5)
    occupancy_high = st.number_input("病床稼働 適正上限", value=94.0, step=0.5)

    st.markdown("---")
    st.markdown("**推奨列名**")
    st.code(
        """hospital_monthly:
year_month, inpatient_revenue, dpc_revenue, patient_days, new_admissions, alos, revenue_per_day, surgery_count, surgery_revenue, bed_occupancy

dept_monthly:
year_month, department, inpatient_revenue, dpc_revenue, patient_days, new_admissions, alos, revenue_per_day, surgery_count, surgery_revenue

referral_monthly:
year_month, area, referral_count, sr, institution_count

referral_facility_monthly:
year_month, area, facility_name, referral_count, sr""",
        language="text",
    )


def load_df(uploaded):
    if uploaded is None:
        return None
    return prep_month_col(read_any(uploaded))


try:
    hospital_df = load_df(hospital_file)
    dept_df = load_df(dept_file)
    referral_df = load_df(referral_file)
    facility_df = load_df(facility_file)
except Exception as e:
    st.error(f"データ読込エラー: {e}")
    st.stop()

if hospital_df is None and dept_df is None and referral_df is None and facility_df is None:
    st.info("左サイドバーからデータをアップロードすると、病院DNAの判定が表示されます。")
    st.stop()

latest_month = latest_available_month([hospital_df, dept_df, referral_df, facility_df])
all_months = sorted(
    set(
        pd.concat(
            [df[["year_month"]] for df in [hospital_df, dept_df, referral_df, facility_df] if df is not None and not df.empty],
            axis=0,
        )["year_month"].dropna().tolist()
    )
)

selected_label = st.selectbox("評価月", [m.strftime("%Y-%m") for m in all_months], index=len(all_months) - 1)
target_month = pd.to_datetime(selected_label + "-01")

hospital_scores, hospital_detail, metric_scores = calc_hospital_dna(
    hospital_df, dept_df, referral_df, facility_df, target_month, alos_low, alos_high, occupancy_low, occupancy_high
)
prev_scores = calc_prev_scores(hospital_df, dept_df, referral_df, facility_df, target_month, alos_low, alos_high, occupancy_low, occupancy_high)

overall_score = float(np.nanmean(list(hospital_scores.values()))) if any(pd.notna(v) for v in hospital_scores.values()) else np.nan
summary_text = build_summary(hospital_scores)
strengths = top_strengths(hospital_scores)
issues = top_issues(hospital_scores)
actions = priority_actions(hospital_scores)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "総合",
    "レーダー",
    "DNA詳細",
    "診療科別",
    "推移",
    "データ確認",
])

with tab1:
    c1, c2, c3 = st.columns(3)
    with c1:
        card("総合タイプ", overall_type(hospital_scores), target_month.strftime("評価月: %Y-%m"))
    with c2:
        card("総合DNAスコア", "-" if pd.isna(overall_score) else f"{overall_score:.0f}点", "7DNA平均")
    with c3:
        card("総評", score_label(overall_score), "全体判定")

    st.markdown("### サマリ")
    st.info(summary_text)

    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown("#### 強み")
        for x in strengths:
            st.write(f"- {x}")
    with s2:
        st.markdown("#### 課題")
        for x in issues:
            st.write(f"- {x}")
    with s3:
        st.markdown("#### 改善優先順位")
        for x in actions:
            st.write(f"- {x}")

    st.markdown("### 7DNAスコア")
    score_df = pd.DataFrame({"DNA": list(hospital_scores.keys()), "score": list(hospital_scores.values())})
    st.dataframe(score_df, use_container_width=True, hide_index=True)

with tab2:
    st.plotly_chart(radar_figure(hospital_scores, prev_scores), use_container_width=True)

with tab3:
    for dna in DNA_ORDER:
        st.markdown(f"### {dna}")
        col1, col2 = st.columns([1, 2])
        with col1:
            card(dna, "-" if pd.isna(hospital_scores[dna]) else f"{hospital_scores[dna]:.0f}点", score_label(hospital_scores[dna]))
        with col2:
            detail_lines = [metric_text(k, v) for k, v in hospital_detail[dna].items()]
            st.write(" / ".join(detail_lines))
            if pd.notna(hospital_scores[dna]):
                if hospital_scores[dna] >= 70:
                    st.success(f"{dna}は強い水準です。現在の優位性を維持しつつ、他軸へ波及させるとさらに面白いです。")
                elif hospital_scores[dna] >= 55:
                    st.info(f"{dna}は標準以上です。ピカピカではないが、十分に戦える領域です。")
                else:
                    st.warning(f"{dna}は改善余地があります。ここを底上げすると全体のDNAバランスがかなり整います。")

with tab4:
    dept_score_df = calc_dept_scores(dept_df, target_month, alos_low, alos_high)
    if dept_score_df.empty:
        st.info("診療科別DNAを表示するには dept_monthly データが必要です。")
    else:
        c1, c2 = st.columns([1.2, 1.8])
        with c1:
            st.dataframe(dept_score_df, use_container_width=True, hide_index=True)
        with c2:
            dept = st.selectbox("診療科選択", dept_score_df["department"].tolist())
            row = dept_score_df[dept_score_df["department"] == dept].iloc[0]
            dept_scores = {dna: row[dna] for dna in DNA_ORDER}
            st.plotly_chart(radar_figure(dept_scores), use_container_width=True)
            st.markdown("#### 診療科コメント")
            st.write(f"**{dept}** は **{overall_type(dept_scores)}** に近い体質です。")
            st.write("強み：" + "、".join(top_strengths(dept_scores, 2)))
            st.write("課題：" + "、".join(top_issues(dept_scores, 2)))

with tab5:
    if hospital_df is None or hospital_df.empty:
        st.info("推移表示には hospital_monthly が必要です。")
    else:
        history_rows = []
        months = sorted(hospital_df["year_month"].dropna().unique().tolist())
        for m in months:
            scores_m, _, _ = calc_hospital_dna(hospital_df, dept_df, referral_df, facility_df, pd.to_datetime(m), alos_low, alos_high, occupancy_low, occupancy_high)
            row = {"year_month": pd.to_datetime(m)}
            row.update(scores_m)
            row["総合DNA"] = np.nanmean(list(scores_m.values())) if any(pd.notna(v) for v in scores_m.values()) else np.nan
            history_rows.append(row)
        hist = pd.DataFrame(history_rows).sort_values("year_month")
        plot_cols = ["総合DNA"] + DNA_ORDER
        select_cols = st.multiselect("表示指標", plot_cols, default=["総合DNA", "収益DNA", "集患DNA", "急性期DNA"])
        fig = go.Figure()
        for col in select_cols:
            fig.add_trace(go.Scatter(x=hist["year_month"], y=hist[col], mode="lines+markers", name=col))
        fig.update_layout(height=460, margin=dict(l=20, r=20, t=40, b=20), xaxis_title="月", yaxis_title="スコア")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(hist.assign(year_month=hist["year_month"].dt.strftime("%Y-%m")), use_container_width=True, hide_index=True)

with tab6:
    st.markdown("### データ確認")
    for title, df in [
        ("hospital_monthly", hospital_df),
        ("dept_monthly", dept_df),
        ("referral_monthly", referral_df),
        ("referral_facility_monthly", facility_df),
    ]:
        st.markdown(f"#### {title}")
        if df is None or df.empty:
            st.write("未読込")
        else:
            st.write(f"行数: {len(df):,} / 列数: {len(df.columns)}")
            st.dataframe(df.head(20), use_container_width=True, hide_index=True)
