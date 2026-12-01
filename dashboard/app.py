from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DATA = ROOT / "data" / "processed"

MODEL_LABELS = {
    "persistence": "Persistence",
    "seasonal_naive": "Seasonal naive",
    "ridge": "Ridge",
    "lightgbm": "LightGBM",
    "chronos2": "Chronos-2",
    "cnn": "1D-CNN",
    "lstm": "LSTM",
    "tcn": "TCN",
    "ebamtn": "EBAMTN-lite",
    "cpmtcn": "CP-MTCN",
    "cpmtcn_no_exchange": "CP-MTCN · no exchange",
    "cpmtcn_soft": "CP-MTCN · soft physics",
}
MODEL_COLORS = {
    "Persistence": "#697895",
    "Seasonal naive": "#45526c",
    "Ridge": "#f0b86e",
    "LightGBM": "#b8f26b",
    "Chronos-2": "#ff7f72",
    "1D-CNN": "#52b7ff",
    "LSTM": "#8ea1ff",
    "TCN": "#54e6ff",
    "EBAMTN-lite": "#d293ff",
    "CP-MTCN": "#9f7aea",
    "CP-MTCN · no exchange": "#f39ac7",
    "CP-MTCN · soft physics": "#ff9f68",
}
HORIZONS = [1, 6, 12, 24]


st.set_page_config(
    page_title="AERION · PM Intelligence Lab",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(f"<style>{(Path(__file__).parent / 'theme.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def csv(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / name)


@st.cache_data(show_spinner=False)
def json_file(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def processed_context() -> tuple[list[str], np.ndarray]:
    meta = json_file(DATA / "metadata.json")
    with np.load(DATA / "dataset.npz") as z:
        timestamps = z["timestamps"]
    return meta["stations"], timestamps


@st.cache_data(show_spinner=False, max_entries=16)
def forecast_cache(model: str, seed: int) -> dict[str, np.ndarray]:
    path = OUT / model / f"seed_{seed}" / "forecasts.npz"
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def labelled(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if "model" in result:
        result["model_label"] = result["model"].map(MODEL_LABELS).fillna(result["model"])
    return result


def color_scale() -> alt.Scale:
    names = list(MODEL_COLORS)
    return alt.Scale(domain=names, range=[MODEL_COLORS[x] for x in names])


def chart_theme(chart: alt.Chart, height: int = 360) -> alt.Chart:
    return (
        chart.properties(height=height)
        .configure_view(strokeOpacity=0)
        .configure_axis(
            gridColor="#26344f",
            gridOpacity=0.55,
            domainColor="#384764",
            tickColor="#384764",
            labelColor="#9dacC6",
            titleColor="#c8d4e8",
            labelFont="DM Sans",
            titleFont="DM Sans",
            labelFontSize=12,
            titleFontSize=13,
        )
        .configure_legend(
            labelColor="#b9c5da",
            titleColor="#e6edfa",
            labelFont="DM Sans",
            titleFont="DM Sans",
            orient="bottom",
        )
        .configure_title(color="#eef4ff", font="Space Grotesk", fontSize=17, anchor="start")
        .configure(background="transparent")
    )


def section(kicker: str, title: str, copy: str) -> None:
    st.markdown(
        f'<div class="section-kicker">{kicker}</div><div class="section-title">{title}</div>'
        f'<div class="section-copy">{copy}</div>',
        unsafe_allow_html=True,
    )


def hero(eyebrow: str, title: str, copy: str, chips: list[str]) -> None:
    chip_html = "".join(f'<span class="chip {"live" if i == 0 else ""}">{x}</span>' for i, x in enumerate(chips))
    st.markdown(
        f'<section class="hero"><div class="eyebrow">{eyebrow}</div><h1>{title}</h1>'
        f'<div class="hero-copy">{copy}</div><div class="hero-row">{chip_html}</div></section>',
        unsafe_allow_html=True,
    )


def winner_card(label: str, name: str, score: str, note: str, accent: str) -> None:
    st.markdown(
        f'<div class="winner-card" style="--accent:{accent}"><div class="winner-label">{label}</div>'
        f'<div class="winner-name">{name}</div><div class="winner-score">{score}</div>'
        f'<div class="winner-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def insight(title: str, copy: str) -> None:
    st.markdown(f'<div class="insight"><strong>{title}</strong><span>{copy}</span></div>', unsafe_allow_html=True)


def sidebar() -> str:
    st.sidebar.markdown(
        '<div class="brand"><div class="brand-mark"></div><div><div class="brand-name">AERION</div>'
        '<div class="brand-sub">PM intelligence lab</div></div></div>',
        unsafe_allow_html=True,
    )
    page = st.sidebar.radio(
        "Navigate",
        ["Mission Control", "Model Arena", "Cross-Pollutant Lab", "Station Observatory", "Forecast Theater", "Project Story"],
        label_visibility="collapsed",
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Experiment status**")
    st.sidebar.caption("14 / 14 core neural runs")
    st.sidebar.progress(1.0)
    st.sidebar.caption("24 / 24 controlled value runs")
    st.sidebar.progress(1.0)
    st.sidebar.caption("15 / 15 automated checks")
    st.sidebar.progress(1.0)
    st.sidebar.markdown("---")
    st.sidebar.caption("RTX 3050 · 21 stations · 24 h direct forecast")
    return page


def mission_control() -> None:
    metrics = labelled(csv("aggregate_metrics.csv"))
    audit = json_file(OUT / "audit.json")
    hero(
        "Forecast operations / complete",
        'See the atmosphere <span>before it arrives.</span>',
        "An interactive command center for 296,100 station-hours, twelve forecasting families, and one question: when does one particle fraction help predict the other?",
        ["All systems verified", "21 stations", "168 h context", "24 h horizon", "RTX 3050"],
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Station-hours", f"{audit['total_rows']:,}", "complete hourly grid")
    c2.metric("Forecast requests", "11,823", "shared test origins")
    c3.metric("Model families", "12", "naive → foundation")
    c4.metric("Forecast caches", "41", "reproducible artifacts")
    c5.metric("Physical violations", "0", "hard CP-MTCN")

    section("The winning stack", "Different horizons. Different champions.", "The benchmark refuses a one-model-fits-all story. These are the strongest observed test results under one leak-free protocol.")
    cols = st.columns(4)
    with cols[0]:
        winner_card("PM2.5 · 1 hour", "LightGBM", "RMSE 3.947", "9.6% skill vs persistence", "#b8f26b")
    with cols[1]:
        winner_card("PM10 · 1 hour", "Chronos-2", "RMSE 5.363", "zero-shot foundation model", "#ff7f72")
    with cols[2]:
        winner_card("General deep model", "TCN", "4 horizon wins", "best trained all-rounder", "#54e6ff")
    with cols[3]:
        winner_card("Physics guarantee", "CP-MTCN", "PM10 ≥ PM2.5", "zero violations by construction", "#9f7aea")

    section("Live benchmark", "The horizon changes the answer.", "Filter the arena by pollutant and model. Bands show seed variability where two neural runs exist.")
    control_a, control_b = st.columns([1, 3])
    pollutant = control_a.radio("Pollutant", ["PM2.5", "PM10"], index=0, horizontal=True, key="overview_pollutant")
    available = metrics["model_label"].drop_duplicates().tolist()
    defaults = [x for x in ["LightGBM", "Chronos-2", "TCN", "CP-MTCN", "Persistence"] if x in available]
    selected = control_b.multiselect("Models in view", available, default=defaults, key="overview_models")
    plot = metrics[(metrics.pollutant == pollutant) & metrics.model_label.isin(selected)].copy()
    band = (
        alt.Chart(plot.dropna(subset=["rmse_std"]))
        .mark_errorband(opacity=0.12)
        .encode(
            x=alt.X("horizon:O", title="Forecast horizon (hours)"),
            y=alt.Y("ymin:Q", title="RMSE", scale=alt.Scale(zero=False)),
            y2="ymax:Q",
            color=alt.Color("model_label:N", scale=color_scale(), title="Model"),
        )
        .transform_calculate(ymin="datum.rmse_mean - datum.rmse_std", ymax="datum.rmse_mean + datum.rmse_std")
    )
    line = (
        alt.Chart(plot)
        .mark_line(point=alt.OverlayMarkDef(size=85, filled=True), strokeWidth=2.7)
        .encode(
            x=alt.X("horizon:O", title="Forecast horizon (hours)", sort=HORIZONS),
            y=alt.Y("rmse_mean:Q", title="RMSE (µg/m³)", scale=alt.Scale(zero=False)),
            color=alt.Color("model_label:N", scale=color_scale(), title="Model"),
            tooltip=[alt.Tooltip("model_label:N", title="Model"), alt.Tooltip("horizon:O", title="Horizon"), alt.Tooltip("rmse_mean:Q", title="RMSE", format=".3f"), alt.Tooltip("skill_mean:Q", title="Skill", format=".1%")],
        )
    )
    st.altair_chart(chart_theme(band + line, 410), width="stretch")

    left, right = st.columns([1.65, 1])
    with left:
        section("Compute frontier", "Accuracy versus latency", "A fast model can be operationally better even when a larger model wins by a fraction.")
        eff = labelled(csv("efficiency_aggregate.csv"))
        avg_rmse = metrics.groupby("model_label", as_index=False).rmse_mean.mean()
        frontier = eff.merge(avg_rmse, on="model_label", how="inner").dropna(subset=["milliseconds_per_sample_mean"])
        scatter = (
            alt.Chart(frontier)
            .mark_circle(opacity=.86, stroke="#08101f", strokeWidth=1.5)
            .encode(
                x=alt.X("milliseconds_per_sample_mean:Q", title="Inference (ms / station-origin)", scale=alt.Scale(type="log")),
                y=alt.Y("rmse_mean:Q", title="Mean RMSE across pollutants + horizons", scale=alt.Scale(zero=False)),
                size=alt.Size("parameters_or_units:Q", title="Parameters / model units", scale=alt.Scale(range=[90, 950])),
                color=alt.Color("model_label:N", scale=color_scale(), legend=None),
                tooltip=["model_label:N", alt.Tooltip("rmse_mean:Q", format=".3f"), alt.Tooltip("milliseconds_per_sample_mean:Q", format=".3f"), alt.Tooltip("training_seconds_mean:Q", format=".1f")],
            )
        )
        labels = scatter.mark_text(align="left", baseline="middle", dx=10, fontSize=11).encode(text="model_label:N", size=alt.value(11))
        st.altair_chart(chart_theme(scatter + labels, 390), width="stretch")
    with right:
        section("Signal", "What the experiment actually says", "The useful story is more nuanced than a leaderboard.")
        insight("Short horizons reward strong priors", "LightGBM and Chronos-2 lead at one hour; deep capacity is not automatically superior.")
        insight("TCN is the clean default", "Its dilated causal convolutions lead the trained benchmark across the most horizons.")
        insight("Cross-pollutant exchange is local", "CPGE helps both targets at one hour in both seeds, but not reliably farther out.")
        insight("Physics can be guaranteed", "The hard decomposition removes PM2.5 > PM10 violations without post-processing.")


def model_arena() -> None:
    data = labelled(csv("aggregate_metrics.csv"))
    hero("Model arena", 'Put every model under <span>the same light.</span>', "Slice the leaderboard by target, horizon, metric, and compute cost. No cherry-picked seeds; no mismatched test windows.", ["Unified test set", "Two neural seeds", "Dependence-aware tests"])
    a, b = st.columns(2)
    pollutant = a.radio("Target", ["PM2.5", "PM10"], index=1, horizontal=True, key="arena_pollutant")
    metric_label = b.selectbox("Score", ["RMSE · lower is better", "MAE · lower is better", "Skill vs persistence · higher is better"])
    metric = {"RMSE · lower is better": "rmse_mean", "MAE · lower is better": "mae_mean", "Skill vs persistence · higher is better": "skill_mean"}[metric_label]
    filtered = data[data.pollutant == pollutant].copy()

    heat = (
        alt.Chart(filtered)
        .mark_rect(cornerRadius=5)
        .encode(
            x=alt.X("horizon:O", title="Forecast horizon", sort=HORIZONS),
            y=alt.Y("model_label:N", title=None, sort=alt.EncodingSortField(field=metric, op="mean", order="ascending" if metric != "skill_mean" else "descending")),
            color=alt.Color(f"{metric}:Q", title=metric_label.split(" ·")[0], scale=alt.Scale(scheme="viridis", reverse=metric != "skill_mean")),
            tooltip=["model_label:N", "horizon:O", alt.Tooltip(f"{metric}:Q", format=".3f")],
        )
    )
    text = heat.mark_text(fontSize=12).encode(text=alt.Text(f"{metric}:Q", format=".2f"), color=alt.value("#f4f7ff"))
    st.altair_chart(chart_theme(heat + text, 475), width="stretch")

    left, right = st.columns([1.55, 1])
    with left:
        section("Head to head", "Build your own comparison", "Choose models and watch ranking change with forecast distance.")
        names = filtered.model_label.drop_duplicates().tolist()
        selected = st.multiselect("Comparison roster", names, default=[x for x in ["TCN", "CP-MTCN", "LightGBM", "Chronos-2"] if x in names], max_selections=6)
        roster = filtered[filtered.model_label.isin(selected)]
        chart = (
            alt.Chart(roster)
            .mark_line(point=True, strokeWidth=3)
            .encode(
                x=alt.X("horizon:O", sort=HORIZONS, title="Horizon (hours)"),
                y=alt.Y(f"{metric}:Q", title=metric_label.split(" ·")[0], scale=alt.Scale(zero=metric == "skill_mean")),
                color=alt.Color("model_label:N", scale=color_scale(), title=None),
                tooltip=["model_label:N", "horizon:O", alt.Tooltip(f"{metric}:Q", format=".3f")],
            )
        )
        st.altair_chart(chart_theme(chart, 365), width="stretch")
    with right:
        section("Selected horizon", "Leaderboard", "A compact, exportable view of the exact numbers.")
        horizon = st.select_slider("Horizon", options=HORIZONS, value=12)
        board = filtered[filtered.horizon == horizon].sort_values(metric, ascending=metric != "skill_mean")
        board = board[["model_label", "rmse_mean", "mae_mean", "skill_mean", "rmse_std"]].rename(columns={"model_label": "Model", "rmse_mean": "RMSE", "mae_mean": "MAE", "skill_mean": "Skill", "rmse_std": "Seed σ"})
        st.dataframe(board.style.format({"RMSE": "{:.3f}", "MAE": "{:.3f}", "Skill": "{:.1%}", "Seed σ": "{:.3f}"}, na_rep="—").background_gradient(subset=["RMSE"], cmap="viridis_r"), hide_index=True, width="stretch", height=415)

    section("Bias fingerprint", "Where each model leans", "Negative values under-predict; positive values over-predict. Hover any cell for the exact seed-averaged bias.")
    raw = labelled(csv("summary_metrics.csv"))
    bias = raw[raw.pollutant == pollutant].groupby(["model_label", "horizon"], as_index=False).bias.mean()
    bias_chart = alt.Chart(bias).mark_rect(cornerRadius=5).encode(
        x=alt.X("horizon:O", sort=HORIZONS, title="Horizon"), y=alt.Y("model_label:N", title=None),
        color=alt.Color("bias:Q", scale=alt.Scale(scheme="redblue", domainMid=0), title="Bias"),
        tooltip=["model_label:N", "horizon:O", alt.Tooltip("bias:Q", format=".3f")],
    )
    st.altair_chart(chart_theme(bias_chart, 400), width="stretch")


def cross_pollutant_lab() -> None:
    hero("Cross-pollutant laboratory", 'When should fine and coarse particles <span>talk?</span>', "Open the architecture and inspect the evidence: gated exchange, transferred-feature share, controlled value tests, and hard-versus-soft physics.", ["2,000 day bootstraps", "71 test days", "Fine ↔ coarse", "No causal claims"])

    section("CPGE ablation", "Does gated exchange beat isolated towers?", "Negative ΔRMSE favors gated exchange. Intervals are paired whole-day bootstraps, preserving station and intraday dependence.")
    cpge = csv("cpge_day_bootstrap.csv")
    c1, c2 = st.columns([1, 2])
    pollutant = c1.radio("Pollutant", ["PM2.5", "PM10"], index=0, horizontal=True, key="cpge_pollutant")
    seeds = c1.multiselect("Seeds", [42, 123], default=[42, 123])
    cp = cpge[(cpge.pollutant == pollutant) & cpge.seed.isin(seeds)].copy()
    base = alt.Chart(cp).encode(x=alt.X("horizon:O", sort=HORIZONS, title="Horizon (hours)"), color=alt.Color("seed:N", scale=alt.Scale(range=["#54e6ff", "#d293ff"]), title="Seed"), xOffset="seed:N")
    error = base.mark_rule(strokeWidth=3).encode(y=alt.Y("ci95_low:Q", title="ΔRMSE · gated − no exchange"), y2="ci95_high:Q")
    point = base.mark_point(filled=True, size=115).encode(y="rmse_delta_gated_minus_no_exchange:Q", tooltip=["seed:N", "horizon:O", alt.Tooltip("rmse_delta_gated_minus_no_exchange:Q", format=".3f"), alt.Tooltip("ci95_low:Q", format=".3f"), alt.Tooltip("ci95_high:Q", format=".3f")])
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#8190aa", strokeDash=[6, 5]).encode(y="y:Q")
    with c2:
        st.altair_chart(chart_theme(error + point + zero, 350), width="stretch")
    with c1:
        insight("One-hour transfer is real", "Both seeds favor CPGE for PM2.5 and PM10 at one hour.")
        insight("Longer is not better", "Most longer-horizon intervals cross zero or favor the isolated-tower ablation.")

    section("Controlled value test", "Is the other fraction actually useful?", "Architecture, seed, loss, and split remain fixed. Only access to the other particle history changes.")
    val = csv("cross_value/bootstrap_summary.csv")
    a, b, c = st.columns(3)
    architecture = a.selectbox("Architecture", sorted(val.model.unique()), format_func=lambda x: MODEL_LABELS.get(x, x))
    target = b.selectbox("Target", sorted(val.target.unique()), format_func=lambda x: "PM2.5" if x == "pm25" else "Coarse fraction")
    value_seeds = c.multiselect("Experiment seeds", sorted(val.seed.unique()), default=sorted(val.seed.unique()))
    v = val[(val.model == architecture) & (val.target == target) & val.seed.isin(value_seeds)].copy()
    vbase = alt.Chart(v).encode(x=alt.X("horizon:O", sort=HORIZONS, title="Horizon"), color=alt.Color("seed:N", scale=alt.Scale(range=["#b8f26b", "#ff9f68"]), title="Seed"), xOffset="seed:N")
    verr = vbase.mark_rule(strokeWidth=3).encode(y=alt.Y("ci95_low:Q", title="ΔRMSE · both inputs − own only"), y2="ci95_high:Q")
    vpt = vbase.mark_point(filled=True, size=120).encode(y="rmse_delta_both_minus_own:Q", shape=alt.Shape("detectable:N", title="CI excludes zero"), tooltip=["seed:N", "horizon:O", alt.Tooltip("rmse_delta_both_minus_own:Q", format=".3f"), "detectable:N"])
    st.altair_chart(chart_theme(verr + vpt + zero, 370), width="stretch")

    tab1, tab2, tab3 = st.tabs(["Gate microscope", "Physics contract", "Fine / total ratio"])
    with tab1:
        gate_dim = st.radio("Resolution", ["Month", "Forecast-origin hour"], horizontal=True)
        gate_measure = st.radio("Readout", ["Gate activation", "Transferred-feature share"], horizontal=True)
        dimension = "month" if gate_dim == "Month" else "hour"
        source_name = ("gates_by_" if gate_measure == "Gate activation" else "exchange_share_by_") + dimension + ".csv"
        gates = csv(source_name)
        value_col = "mean_gate" if gate_measure == "Gate activation" else "mean_exchange_share"
        dim_col = "month" if dimension == "month" else "hour"
        gate_heat = alt.Chart(gates).mark_rect(cornerRadius=4).encode(
            x=alt.X(f"{dim_col}:O", title=gate_dim), y=alt.Y("gate:N", title="Tower + exchange level"),
            color=alt.Color(f"{value_col}:Q", scale=alt.Scale(scheme="turbo"), title=gate_measure),
            facet=alt.Facet("seed:N", columns=2, title="Seed"),
            tooltip=["seed:N", "gate:N", f"{dim_col}:O", alt.Tooltip(f"{value_col}:Q", format=".3f")],
        )
        st.altair_chart(chart_theme(gate_heat, 255), width="stretch")
        st.caption("Gate activation is not the same as influence. Transferred-feature share measures the exchanged update relative to the resulting tower representation.")
    with tab2:
        violations = csv("physical_output_violations.csv")
        violations["strategy"] = violations.output_strategy.map({"hard": "Hard decomposition", "soft": "Soft penalty"})
        bars = alt.Chart(violations).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
            x=alt.X("horizon:O", sort=HORIZONS, title="Horizon"), y=alt.Y("violation_rate:Q", axis=alt.Axis(format="%"), title="PM2.5 > PM10 rate"),
            color=alt.Color("strategy:N", scale=alt.Scale(domain=["Hard decomposition", "Soft penalty"], range=["#54e6ff", "#ff7f72"]), title=None),
            column=alt.Column("seed:N", title="Seed"), tooltip=["strategy:N", "seed:N", "horizon:O", alt.Tooltip("violation_rate:Q", format=".2%"), alt.Tooltip("mean_violation_magnitude:Q", format=".2f")],
        )
        st.altair_chart(chart_theme(bars, 300), width="stretch")
        insight("Hard means hard", "PM10 = PM2.5 + softplus(coarse), so violations are mathematically impossible—not merely rare.")
    with tab3:
        ratio = labelled(csv("ratio_forecast_by_month.csv"))
        ratio_models = st.multiselect("Models", ratio.model_label.unique().tolist(), default=[x for x in ["TCN", "CP-MTCN", "Chronos-2"] if x in ratio.model_label.unique()])
        rp = ratio[ratio.model_label.isin(ratio_models)].groupby(["model_label", "month"], as_index=False).agg(observed_ratio=("observed_ratio", "mean"), predicted_ratio=("predicted_ratio", "mean"))
        long = rp.melt(id_vars=["model_label", "month"], value_vars=["observed_ratio", "predicted_ratio"], var_name="series", value_name="ratio")
        ratio_chart = alt.Chart(long).mark_line(point=True, strokeWidth=2.5).encode(
            x=alt.X("month:O", title="Test month"), y=alt.Y("ratio:Q", title="PM2.5 / PM10", scale=alt.Scale(zero=False)),
            color=alt.Color("model_label:N", scale=color_scale(), title="Model"), strokeDash=alt.StrokeDash("series:N", title="Series"), tooltip=["model_label:N", "month:O", "series:N", alt.Tooltip("ratio:Q", format=".3f")],
        )
        st.altair_chart(chart_theme(ratio_chart, 340), width="stretch")


def station_observatory() -> None:
    station_metrics = labelled(csv("per_station_metrics.csv"))
    stations, _ = processed_context()
    hero("Station observatory", 'Twenty-one sensors. <span>Twenty-one different realities.</span>', "Move from network averages to the local failure surface: site difficulty, horizon decay, seasonal drift, and directional predictive value.", ["Station-level metrics", "Month-aware", "Weather-conditioned tests"])
    a, b, c = st.columns(3)
    station = a.selectbox("Focus station", stations, index=stations.index("E803"))
    pollutant = b.radio("Pollutant", ["PM2.5", "PM10"], index=0, horizontal=True, key="station_pollutant")
    horizon = c.select_slider("Horizon", HORIZONS, value=12)

    rank = station_metrics[(station_metrics.pollutant == pollutant) & (station_metrics.horizon == horizon)].groupby("station", as_index=False).rmse.mean().sort_values("rmse")
    selected_rank = int(rank.reset_index(drop=True).index[rank.reset_index(drop=True).station == station][0]) + 1
    chosen_rmse = float(rank.loc[rank.station == station, "rmse"].iloc[0])
    median_rmse = float(rank.rmse.median())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Network rank", f"{selected_rank} / {len(rank)}", "lower RMSE is better")
    c2.metric("Mean RMSE", f"{chosen_rmse:.2f}", f"{chosen_rmse - median_rmse:+.2f} vs station median", delta_color="inverse")
    c3.metric("Known stress case", "Yes" if station == "E803" else "No", "E803 has the longest data gap")
    c4.metric("Target / horizon", pollutant, f"t + {horizon} h")

    left, right = st.columns([1.25, 1.75])
    with left:
        section("Network rank", "Where does this site sit?", "Bars show mean RMSE across all model runs; the selected station is illuminated.")
        rank["focus"] = np.where(rank.station == station, "Selected", "Network")
        bar = alt.Chart(rank).mark_bar(cornerRadiusEnd=5).encode(
            x=alt.X("rmse:Q", title="Mean RMSE"), y=alt.Y("station:N", sort="x", title=None),
            color=alt.Color("focus:N", scale=alt.Scale(domain=["Selected", "Network"], range=["#54e6ff", "#283750"]), legend=None),
            tooltip=["station:N", alt.Tooltip("rmse:Q", format=".3f")],
        )
        st.altair_chart(chart_theme(bar, 520), width="stretch")
    with right:
        section("Station fingerprint", "Model decay across horizons", "Seed-averaged performance for the selected station.")
        profile = station_metrics[(station_metrics.station == station) & (station_metrics.pollutant == pollutant)].groupby(["model_label", "horizon"], as_index=False).rmse.mean()
        default_models = [x for x in ["TCN", "CP-MTCN", "LightGBM", "Chronos-2", "Persistence"] if x in profile.model_label.unique()]
        selected_models = st.multiselect("Models", profile.model_label.unique().tolist(), default=default_models, key="station_models")
        line = alt.Chart(profile[profile.model_label.isin(selected_models)]).mark_line(point=True, strokeWidth=2.8).encode(
            x=alt.X("horizon:O", sort=HORIZONS, title="Horizon"), y=alt.Y("rmse:Q", title="Station RMSE", scale=alt.Scale(zero=False)),
            color=alt.Color("model_label:N", scale=color_scale(), title=None), tooltip=["model_label:N", "horizon:O", alt.Tooltip("rmse:Q", format=".3f")],
        )
        st.altair_chart(chart_theme(line, 325), width="stretch")
        section("Seasonal drift", "October → December", "The same station becomes a different forecasting problem as winter arrives.")
        monthly = labelled(csv("monthly_metrics.csv"))
        month_profile = monthly[(monthly.pollutant == pollutant) & (monthly.horizon == horizon) & monthly.model_label.isin(selected_models)].groupby(["model_label", "month"], as_index=False).rmse.mean()
        mline = alt.Chart(month_profile).mark_line(point=True, strokeWidth=2.6).encode(
            x=alt.X("month:O", title="Test month"), y=alt.Y("rmse:Q", title="RMSE", scale=alt.Scale(zero=False)),
            color=alt.Color("model_label:N", scale=color_scale(), title=None), tooltip=["model_label:N", "month:O", alt.Tooltip("rmse:Q", format=".3f")],
        )
        st.altair_chart(chart_theme(mline, 260), width="stretch")

    section("Predictive direction", "Association after past weather + calendar", "These nested linear tests estimate incremental predictive information—not causality or atmospheric mechanism.")
    granger = csv("analysis/granger_predictive_tests.csv")
    g = granger[(granger.station == station) & granger.conditioned_on_weather_calendar].copy()
    g["Direction"] = g.direction
    g["Partial R²"] = g.partial_r2_added_history
    g["p-value"] = g.p_value
    gc1, gc2 = st.columns(2)
    for col, (_, row) in zip([gc1, gc2], g.iterrows()):
        with col:
            st.markdown(f'<div class="lab-card"><div class="tag">Nested predictive test</div><h4>{row["Direction"]}</h4><p>Added-history partial R²: <b>{row["Partial R²"]:.3%}</b><br>p-value: {row["p-value"]:.2e} · 24 lag hours</p></div>', unsafe_allow_html=True)


def forecast_theater() -> None:
    stations, timestamps = processed_context()
    hero("Forecast theater", 'Replay one forecast. <span>Inspect every hour.</span>', "Pick a station and test origin, then lay cached model trajectories over the observed next day. This is the closest view of what the benchmark actually predicts.", ["Cached predictions", "24-hour direct heads", "No re-inference"])
    available = {"TCN": ("tcn", 42), "CP-MTCN": ("cpmtcn", 42), "LightGBM": ("lightgbm", 42), "Chronos-2": ("chronos2", 0), "EBAMTN-lite": ("ebamtn", 42)}
    reference = forecast_cache("tcn", 42)
    origin_times = pd.to_datetime(timestamps[reference["origins"]])
    a, b, c = st.columns([1, 1, 2])
    station = a.selectbox("Station", stations, key="forecast_station")
    pollutant = b.radio("Pollutant", ["PM2.5", "PM10"], index=0, horizontal=True, key="forecast_pollutant")
    models = c.multiselect("Forecast layers", list(available), default=["TCN", "CP-MTCN", "LightGBM"])
    date_options = sorted(pd.Series(origin_times.date).unique())
    d1, d2 = st.columns([1, 2])
    chosen_date = d1.select_slider("Test date", options=date_options, value=date_options[len(date_options) // 2], format_func=lambda d: d.strftime("%d %b %Y"))
    same_day = [i for i, ts in enumerate(origin_times) if ts.date() == chosen_date]
    times = [origin_times[i].strftime("%H:%M") for i in same_day]
    time_label = d2.select_slider("Forecast issued at", options=times, value=times[len(times) // 2])
    origin_pos = same_day[times.index(time_label)]
    station_idx = stations.index(station)
    row_idx = origin_pos * len(stations) + station_idx
    pidx = 0 if pollutant == "PM2.5" else 1
    origin = origin_times[origin_pos]
    horizon_times = pd.date_range(origin, periods=24, freq="h")

    truth = reference["truth"][row_idx, :, pidx]
    mask = reference["mask"][row_idx, :, pidx]
    series = [pd.DataFrame({"timestamp": horizon_times[mask], "value": truth[mask], "series": "Observed", "kind": "Observed"})]
    window_scores = []
    for label in models:
        model, seed = available[label]
        fc = forecast_cache(model, seed)
        pred = fc["prediction"][row_idx, :, pidx]
        valid = mask & fc["mask"][row_idx, :, pidx]
        series.append(pd.DataFrame({"timestamp": horizon_times[valid], "value": pred[valid], "series": label, "kind": "Forecast"}))
        error = pred[valid] - truth[valid]
        window_scores.append({"Model": label, "MAE": float(np.mean(np.abs(error))), "RMSE": float(np.sqrt(np.mean(error**2))), "Bias": float(np.mean(error))})
    forecast_df = pd.concat(series, ignore_index=True)
    domain = ["Observed"] + list(available)
    ranges = ["#ffffff"] + [MODEL_COLORS.get(x, "#54e6ff") for x in available]
    line = alt.Chart(forecast_df).mark_line(strokeWidth=3).encode(
        x=alt.X("timestamp:T", title="Forecast target time", axis=alt.Axis(format="%d %b · %H:%M")),
        y=alt.Y("value:Q", title=f"{pollutant} (µg/m³)", scale=alt.Scale(zero=False)),
        color=alt.Color("series:N", scale=alt.Scale(domain=domain, range=ranges), title=None),
        strokeDash=alt.StrokeDash("kind:N", scale=alt.Scale(domain=["Observed", "Forecast"], range=[[1, 0], [7, 4]]), legend=None),
        tooltip=["series:N", alt.Tooltip("timestamp:T", format="%d %b %H:%M"), alt.Tooltip("value:Q", format=".2f")],
    )
    points = alt.Chart(forecast_df).mark_point(filled=True, size=52).encode(x="timestamp:T", y="value:Q", color=alt.Color("series:N", scale=alt.Scale(domain=domain, range=ranges), legend=None), tooltip=["series:N", alt.Tooltip("timestamp:T", format="%d %b %H:%M"), alt.Tooltip("value:Q", format=".2f")])
    st.altair_chart(chart_theme(line + points, 500), width="stretch")

    score_df = pd.DataFrame(window_scores).sort_values("RMSE") if window_scores else pd.DataFrame(columns=["Model", "MAE", "RMSE", "Bias"])
    left, right = st.columns([1.25, 1])
    with left:
        section("This window", "Local scorecard", f"{station} · issued {origin:%d %b %Y %H:%M} · {pollutant}")
        st.dataframe(score_df.style.format({"MAE": "{:.3f}", "RMSE": "{:.3f}", "Bias": "{:+.3f}"}).background_gradient(subset=["RMSE"], cmap="viridis_r"), hide_index=True, width="stretch")
    with right:
        if not score_df.empty:
            best = score_df.iloc[0]
            peak = float(np.nanmax(truth))
            st.markdown(f'<div class="lab-card"><div class="tag">Scene analysis</div><h4>{best["Model"]} wins this window</h4><p>Window RMSE <b>{best["RMSE"]:.3f}</b> · observed peak <b>{peak:.1f} µg/m³</b>.<br>This local winner may differ from the global leaderboard—exactly why episode-level inspection matters.</p></div>', unsafe_allow_html=True)
        st.caption("Use this explorer for qualitative error analysis. Reported benchmark metrics still aggregate every valid test target, station, and seed according to the formal protocol.")


def project_story() -> None:
    audit = json_file(OUT / "audit.json")
    hero("Project story", 'Built to survive <span>the interview room.</span>', "The architecture, leakage defenses, evidence trail, and reproducibility contract—compressed into one explorable narrative.", ["Leak-aware", "Evidence-first", "Reproducible", "Interview ready"])
    section("System map", "From raw sensors to a defensible claim", "Each stage has an explicit contract. The model is only one part of the engineering story.")
    st.markdown(
        '<div class="pipeline">'
        '<div class="pipe-step"><small>INGEST</small><b>21 station feeds</b><span>Hourly schema, complete-grid and duplicate checks.</span></div>'
        '<div class="pipe-step"><small>CAUSAL PREP</small><b>Past-only features</b><span>Short forward fill, trailing flags, train-only scaling.</span></div>'
        '<div class="pipe-step"><small>FORECAST</small><b>12 model families</b><span>Direct 24-hour heads under one shared protocol.</span></div>'
        '<div class="pipe-step"><small>STRESS TEST</small><b>38 trained runs</b><span>Ablations, controlled value tests, two neural seeds.</span></div>'
        '<div class="pipe-step"><small>PROVE</small><b>Day-block inference</b><span>DM tests, 2,000-repetition paired bootstraps.</span></div>'
        '</div>', unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="status-grid"><div class="status-item"><b>{audit["station_count"]}</b><span>stations retained</span></div>'
        f'<div class="status-item"><b>{audit["pm25_missing_pct"]:.2f}%</b><span>PM2.5 missing</span></div>'
        f'<div class="status-item"><b>{audit["pm25_gt_pm10_count"]}</b><span>raw physics anomalies</span></div>'
        '<div class="status-item"><b>15 / 15</b><span>automated tests passing</span></div></div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.2, 1])
    with left:
        section("Architecture", "Why the two-tower model exists", "PM10 is decomposed into fine matter plus a nonnegative coarse component.")
        st.markdown(
            '<div class="lab-card"><div class="tag">Fine tower</div><h4>PM2.5 history + reliability</h4><p>Multi-scale causal stem → six residual TCN levels → direct 24-hour fine-particle head.</p></div>'
            '<div class="lab-card"><div class="tag">Cross-pollutant gated exchange</div><h4>Levels 1, 3, and 5</h4><p>Each tower receives a learned, gated projection of the other. The ablation removes only this exchange.</p></div>'
            '<div class="lab-card"><div class="tag">Coarse tower</div><h4>max(PM10 − PM2.5, 0)</h4><p>The hard output reconstructs PM10 as PM2.5 + softplus(coarse), guaranteeing physical order.</p></div>',
            unsafe_allow_html=True,
        )
    with right:
        section("Leakage firewall", "What keeps the score honest", "The most interview-worthy work is often invisible in the final chart.")
        for title, body in [
            ("Chronological blocks", "No random rows. Training windows cannot cross block boundaries; test history may precede the boundary, but targets may not."),
            ("Training-only statistics", "Every scaler, quantile, and normalization parameter is learned from Train A + Train B only."),
            ("Targets stay missing", "Inputs may be forward-filled for at most three past hours. Targets are never synthesized; masks exclude them from loss and metrics."),
            ("Dependence-aware uncertainty", "Whole test days are resampled so correlated hours and stations remain together."),
        ]:
            insight(title, body)

    section("Interview deck—without the slides", "Six questions you should own", "Open each answer, then practice delivering it in under a minute.")
    qa = [
        ("Why did TCN outperform more complex models?", "Dilated causal convolutions cover the 168-hour context efficiently, preserve temporal order, and train in parallel. The result suggests that this inductive bias mattered more than recurrent complexity or unrestricted exchange."),
        ("What does the cross-value experiment prove?", "Incremental predictive value, not causality. Within each pair, only access to the other fraction changes. The robust result is narrow: coarse history helps the CNN forecast PM2.5 at one hour across both seeds."),
        ("Why two validation blocks?", "Winter validation tests the high-concentration cold regime; recent September validation tests proximity to the final test period. Their mean reduces the chance of selecting a season-specialized checkpoint."),
        ("Why can a baseline win?", "At one hour, autocorrelation and tree-based lag interactions are exceptionally strong. A sophisticated model must beat persistence and LightGBM under the same origins—not merely look accurate in isolation."),
        ("What is the strongest negative result?", "CPGE helps reliably at one hour but not at longer horizons, and no-exchange wins some long-horizon cells. The ablation defines where the architectural idea stops helping."),
        ("What would you build next?", "Rolling seasonal backtests, probabilistic or conformal intervals, true future weather covariates, and a station graph based on real coordinates or transport—not invented adjacency."),
    ]
    for question, answer in qa:
        with st.expander(question):
            st.write(answer)

    report = (ROOT / "docs" / "project_report.md").read_bytes()
    readme = (ROOT / "README.md").read_bytes()
    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button("Download project report", report, "pm_forecasting_project_report.md", "text/markdown", width="stretch")
    d2.download_button("Download interview README", readme, "PM_Forecasting_README.md", "text/markdown", width="stretch")


page = sidebar()
if page == "Mission Control":
    mission_control()
elif page == "Model Arena":
    model_arena()
elif page == "Cross-Pollutant Lab":
    cross_pollutant_lab()
elif page == "Station Observatory":
    station_observatory()
elif page == "Forecast Theater":
    forecast_theater()
else:
    project_story()

st.markdown('<div class="footer">AERION · PM2.5 / PM10 FORECAST INTELLIGENCE · BUILT FROM VERIFIED TEST ARTIFACTS</div>', unsafe_allow_html=True)
