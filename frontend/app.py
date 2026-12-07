"""
PropVal Analytics — Slim Streamlit Frontend Card
================================================
Communicates strictly over HTTP with the FastAPI backend (API_BASE_URL).
Never imports joblib or loads model files directly.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
HTTP_TIMEOUT_SECONDS = 10.0

st.set_page_config(
    page_title="PropVal Analytics — Housing Valuation",
    page_icon=":material/home_work:",
    layout="wide",
)


def _fetch_json(
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[int], Optional[Dict[str, Any]], Optional[str]]:
    """Send an HTTP request to FastAPI and return (status_code, json_body, error_message)."""
    url = f"{API_BASE_URL}{path}"
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT_SECONDS) as client:
            if method == "GET":
                response = client.get(url)
            else:
                response = client.post(url, json=payload)
        try:
            body = response.json()
        except ValueError:
            body = {"raw_text": response.text}
        return response.status_code, body, None
    except httpx.RequestError as exc:
        return None, None, f"Could not reach FastAPI at {url}: {exc}"


def _format_validation_error(body: Optional[Dict[str, Any]]) -> str:
    """Format FastAPI HTTP 422 validation errors into readable bullet points."""
    if not isinstance(body, dict):
        return "Request rejected with HTTP 422."
    details = body.get("detail")
    if isinstance(details, list):
        lines = []
        for item in details:
            if isinstance(item, dict):
                loc = ".".join(str(part) for part in item.get("loc", []))
                msg = str(item.get("msg", "Invalid value"))
                lines.append(f"- `{loc}`: {msg}")
        if lines:
            return "\n".join(lines)
    return str(details or body)


if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None
if "last_prediction_error" not in st.session_state:
    st.session_state.last_prediction_error = None
if "last_reload_status" not in st.session_state:
    st.session_state.last_reload_status = None
if "last_reload_error" not in st.session_state:
    st.session_state.last_reload_error = None


st.title(":material/home_work: PropVal Analytics — Housing valuation")
st.caption(f"Connected strictly via HTTP to FastAPI backend: `{API_BASE_URL}`")

left_col, right_col = st.columns([3, 2], gap="large")

with left_col:
    with st.container(border=True):
        st.subheader(":material/calculate: Property valuation input")
        st.caption(
            "Enter the 8 California Housing block-group features and submit to POST /predict. "
            "Try an out-of-range value (e.g., MedInc <= 0 or Latitude = 10) to verify HTTP 422 validation."
        )

        with st.form("predict_form"):
            c1, c2 = st.columns(2)
            with c1:
                med_inc = st.number_input(
                    "Median income (MedInc, $10k units)",
                    value=8.3252,
                    step=0.1,
                    format="%.4f",
                    key="input_med_inc",
                )
                ave_rooms = st.number_input(
                    "Average rooms per household (AveRooms)",
                    value=6.9841,
                    step=0.1,
                    format="%.4f",
                    key="input_ave_rooms",
                )
                population = st.number_input(
                    "Block group population (Population)",
                    value=322.0,
                    step=10.0,
                    format="%.1f",
                    key="input_population",
                )
                latitude = st.number_input(
                    "Latitude (California: 32.0 to 42.5)",
                    value=37.88,
                    step=0.05,
                    format="%.4f",
                    key="input_latitude",
                )
            with c2:
                house_age = st.number_input(
                    "Median house age (HouseAge, years)",
                    value=41.0,
                    step=1.0,
                    format="%.1f",
                    key="input_house_age",
                )
                ave_bedrms = st.number_input(
                    "Average bedrooms per household (AveBedrms)",
                    value=1.0238,
                    step=0.05,
                    format="%.4f",
                    key="input_ave_bedrms",
                )
                ave_occup = st.number_input(
                    "Average occupancy per household (AveOccup)",
                    value=2.5556,
                    step=0.1,
                    format="%.4f",
                    key="input_ave_occup",
                )
                longitude = st.number_input(
                    "Longitude (California: -125.0 to -114.0)",
                    value=-122.23,
                    step=0.05,
                    format="%.4f",
                    key="input_longitude",
                )

            submitted = st.form_submit_button(
                "Predict median house value",
                type="primary",
                icon=":material/analytics:",
                width="stretch",
            )

        if submitted:
            payload = {
                "MedInc": float(med_inc),
                "HouseAge": float(house_age),
                "AveRooms": float(ave_rooms),
                "AveBedrms": float(ave_bedrms),
                "Population": float(population),
                "AveOccup": float(ave_occup),
                "Latitude": float(latitude),
                "Longitude": float(longitude),
            }
            code, body, err = _fetch_json("POST", "/predict", payload=payload)
            if err:
                st.session_state.last_prediction = None
                st.session_state.last_prediction_error = ("Connection error", err)
            elif code == 200 and isinstance(body, dict):
                st.session_state.last_prediction = body
                st.session_state.last_prediction_error = None
            elif code == 422:
                st.session_state.last_prediction = None
                st.session_state.last_prediction_error = (
                    "HTTP 422 — Input validation failed",
                    _format_validation_error(body),
                )
            else:
                st.session_state.last_prediction = None
                st.session_state.last_prediction_error = (
                    f"HTTP {code} — Prediction request failed",
                    str(body),
                )

        if st.session_state.last_prediction_error:
            err_title, err_body = st.session_state.last_prediction_error
            st.error(err_body, title=err_title, icon=":material/error:")
        elif st.session_state.last_prediction:
            pred = st.session_state.last_prediction
            val_100k = float(pred["predicted_median_value"])
            val_usd = val_100k * 100_000.0
            st.success(
                f"Estimated median house value: **${val_usd:,.0f}** "
                f"(`{val_100k:.4f}` × $100k)",
                title="Valuation prediction returned (HTTP 200)",
                icon=":material/check_circle:",
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted value ($100k)", f"{val_100k:.4f}")
            m2.metric("Model version", f"v{pred['model_version']}")
            m3.metric("Latency", f"{pred['latency_ms']:.2f} ms")
            st.caption(f"Inference source: `{pred.get('inference_source', 'local')}`")


with right_col:
    with st.container(border=True):
        header_cols = st.columns([3, 1], vertical_alignment="bottom")
        with header_cols[0]:
            st.subheader(":material/monitoring: Model & batch stats")
        with header_cols[1]:
            st.button(
                "Refresh",
                icon=":material/refresh:",
                width="stretch",
                key="btn_refresh_stats",
            )

        reload_clicked = st.button(
            "Reload Champion Model",
            icon=":material/sync:",
            width="stretch",
            key="btn_reload_champion",
        )
        if reload_clicked:
            r_code, r_body, r_err = _fetch_json("POST", "/model/reload")
            if r_err:
                st.session_state.last_reload_status = None
                st.session_state.last_reload_error = r_err
            elif r_code == 200 and isinstance(r_body, dict):
                st.session_state.last_reload_status = r_body
                st.session_state.last_reload_error = None
            else:
                st.session_state.last_reload_status = None
                st.session_state.last_reload_error = f"HTTP {r_code}: {r_body}"

        if st.session_state.last_reload_error:
            st.error(
                st.session_state.last_reload_error,
                title="Model reload failed",
                icon=":material/error:",
            )
        elif st.session_state.last_reload_status:
            rel = st.session_state.last_reload_status
            st.success(
                f"Reloaded `{rel['model_family']}`: "
                f"**v{rel['previous_model_version']} → v{rel['new_model_version']}** "
                f"at `{rel['reloaded_at']}`",
                title="Champion model reloaded (HTTP 200)",
                icon=":material/verified:",
            )

        info_code, info_body, info_err = _fetch_json("GET", "/model/info")
        stats_code, stats_body, stats_err = _fetch_json("GET", "/stats")

        if info_err or stats_err:
            st.error(
                info_err or stats_err or "Backend unreachable.",
                title="FastAPI backend unavailable",
                icon=":material/cloud_off:",
            )
        else:
            if info_code == 200 and isinstance(info_body, dict):
                st.markdown("**Active champion (`GET /model/info`)**")
                i1, i2 = st.columns(2)
                i1.metric("Version", f"v{info_body['model_version']}")
                i2.metric("R² (holdout)", f"{float(info_body['r2']):.4f}")
                i3, i4 = st.columns(2)
                i3.metric("RMSE", f"{float(info_body['rmse']):.4f}")
                i4.metric("MAE", f"{float(info_body['mae']):.4f}")
                st.caption(
                    f"Family: `{info_body['model_family']}` · "
                    f"Mode: `{info_body.get('inference_mode', 'local')}` · "
                    f"Promoted: `{info_body.get('promoted_at') or info_body.get('trained_at')}`"
                )
            else:
                st.warning(f"GET /model/info returned HTTP {info_code}: {info_body}")

            st.divider()

            if stats_code == 200 and isinstance(stats_body, dict):
                st.markdown("**Live serving metrics (`GET /stats`)**")
                s1, s2 = st.columns(2)
                s1.metric(
                    "Predictions served",
                    f"{int(stats_body['total_predictions_served']):,}",
                )
                s2.metric(
                    "Mean latency",
                    f"{float(stats_body['mean_latency_ms']):.2f} ms",
                )
                st.caption(
                    f"Audit requests logged since startup: "
                    f"`{int(stats_body.get('total_requests_logged', 0))}`"
                )

                batch = stats_body.get("batch_scoring_summary")
                st.divider()
                st.markdown("**Latest Airflow batch summary (`artifacts/batch_stats.json`)**")
                if isinstance(batch, dict):
                    b1, b2, b3 = st.columns(3)
                    b1.metric("Batch records", f"{int(batch['record_count']):,}")
                    b2.metric("Mean pred", f"{float(batch['mean_prediction']):.4f}")
                    b3.metric("Extreme preds", f"{int(batch['extreme_prediction_count']):,}")
                    st.caption(
                        f"Range: `[{float(batch['min_prediction']):.4f}, "
                        f"{float(batch['max_prediction']):.4f}]` · "
                        f"Model: `v{batch['model_version']}` · "
                        f"Generated: `{batch['generated_at']}`"
                    )
                else:
                    st.info("No Airflow batch scoring summary found yet.")
            else:
                st.warning(f"GET /stats returned HTTP {stats_code}: {stats_body}")
