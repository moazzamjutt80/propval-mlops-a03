"""
PropVal Analytics — Automated FastAPI Endpoint Verification Client
==================================================================
Runs automated checks against all six FastAPI endpoints and prints a clean
pass/fail verification matrix with HTTP status codes and latencies.

Usage:
    python client/test_client.py
    python client/test_client.py --base-url http://127.0.0.1:8000
    python client/test_client.py --base-url http://<EC2_PUBLIC_IP>:8000
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import httpx
from dotenv import load_dotenv

load_dotenv()

VALID_PAYLOADS: List[Dict[str, float]] = [
    {
        "MedInc": 8.3252,
        "HouseAge": 41.0,
        "AveRooms": 6.984127,
        "AveBedrms": 1.02381,
        "Population": 322.0,
        "AveOccup": 2.555556,
        "Latitude": 37.88,
        "Longitude": -122.23,
    },
    {
        "MedInc": 5.6431,
        "HouseAge": 52.0,
        "AveRooms": 5.817352,
        "AveBedrms": 1.073059,
        "Population": 558.0,
        "AveOccup": 2.547945,
        "Latitude": 37.85,
        "Longitude": -122.25,
    },
    {
        "MedInc": 3.8462,
        "HouseAge": 28.0,
        "AveRooms": 5.2145,
        "AveBedrms": 1.0412,
        "Population": 1245.0,
        "AveOccup": 2.981,
        "Latitude": 34.05,
        "Longitude": -118.25,
    },
]

INVALID_PAYLOAD: Dict[str, float] = {
    "MedInc": -1.5,  # Invalid: must be > 0
    "HouseAge": 25.0,
    "AveRooms": 5.5,
    "AveBedrms": 1.0,
    "Population": 800.0,
    "AveOccup": 2.8,
    "Latitude": 37.75,
    "Longitude": -122.42,
}


@dataclass
class CheckResult:
    name: str
    method: str
    endpoint: str
    expected_status: int
    actual_status: Optional[int]
    latency_ms: float
    passed: bool
    detail: str


def run_check(
    client: httpx.Client,
    name: str,
    method: str,
    endpoint: str,
    expected_status: int,
    payload: Optional[Dict[str, Any]] = None,
    validator: Optional[Callable[[Any], str]] = None,
) -> CheckResult:
    """Execute one HTTP check, time it, and validate status code and body."""
    t0 = time.perf_counter()
    try:
        if method == "GET":
            resp = client.get(endpoint)
        elif method == "POST":
            resp = client.post(endpoint, json=payload)
        else:
            raise ValueError(f"Unsupported method: {method}")
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    except httpx.RequestError as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return CheckResult(
            name=name,
            method=method,
            endpoint=endpoint,
            expected_status=expected_status,
            actual_status=None,
            latency_ms=latency_ms,
            passed=False,
            detail=f"Request error: {exc}",
        )

    actual = resp.status_code
    if actual != expected_status:
        return CheckResult(
            name=name,
            method=method,
            endpoint=endpoint,
            expected_status=expected_status,
            actual_status=actual,
            latency_ms=latency_ms,
            passed=False,
            detail=f"Expected HTTP {expected_status}, got {actual}: {resp.text[:140]}",
        )

    try:
        body = resp.json()
    except ValueError as exc:
        return CheckResult(
            name=name,
            method=method,
            endpoint=endpoint,
            expected_status=expected_status,
            actual_status=actual,
            latency_ms=latency_ms,
            passed=False,
            detail=f"Non-JSON response: {exc}",
        )

    detail = "OK"
    if validator is not None:
        try:
            detail = validator(body)
        except AssertionError as exc:
            return CheckResult(
                name=name,
                method=method,
                endpoint=endpoint,
                expected_status=expected_status,
                actual_status=actual,
                latency_ms=latency_ms,
                passed=False,
                detail=str(exc),
            )

    return CheckResult(
        name=name,
        method=method,
        endpoint=endpoint,
        expected_status=expected_status,
        actual_status=actual,
        latency_ms=latency_ms,
        passed=True,
        detail=detail,
    )


def _validate_health(body: Dict[str, Any]) -> str:
    assert body.get("status") == "ok", f"Unexpected status: {body}"
    assert body.get("model_loaded") is True, f"model_loaded not True: {body}"
    assert body.get("model_version"), f"Missing model_version: {body}"
    return f"v{body['model_version']} (loaded=True)"


def _validate_model_info(body: Dict[str, Any]) -> str:
    for key in ("model_version", "model_family", "feature_names", "rmse", "mae", "r2"):
        assert key in body, f"Missing '{key}' in /model/info"
    assert len(body["feature_names"]) == 8, "Expected 8 feature names"
    return f"{body['model_family']} v{body['model_version']} (R2={body['r2']:.4f})"


def _validate_predict(body: Dict[str, Any]) -> str:
    expected_keys = {
        "predicted_median_value",
        "model_version",
        "latency_ms",
        "inference_source",
    }
    assert expected_keys == set(body.keys()), (
        f"/predict keys mismatch: got {sorted(body.keys())}, expected {sorted(expected_keys)}"
    )
    assert isinstance(body["predicted_median_value"], (int, float))
    assert body["inference_source"] in ("local", "sagemaker")
    return (
        f"pred={body['predicted_median_value']:.4f} | "
        f"v{body['model_version']} | src={body['inference_source']}"
    )


def _validate_422(body: Dict[str, Any]) -> str:
    assert "detail" in body, f"Expected validation 'detail' in 422 response: {body}"
    return "Rejected invalid input (MedInc <= 0)"


def _validate_batch(body: Dict[str, Any]) -> str:
    assert body.get("count") == len(VALID_PAYLOADS), f"Unexpected batch count: {body}"
    assert len(body.get("predictions", [])) == len(VALID_PAYLOADS)
    for key in ("mean", "min", "max"):
        assert key in body, f"Missing '{key}' in batch summary"
    return (
        f"count={body['count']} | mean={body['mean']:.4f} | "
        f"range=[{body['min']:.4f}, {body['max']:.4f}]"
    )


def _validate_stats(body: Dict[str, Any]) -> str:
    assert int(body.get("total_predictions_served", 0)) >= 6, (
        f"Expected >= 6 predictions served after 3 single + 3 batch, got {body}"
    )
    assert float(body.get("mean_latency_ms", -1)) >= 0.0
    has_batch = body.get("batch_scoring_summary") is not None
    return (
        f"served={body['total_predictions_served']} | "
        f"mean_ms={body['mean_latency_ms']:.2f} | batch_stats={has_batch}"
    )


def _validate_reload(body: Dict[str, Any]) -> str:
    assert body.get("status") == "reloaded", f"Unexpected reload response: {body}"
    assert body.get("previous_model_version") and body.get("new_model_version")
    return f"v{body['previous_model_version']} -> v{body['new_model_version']}"


def run_suite(base_url: str, timeout: float = 15.0) -> int:
    """Execute the full verification matrix against base_url and print summary."""
    results: List[CheckResult] = []
    with httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout) as client:
        results.append(
            run_check(client, "Health check", "GET", "/health", 200, validator=_validate_health)
        )
        results.append(
            run_check(
                client,
                "Model metadata",
                "GET",
                "/model/info",
                200,
                validator=_validate_model_info,
            )
        )
        for idx, sample in enumerate(VALID_PAYLOADS, start=1):
            results.append(
                run_check(
                    client,
                    f"Valid predict #{idx}",
                    "POST",
                    "/predict",
                    200,
                    payload=sample,
                    validator=_validate_predict,
                )
            )
        results.append(
            run_check(
                client,
                "Invalid predict (422)",
                "POST",
                "/predict",
                422,
                payload=INVALID_PAYLOAD,
                validator=_validate_422,
            )
        )
        results.append(
            run_check(
                client,
                "Batch predict (3 recs)",
                "POST",
                "/predict/batch",
                200,
                payload={"records": VALID_PAYLOADS},
                validator=_validate_batch,
            )
        )
        # Brief pause so FastAPI BackgroundTasks finish flushing prediction_log.jsonl
        time.sleep(0.15)
        results.append(
            run_check(client, "Serving & batch stats", "GET", "/stats", 200, validator=_validate_stats)
        )
        results.append(
            run_check(client, "Hot model reload", "POST", "/model/reload", 200, validator=_validate_reload)
        )

    print(f"\nPropVal API Verification Suite -> {base_url}")
    print("=" * 112)
    print(
        f"{'Result':<6} | {'Method':<6} | {'Endpoint':<14} | {'Exp':>3} | {'Got':>3} | "
        f"{'Latency(ms)':>11} | {'Check & Details'}"
    )
    print("-" * 112)
    passed_count = 0
    for r in results:
        tag = "PASS" if r.passed else "FAIL"
        if r.passed:
            passed_count += 1
        got_str = str(r.actual_status) if r.actual_status is not None else "ERR"
        print(
            f"{tag:<6} | {r.method:<6} | {r.endpoint:<14} | {r.expected_status:>3} | "
            f"{got_str:>3} | {r.latency_ms:>11.2f} | {r.name}: {r.detail}"
        )
    print("=" * 112)
    print(f"Summary: {passed_count}/{len(results)} checks passed.\n")
    return 0 if passed_count == len(results) else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated endpoint verification client for PropVal FastAPI service."
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=os.getenv("API_BASE_URL", "http://127.0.0.1:8000"),
        help="Target FastAPI base URL (default: http://127.0.0.1:8000).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="HTTP timeout in seconds per request (default: 15.0).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    sys.exit(run_suite(base_url=args.base_url, timeout=args.timeout))
