"""The /metrics counters in Prometheus text format (exposition format 0.0.4), without a client library."""

from __future__ import annotations


def render(m, sessions_active: int, gpu_memory_mb: float | None) -> str:
    """m: app.metrics.Metrics. Latency windows become summaries with 0.5/0.95/0.99 quantiles (milliseconds)."""
    out: list[str] = []

    def metric(name: str, kind: str, help_: str, value, labels: str = "") -> None:
        if not any(line.startswith(f"# TYPE {name} ") for line in out):
            out.extend([f"# HELP {name} {help_}", f"# TYPE {name} {kind}"])
        if value is not None:
            out.append(f"{name}{labels} {value}")

    metric("thermal_uptime_seconds", "gauge", "Seconds since the server started", m.uptime_s)
    metric("thermal_requests_total", "counter", "HTTP requests served", m.requests_total)
    metric("thermal_frames_processed_total", "counter", "Video frames run through the model", m.frames_processed_total)
    metric("thermal_frames_dropped_total", "counter", "Frames skipped to stay real time", m.frames_dropped_total)
    metric("thermal_sessions_active", "gauge", "Sessions starting, running or stopping", sessions_active)
    metric("thermal_sse_clients", "gauge", "Open event streams", m.sse_clients)
    metric("thermal_mjpeg_clients", "gauge", "Open video streams", m.mjpeg_clients)
    metric("thermal_gpu_memory_used_mb", "gauge", "GPU memory in use on the device (all processes)", gpu_memory_mb)
    for name, window, help_ in (("thermal_detect_latency_ms", m.detect, "POST /detect latency, recent requests"),
                                ("thermal_inference_ms", m.inference, "Model forward pass, recent frames")):
        metric(name, "summary", help_, None)
        out.extend(f'{name}{{quantile="{q}"}} {v}' for q, v in m_quantiles(window).items())
        out.append(f"{name}_count {window.count}")  # part of the summary family, so no TYPE line of its own
    return "\n".join(out) + "\n"


def m_quantiles(window) -> dict[str, float]:
    p = window.percentiles()
    return {q: p[k] for q, k in (("0.5", "p50"), ("0.95", "p95"), ("0.99", "p99")) if p[k] is not None}
