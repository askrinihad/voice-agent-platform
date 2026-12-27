"""
Exposes a /metrics HTTP endpoint (Prometheus's standard format) that
your EXISTING Prometheus instance (from llm-gateway) can scrape -- we're
not standing up a second Prometheus/Grafana, just adding a new target to
what you already have running.

Unlike llm-gateway's FastAPI app (a persistent server, so /metrics is
"just another route"), this CLI app has no server of its own -- so we
start a small dedicated metrics HTTP server as a background thread
alongside the normal CLI loop.
"""

from prometheus_client import Counter, Histogram, start_http_server

# prometheus_client's default buckets stop at 10 s, but local-model turns take 15-30 s, so every
# slow stage would land in "+Inf" and p95 would be capped at 10 s. These extend the range.
SLOW_BUCKETS = (0.25, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 45, 60, 90)

METRICS_PORT = 9465  # distinct from llm-gateway's app (8080) and Prometheus itself (9090)

crisis_check_flags = Counter(
    "voice_agent_crisis_check_flags_total",
    "Number of messages flagged by crisis detection",
)

pre_check_flags = Counter(
    "voice_agent_pre_check_flags_total",
    "Number of messages flagged by the security pre-check",
    ["layer"],  # "heuristic" or "llm_classifier"
)

post_check_flags = Counter(
    "voice_agent_post_check_flags_total",
    "Number of agent responses flagged by the security post-check",
    ["attempt"],  # "first" or "retry"
)

tool_calls = Counter(
    "voice_agent_tool_calls_total",
    "Number of times each tool was called",
    ["tool_name"],
)

booking_outcomes = Counter(
    "voice_agent_booking_outcomes_total",
    "Booking attempts by outcome",
    ["outcome"],  # "success" or "slot_unavailable"
)

agent_turn_duration = Histogram(
    "voice_agent_turn_duration_seconds",
    "Time taken for one full agent.invoke() call, start to finish",
    buckets=SLOW_BUCKETS,
)

# Per-stage breakdown, added to actually see WHERE turn latency goes,
# instead of only knowing the total.
stage_duration = Histogram(
    "voice_agent_stage_duration_seconds",
    "Time taken by each individual pipeline stage",
    ["stage"],  # "pre_check", "agent_decide", "post_check", "tool_call"
    buckets=SLOW_BUCKETS,
)


def start_metrics_server():
    start_http_server(METRICS_PORT)
    print(f"[METRICS] Serving Prometheus metrics on http://localhost:{METRICS_PORT}/metrics")