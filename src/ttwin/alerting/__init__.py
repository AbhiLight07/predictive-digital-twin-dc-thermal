"""Risk-controlled thermal alerting utilities (Conformal Risk Control + hysteresis)."""

from ttwin.alerting.crc import (
    apply_hysteresis_alerts,
    causal_rolling_crc_margins,
    compute_aurc,
    compute_episode_critical_margins,
    compute_hysteresis_gaps,
    conformal_risk_control_threshold,
    crc_episode_margin,
    evaluate_alert_metrics,
    group_crossing_episodes,
)

__all__ = [
    "apply_hysteresis_alerts",
    "causal_rolling_crc_margins",
    "compute_aurc",
    "compute_episode_critical_margins",
    "compute_hysteresis_gaps",
    "conformal_risk_control_threshold",
    "crc_episode_margin",
    "evaluate_alert_metrics",
    "group_crossing_episodes",
]
