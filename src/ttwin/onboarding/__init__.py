"""Few-shot server onboarding and thermal fingerprinting via Empirical-Bayes shrinkage."""

from ttwin.onboarding.shrinkage import (
    SourcePrior,
    apply_eb_onboarding,
    classify_thermal_fingerprint,
    estimate_source_prior,
    fit_eb_onboarding,
)

__all__ = [
    "SourcePrior",
    "apply_eb_onboarding",
    "classify_thermal_fingerprint",
    "estimate_source_prior",
    "fit_eb_onboarding",
]
