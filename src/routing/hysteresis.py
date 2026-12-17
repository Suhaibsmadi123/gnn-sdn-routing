"""Route-change hysteresis and stability safeguards (Week 6)."""

from __future__ import annotations


def should_switch(current_cost: float, candidate_cost: float, threshold: float = 0.10) -> bool:
    """Return True only when candidate_cost improves on current_cost by at least threshold."""
    if threshold < 0:
        raise ValueError("Hysteresis threshold must be non-negative.")
    gain = (current_cost - candidate_cost) / max(current_cost, 1e-9)
    return gain >= threshold
