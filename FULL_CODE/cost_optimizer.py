"""
Bayes-optimal clinical action selection over 6 states: [L1, L2, L3, L4, L5, ABSTAIN].
Supports:
  - mode="real_world": graded clinical penalty (reduces Casualty overload from low-risk triggers)
  - mode="hackathon_strict": flat 20x missed-emergency penalty for Primer scoring
"""
import numpy as np

from config import COSTS

ACTION_LABELS = ["1", "2", "3", "4", "5", "ABSTAIN"]


def align_5_probs(probs: np.ndarray, classes) -> np.ndarray:
    """Map arbitrary class-order probabilities onto fixed [L1, L2, L3, L4, L5] columns."""
    out = np.zeros((probs.shape[0], 5), dtype=float)
    for idx, cls in enumerate(classes):
        s = str(cls).strip().replace(".0", "")
        if s in ("1", "2", "3", "4", "5"):
            out[:, int(s) - 1] = probs[:, idx]
    row_sums = out.sum(axis=1, keepdims=True)
    safe_sums = np.where(row_sums > 0, row_sums, 1.0)
    return np.where(row_sums > 0, out / safe_sums, 0.2)


def _joint_probs(level_probs: np.ndarray, p_unassess: np.ndarray) -> np.ndarray:
    lp = np.asarray(level_probs, dtype=float)
    if lp.ndim == 1:
        lp = lp.reshape(1, -1)
    if lp.shape[1] != 5:
        raise ValueError(f"Expected 5 triage level probability columns, got {lp.shape[1]}")
    pu = np.clip(np.asarray(p_unassess, dtype=float).reshape(-1, 1), 0.0, 1.0)
    lp = np.clip(lp, 0.0, 1.0)
    lp_sum = np.where(lp.sum(axis=1, keepdims=True) > 0, lp.sum(axis=1, keepdims=True), 1.0)
    lp = lp / lp_sum
    return np.hstack([lp * (1.0 - pu), pu])


def choose_optimal_action(
    level_probs: np.ndarray,
    p_unassess: np.ndarray,
    mode: str = "real_world",
) -> tuple[list[str], np.ndarray]:
    """Return (optimal_actions, probability_of_chosen_action) per row."""
    joint = _joint_probs(level_probs, p_unassess)
    cost_matrix = COSTS.get(mode, COSTS["real_world"])
    expected_cost = joint @ cost_matrix
    best_idx = np.argmin(expected_cost, axis=1)
    actions = [ACTION_LABELS[i] for i in best_idx]
    chosen_probs = joint[np.arange(len(best_idx)), best_idx]
    return actions, chosen_probs


def summarize_risk(level_probs: np.ndarray, p_unassess: np.ndarray) -> dict[str, float]:
    """Calibrated probability breakdown for the clinician UI."""
    joint = _joint_probs(level_probs, p_unassess)[0]
    return {
        "L1": float(joint[0]),
        "L2": float(joint[1]),
        "L3": float(joint[2]),
        "L4": float(joint[3]),
        "L5": float(joint[4]),
        "ABSTAIN": float(joint[5]),
        "p_emergency": float(joint[0] + joint[1]),
    }
