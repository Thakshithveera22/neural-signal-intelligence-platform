from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from neurosignal.features import CognitiveStateEstimator


def test_cognitive_scores_in_range():
    row = {
        "global_theta_rel_power_mean": 0.2,
        "global_alpha_rel_power_mean": 0.3,
        "global_beta_rel_power_mean": 0.2,
        "global_delta_rel_power_mean": 0.2,
        "global_gamma_rel_power_mean": 0.1,
    }
    scores = CognitiveStateEstimator.score_row(row)
    assert all(0 <= v <= 1 for v in scores.values())
