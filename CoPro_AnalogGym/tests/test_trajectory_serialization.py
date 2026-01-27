import numpy as np
import pytest

from core.trajectory import Trajectory


def test_trajectory_serialization_roundtrip():
    t = Trajectory(
        state=np.array([1.0]),
        action=np.array([0.0]),
        objectives=np.array([0.1]),
        hv_gain=0.5,
        score=1.2,
        old_log_prob=-0.7,
        log_prob=-0.7,
        state_id="S",
        mapped_real_action=np.array([1.0]),
        env_real_action=np.array([1.0]),
    )

    d = t.to_dict()
    t2 = Trajectory.from_dict(d)

    assert pytest.approx(t2.hv_gain) == 0.5
    assert pytest.approx(t2.score) == 1.2
    assert pytest.approx(t2.old_log_prob) == -0.7
    assert t2.state_id == "S"
    assert np.allclose(t2.mapped_real_action, np.array([1.0]))
