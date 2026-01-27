import numpy as np
import torch

from optimizer import CircuitOptimizer, OptimizerConfig


class DummyEnv:
    def __init__(self):
        self._state = np.array([[0.0]], dtype=np.float32)

    def reset(self):
        return self._state.copy(), {}

    def step(self, action):
        action = float(np.asarray(action).reshape(-1)[0])
        pm = 60.0 + 40.0 * action  # may violate [45, 90] at extremes
        info = {
            "phase_margin (deg)": pm,
            "FOML": 10.0,
            "FOMS": 20.0,
            "Active Area": 3.0,
            "real_action": [action],
        }
        # Gymnasium API: (obs, reward, terminated, truncated, info)
        return self._state.copy(), 0.0, False, False, info


class DummyPolicy(torch.nn.Module):
    def __init__(self, action_dim: int = 1):
        super().__init__()
        self.mean = torch.nn.Parameter(torch.zeros(action_dim))
        self.log_std = torch.nn.Parameter(torch.zeros(action_dim))

    def forward(self, state):
        if state.dim() == 2:
            batch = 1
        else:
            batch = state.shape[0]
        mean = self.mean.unsqueeze(0).expand(batch, -1)
        log_std = self.log_std.unsqueeze(0).expand(batch, -1)
        return mean, log_std


def test_optimizer_rollout_builds_objectives_and_violation():
    env = DummyEnv()
    policy = DummyPolicy(action_dim=1)
    cfg = OptimizerConfig(device="cpu", group_size=4, hv_mc_samples=128, dual_iters=10)
    opt = CircuitOptimizer(env=env, policy_network=policy, config=cfg)

    trajs = opt.rollout(verbose=False)
    assert len(trajs) == 4
    assert len(set(t.state_id for t in trajs)) == 1

    for t in trajs:
        assert t.objectives.shape == (3,)
        # minimization-space objectives: [-FOML, -FOMS, Area]
        assert np.allclose(t.objectives, np.array([-10.0, -20.0, 3.0], dtype=np.float64))
        assert t.violation >= 0.0
