import numpy as np
import torch

from core.copro import CoPro, CoProConfig
from core.trajectory import Trajectory


class DummyPolicy(torch.nn.Module):
    def __init__(self, action_dim: int = 1):
        super().__init__()
        self.lin = torch.nn.Linear(1, action_dim)
        self.log_std = torch.nn.Parameter(torch.zeros(action_dim))

    def forward(self, state):
        if state.dim() == 2:
            state = state.unsqueeze(0)
        x = state.reshape(state.shape[0], -1)[:, :1]
        mean = self.lin(x)
        log_std = self.log_std.unsqueeze(0).expand_as(mean)
        return mean, log_std


def test_copro_train_step_produces_valid_weights():
    torch.manual_seed(0)
    np.random.seed(0)

    policy = DummyPolicy(action_dim=1)
    cfg = CoProConfig(device="cpu", ppo_epochs=1, hv_mc_samples=256, dual_iters=25, dual_tol=1e-6)
    copro = CoPro(policy=policy, objective_dim=2, config=cfg)

    state = np.array([[0.0]], dtype=np.float32)
    trajs = [
        Trajectory(state=state, action=np.array([0.1], dtype=np.float32), objectives=np.array([1.0, 2.0]), violation=0.0, state_id="S"),
        Trajectory(state=state, action=np.array([-0.2], dtype=np.float32), objectives=np.array([2.0, 1.0]), violation=0.0, state_id="S"),
        Trajectory(state=state, action=np.array([0.3], dtype=np.float32), objectives=np.array([3.0, 3.0]), violation=0.5, state_id="S"),
        Trajectory(state=state, action=np.array([-0.4], dtype=np.float32), objectives=np.array([4.0, 4.0]), violation=1.0, state_id="S"),
    ]

    m = copro.train_step(trajs, step=0, verbose=False)
    assert "loss" in m

    w = np.array([t.advantage for t in trajs], dtype=np.float64)
    assert np.all(w >= 0.0)
    assert np.isfinite(w).all()
    assert abs(w.sum() - 1.0) < 1e-3
