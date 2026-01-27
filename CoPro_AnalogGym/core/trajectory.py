"""
Trajectory representation for AnalogGym-style black-box optimization.

CoPro uses trajectories as the per-sample container for building group statistics (s, g, h)
and for storing the resulting per-sample E-step weights q* (kept in ``advantage`` for logging).


"""

from dataclasses import dataclass, field
from typing import Dict, Optional
import numpy as np


@dataclass
class Trajectory:
    """
    Unified per-sample container for CoPro training.
    
    Core fields:
        state: Environment state (circuit graph features)
        action: Normalized action in [-1, 1]^d
        objectives: Multi-objective vector (minimization form)
        
    Constraint fields:
        violation: Nonnegative feasibility violation (0 = feasible)
        excess_cost: Optional auxiliary "excess" cost (does NOT define feasibility)
        
    Policy fields:
        log_prob: log π(a|s) under the sampling policy
        old_log_prob: log π_old(a|s) (for diagnostics / optional KL terms)
        advantage: Storage for per-sample E-step weight q* (nonnegative)
        
    Metadata:
        circuit_spec: Identifier for the circuit type
        design_idx: Index within the design group
        metrics: Raw performance metrics from simulation
    """
    # Required core fields
    state: np.ndarray
    action: np.ndarray
    objectives: np.ndarray  # minimization form
    
    # Constraint fields
    violation: float = 0.0
    excess_cost: float = 0.0

    # Diagnostics (optional, for logging/analysis)
    score: float = 0.0
    hv_gain: float = 0.0

    # Policy fields
    log_prob: float = 0.0
    old_log_prob: float = 0.0
    advantage: float = 0.0

    # Metadata
    circuit_spec: str = ""
    design_idx: int = 0
    metrics: Optional[Dict[str, float]] = field(default_factory=dict)
    state_id: str = ""
    
    # Debugging fields (optional)
    mapped_real_action: Optional[np.ndarray] = None
    env_real_action: Optional[np.ndarray] = None
    
    def __post_init__(self):
        """Ensure numpy arrays are properly typed."""
        if self.state is not None and not isinstance(self.state, np.ndarray):
            self.state = np.array(self.state, dtype=np.float32)
        if self.action is not None and not isinstance(self.action, np.ndarray):
            self.action = np.array(self.action, dtype=np.float32)
        if self.objectives is not None and not isinstance(self.objectives, np.ndarray):
            self.objectives = np.array(self.objectives, dtype=np.float64)
        if self.mapped_real_action is not None and not isinstance(self.mapped_real_action, np.ndarray):
            self.mapped_real_action = np.array(self.mapped_real_action, dtype=np.float64)
        if self.env_real_action is not None and not isinstance(self.env_real_action, np.ndarray):
            self.env_real_action = np.array(self.env_real_action, dtype=np.float64)
    
    @property
    def is_feasible(self) -> bool:
        """Check if this trajectory satisfies all constraints."""
        return self.violation <= 1e-6
    
    def dominates(self, other: 'Trajectory', epsilon: float = 0.0) -> bool:
        """
        Check if this trajectory ε-dominates another.
        
        self ≺_ε other iff:
        - ∀k: f_k(self) ≤ f_k(other) + ε
        - ∃k: f_k(self) < f_k(other) - ε
        
        Args:
            other: Another trajectory to compare against
            epsilon: Tolerance for ε-dominance
            
        Returns:
            True if self dominates other (considering feasibility)
        """
        if self.objectives is None or other.objectives is None:
            return False
            
        # 1. Constrained Dominance Rule (Deb's Rules)
        # Rule 1: Feasible solution dominates infeasible solution
        if self.is_feasible and not other.is_feasible:
            return True
        if not self.is_feasible and other.is_feasible:
            return False
            
        # Rule 2: Both infeasible -> solution with smaller violation dominates
        if not self.is_feasible and not other.is_feasible:
            # Consistent tie-breaking: if violations are equal, check objectives? 
            # Usually just violation is enough for infeasible.
            return self.violation < other.violation
            
        # Rule 3: Both feasible -> Pareto dominance on objectives
        
        # Both must have same dimensionality
        if self.objectives.shape != other.objectives.shape:
            return False
        
        # All objectives not worse (within epsilon)
        not_worse = np.all(self.objectives <= other.objectives + epsilon)
        
        # At least one strictly better (beyond epsilon)
        strictly_better = np.any(self.objectives < other.objectives - epsilon)
        
        return not_worse and strictly_better
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            'state': self.state.tolist() if self.state is not None else None,
            'action': self.action.tolist() if self.action is not None else None,
            'objectives': self.objectives.tolist() if self.objectives is not None else None,
            'violation': float(self.violation),
            'excess_cost': float(self.excess_cost),
            'score': float(self.score),
            'hv_gain': float(self.hv_gain),
            'log_prob': float(self.log_prob),
            'old_log_prob': float(self.old_log_prob),
            'advantage': float(self.advantage),
            'circuit_spec': self.circuit_spec,
            'design_idx': int(self.design_idx),
            'metrics': self.metrics,
            'state_id': self.state_id,
            'mapped_real_action': self.mapped_real_action.tolist() if self.mapped_real_action is not None else None,
            'env_real_action': self.env_real_action.tolist() if self.env_real_action is not None else None,
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'Trajectory':
        """Create from dictionary."""
        return cls(
            state=np.array(data['state']) if data.get('state') else None,
            action=np.array(data['action']) if data.get('action') else None,
            objectives=np.array(data['objectives']) if data.get('objectives') else None,
            violation=data.get('violation', 0.0),
            excess_cost=data.get('excess_cost', 0.0),
            score=data.get('score', 0.0),
            hv_gain=data.get('hv_gain', 0.0),
            log_prob=data.get('log_prob', 0.0),
            old_log_prob=data.get('old_log_prob', 0.0),
            advantage=data.get('advantage', 0.0),
            circuit_spec=data.get('circuit_spec', ''),
            design_idx=data.get('design_idx', 0),
            metrics=data.get('metrics', {}),
            state_id=data.get('state_id', ''),
            mapped_real_action=np.array(data['mapped_real_action']) if data.get('mapped_real_action') is not None else None,
            env_real_action=np.array(data['env_real_action']) if data.get('env_real_action') is not None else None,
        )
