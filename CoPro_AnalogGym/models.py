import numpy as np

from typing import List, Tuple, Dict

import torch
from torch_geometric.nn import RGCNConv, GCNConv, GATConv
import torch.nn.functional as F   

# Log std bounds (standard values for continuous control)
LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0


# =============================================================================
# ActorCriticRGCN - Returns (mean, log_std), mean is NOT tanh'd
# =============================================================================

class ActorCriticRGCN:
    class Actor(torch.nn.Module):
        """
        RGCN Actor that returns (mean, log_std) for tanh-squashed Gaussian.
        
        IMPORTANT: mean is in unbounded space (pre-tanh). 
        The tanh squashing is done in paps.py, not here.
        """
        
        def __init__(self, CktGraph):
            super().__init__()
            self.num_node_features = CktGraph.num_node_features
            self.action_dim = CktGraph.action_dim
            self.device = CktGraph.device
            self.edge_index = CktGraph.edge_index
            self.edge_type = CktGraph.edge_type
            self.num_nodes = CktGraph.num_nodes
            self.num_relations = CktGraph.num_relations

            self.in_channels = self.num_node_features
            self.out_channels = self.action_dim
            
            # Graph convolutions
            self.conv1 = RGCNConv(self.in_channels, 32, self.num_relations, num_bases=None, aggr='mean')
            self.conv2 = RGCNConv(32, 32, self.num_relations, num_bases=None, aggr='mean')
            self.conv3 = RGCNConv(32, 16, self.num_relations, num_bases=None, aggr='mean')
            self.conv4 = RGCNConv(16, 16, self.num_relations, num_bases=None, aggr='mean')
            
            # Separate heads for mean and log_std
            self.mean_head = torch.nn.Sequential(
                torch.nn.Linear(16 * self.num_nodes, 128),
                torch.nn.GELU(),
                torch.nn.LayerNorm(128),
                torch.nn.Linear(128, self.action_dim)
                # NO tanh here! mean is in pre-tanh space
            )
            self.logstd_head = torch.nn.Sequential(
                torch.nn.Linear(16 * self.num_nodes, 128),
                torch.nn.GELU(),
                torch.nn.LayerNorm(128),
                torch.nn.Linear(128, self.action_dim)
            )

        def forward(self, state):
            if len(state.shape) == 2:
                state = state.reshape(1, state.shape[0], state.shape[1])
            
            batch_size = state.shape[0]
            num_nodes = state.shape[1]
            num_features = state.shape[2]
            x = state.reshape(batch_size * num_nodes, num_features)
            device = x.device
            
            # Build batched edge_index
            batch_edge_index = []
            for i in range(batch_size):
                batch_edge_index.append(self.edge_index + i * num_nodes)
            batch_edge_index = torch.cat(batch_edge_index, dim=1).to(device)
            batch_edge_type = self.edge_type.repeat(batch_size).to(device)

            # Graph convolutions
            x = F.relu(self.conv1(x, batch_edge_index, batch_edge_type))
            x = F.relu(self.conv2(x, batch_edge_index, batch_edge_type))
            x = F.relu(self.conv3(x, batch_edge_index, batch_edge_type))
            x = F.relu(self.conv4(x, batch_edge_index, batch_edge_type))
            x = x.reshape(batch_size, -1)

            # Output: (mean, log_std) - mean is NOT tanh'd
            mean = self.mean_head(x)  # Unbounded, pre-tanh space
            log_std = self.logstd_head(x).clamp(LOG_STD_MIN, LOG_STD_MAX)
            
            return mean, log_std

    class Critic(torch.nn.Module):
        def __init__(self, CktGraph):
            super().__init__()
            self.num_node_features = CktGraph.num_node_features
            self.action_dim = CktGraph.action_dim
            self.device = CktGraph.device
            self.edge_index = CktGraph.edge_index
            self.edge_type = CktGraph.edge_type
            self.num_nodes = CktGraph.num_nodes
            self.num_relations = CktGraph.num_relations

            self.in_channels = self.num_node_features + self.action_dim
            self.out_channels = 1
            self.conv1 = RGCNConv(self.in_channels, 32, self.num_relations, num_bases=32)
            self.conv2 = RGCNConv(32, 32, self.num_relations, num_bases=32)
            self.conv3 = RGCNConv(32, 16, self.num_relations, num_bases=32)
            self.conv4 = RGCNConv(16, 16, self.num_relations, num_bases=32)
            self.lin1 = LazyLinear(self.out_channels)

        def forward(self, state, action):
            batch_size = state.shape[0]
            edge_index = self.edge_index
            edge_type = self.edge_type
            device = self.device

            action = action.repeat_interleave(self.num_nodes, 0).reshape(
                batch_size, self.num_nodes, -1)
            data = torch.cat((state, action), axis=2)

            values = torch.tensor(()).to(device)
            for i in range(batch_size):
                x = data[i]
                x = F.relu(self.conv1(x, edge_index, edge_type))
                x = F.relu(self.conv2(x, edge_index, edge_type))
                x = F.relu(self.conv3(x, edge_index, edge_type))
                x = F.relu(self.conv4(x, edge_index, edge_type))
                x = self.lin1(torch.flatten(x)).reshape(1, -1)
                values = torch.cat((values, x), axis=0)
            return values


# =============================================================================
# ActorCriticGCN - Returns (mean, log_std), mean is NOT tanh'd
# =============================================================================

class ActorCriticGCN:
    class Actor(torch.nn.Module):
        """GCN Actor that returns (mean, log_std) for tanh-squashed Gaussian."""
        
        def __init__(self, CktGraph):
            super().__init__()
            self.num_node_features = CktGraph.num_node_features
            self.action_dim = CktGraph.action_dim
            self.device = CktGraph.device
            self.edge_index = CktGraph.edge_index
            self.num_nodes = CktGraph.num_nodes

            self.in_channels = self.num_node_features
            self.out_channels = self.action_dim
            
            # Graph convolutions
            self.conv1 = GCNConv(self.in_channels, 32)
            self.conv2 = GCNConv(32, 32)
            self.conv3 = GCNConv(32, 16)
            self.conv4 = GCNConv(16, 16)
            
            # Separate heads for mean and log_std
            self.mean_head = torch.nn.Sequential(
                torch.nn.Linear(16 * self.num_nodes, 128),
                torch.nn.GELU(),
                torch.nn.LayerNorm(128),
                torch.nn.Linear(128, self.action_dim)
            )
            self.logstd_head = torch.nn.Sequential(
                torch.nn.Linear(16 * self.num_nodes, 128),
                torch.nn.GELU(),
                torch.nn.LayerNorm(128),
                torch.nn.Linear(128, self.action_dim)
            )

        def forward(self, state):
            if len(state.shape) == 2:
                state = state.reshape(1, state.shape[0], state.shape[1])

            batch_size = state.shape[0]
            num_nodes = state.shape[1]
            num_features = state.shape[2]
            x = state.reshape(batch_size * num_nodes, num_features)
            device = x.device
            
            # Build batched edge_index
            batch_edge_index = []
            for i in range(batch_size):
                batch_edge_index.append(self.edge_index + i * num_nodes)
            batch_edge_index = torch.cat(batch_edge_index, dim=1).to(device)

            # Graph convolutions
            x = F.relu(self.conv1(x, batch_edge_index))
            x = F.relu(self.conv2(x, batch_edge_index))
            x = F.relu(self.conv3(x, batch_edge_index))
            x = F.relu(self.conv4(x, batch_edge_index))
            x = x.reshape(batch_size, -1)

            # Output: (mean, log_std) - mean is NOT tanh'd
            mean = self.mean_head(x)
            log_std = self.logstd_head(x).clamp(LOG_STD_MIN, LOG_STD_MAX)
            
            return mean, log_std

    class Critic(torch.nn.Module):
        def __init__(self, CktGraph):
            super().__init__()
            self.num_node_features = CktGraph.num_node_features
            self.action_dim = CktGraph.action_dim
            self.device = CktGraph.device
            self.edge_index = CktGraph.edge_index
            self.num_nodes = CktGraph.num_nodes

            self.in_channels = self.num_node_features + self.action_dim
            self.out_channels = 1
            self.conv1 = GCNConv(self.in_channels, 32)
            self.conv2 = GCNConv(32, 32)
            self.conv3 = GCNConv(32, 16)
            self.conv4 = GCNConv(16, 16)
            self.lin1 = LazyLinear(self.out_channels)

        def forward(self, state, action):
            batch_size = state.shape[0]
            edge_index = self.edge_index
            device = self.device

            action = action.repeat_interleave(self.num_nodes, 0).reshape(
                batch_size, self.num_nodes, -1)
            data = torch.cat((state, action), axis=2)

            values = torch.tensor(()).to(device)
            for i in range(batch_size):
                x = data[i]
                x = F.relu(self.conv1(x, edge_index))
                x = F.relu(self.conv2(x, edge_index))
                x = F.relu(self.conv3(x, edge_index))
                x = F.relu(self.conv4(x, edge_index))
                x = self.lin1(torch.flatten(x)).reshape(1, -1)
                values = torch.cat((values, x), axis=0)

            return values


# =============================================================================
# ActorCriticGAT - Returns (mean, log_std), mean is NOT tanh'd
# =============================================================================

class ActorCriticGAT:
    class Actor(torch.nn.Module):
        """GAT Actor that returns (mean, log_std) for tanh-squashed Gaussian."""
        
        def __init__(self, CktGraph):
            super().__init__()
            self.num_node_features = CktGraph.num_node_features
            self.action_dim = CktGraph.action_dim
            self.device = CktGraph.device
            self.edge_index = CktGraph.edge_index
            self.num_nodes = CktGraph.num_nodes

            self.in_channels = self.num_node_features
            self.out_channels = self.action_dim
            
            # Graph convolutions
            self.conv1 = GATConv(self.in_channels, 32)
            self.conv2 = GATConv(32, 32)
            self.conv3 = GATConv(32, 16)
            self.conv4 = GATConv(16, 16)
            
            # Separate heads for mean and log_std
            self.mean_head = torch.nn.Sequential(
                torch.nn.Linear(16 * self.num_nodes, 128),
                torch.nn.GELU(),
                torch.nn.LayerNorm(128),
                torch.nn.Linear(128, self.action_dim)
            )
            self.logstd_head = torch.nn.Sequential(
                torch.nn.Linear(16 * self.num_nodes, 128),
                torch.nn.GELU(),
                torch.nn.LayerNorm(128),
                torch.nn.Linear(128, self.action_dim)
            )

        def forward(self, state):
            if len(state.shape) == 2:
                state = state.reshape(1, state.shape[0], state.shape[1])

            batch_size = state.shape[0]
            num_nodes = state.shape[1]
            num_features = state.shape[2]
            x = state.reshape(batch_size * num_nodes, num_features)
            device = x.device
            
            # Build batched edge_index
            batch_edge_index = []
            for i in range(batch_size):
                batch_edge_index.append(self.edge_index + i * num_nodes)
            batch_edge_index = torch.cat(batch_edge_index, dim=1).to(device)

            # Graph convolutions
            x = F.relu(self.conv1(x, batch_edge_index))
            x = F.relu(self.conv2(x, batch_edge_index))
            x = F.relu(self.conv3(x, batch_edge_index))
            x = F.relu(self.conv4(x, batch_edge_index))
            x = x.reshape(batch_size, -1)

            # Output: (mean, log_std) - mean is NOT tanh'd
            mean = self.mean_head(x)
            log_std = self.logstd_head(x).clamp(LOG_STD_MIN, LOG_STD_MAX)
            
            return mean, log_std

    class Critic(torch.nn.Module):
        def __init__(self, CktGraph):
            super().__init__()
            self.num_node_features = CktGraph.num_node_features
            self.action_dim = CktGraph.action_dim
            self.device = CktGraph.device
            self.edge_index = CktGraph.edge_index
            self.num_nodes = CktGraph.num_nodes

            self.in_channels = self.num_node_features + self.action_dim
            self.out_channels = 1
            self.conv1 = GATConv(self.in_channels, 32)
            self.conv2 = GATConv(32, 32)
            self.conv3 = GATConv(32, 16)
            self.conv4 = GATConv(16, 16)
            self.lin1 = LazyLinear(self.out_channels)

        def forward(self, state, action):
            batch_size = state.shape[0]
            edge_index = self.edge_index
            device = self.device

            action = action.repeat_interleave(self.num_nodes, 0).reshape(
                batch_size, self.num_nodes, -1)
            data = torch.cat((state, action), axis=2)

            values = torch.tensor(()).to(device)
            for i in range(batch_size):
                x = data[i]
                x = F.relu(self.conv1(x, edge_index))
                x = F.relu(self.conv2(x, edge_index))
                x = F.relu(self.conv3(x, edge_index))
                x = F.relu(self.conv4(x, edge_index))
                x = self.lin1(torch.flatten(x)).reshape(1, -1)
                values = torch.cat((values, x), axis=0)

            return values


# =============================================================================
# ActorCriticMLP - Returns (mean, log_std), mean is NOT tanh'd
# =============================================================================

class ActorCriticMLP:
    class Actor(torch.nn.Module):
        """MLP Actor that returns (mean, log_std) for tanh-squashed Gaussian."""
        
        def __init__(self, CktGraph):
            super().__init__()
            self.num_node_features = CktGraph.num_node_features
            self.action_dim = CktGraph.action_dim
            self.device = CktGraph.device
            self.edge_index = CktGraph.edge_index
            self.num_nodes = CktGraph.num_nodes

            self.in_channels = self.num_node_features
            self.out_channels = self.action_dim
            
            # MLP layers
            self.mlp1 = Linear(self.in_channels, 32)
            self.mlp2 = Linear(32, 32)
            self.mlp3 = Linear(32, 16)
            self.mlp4 = Linear(16, 16)
            
            # Separate heads for mean and log_std
            self.mean_head = torch.nn.Sequential(
                torch.nn.Linear(16 * self.num_nodes, 128),
                torch.nn.GELU(),
                torch.nn.LayerNorm(128),
                torch.nn.Linear(128, self.action_dim)
            )
            self.logstd_head = torch.nn.Sequential(
                torch.nn.Linear(16 * self.num_nodes, 128),
                torch.nn.GELU(),
                torch.nn.LayerNorm(128),
                torch.nn.Linear(128, self.action_dim)
            )

        def forward(self, state):
            if len(state.shape) == 2:
                state = state.reshape(1, state.shape[0], state.shape[1])

            batch_size = state.shape[0]
            device = state.device

            # Process all samples in batch
            x = state.reshape(batch_size, -1, self.in_channels)
            
            # MLP per-node processing
            x = F.relu(self.mlp1(x))
            x = F.relu(self.mlp2(x))
            x = F.relu(self.mlp3(x))
            x = F.relu(self.mlp4(x))
            x = x.reshape(batch_size, -1)

            # Output: (mean, log_std) - mean is NOT tanh'd
            mean = self.mean_head(x)
            log_std = self.logstd_head(x).clamp(LOG_STD_MIN, LOG_STD_MAX)
            
            return mean, log_std

    class Critic(torch.nn.Module):
        def __init__(self, CktGraph):
            super().__init__()
            self.num_node_features = CktGraph.num_node_features
            self.action_dim = CktGraph.action_dim
            self.device = CktGraph.device
            self.edge_index = CktGraph.edge_index
            self.num_nodes = CktGraph.num_nodes

            self.in_channels = self.num_node_features + self.action_dim
            self.out_channels = 1
            self.mlp1 = Linear(self.in_channels, 32)
            self.mlp2 = Linear(32, 32)
            self.mlp3 = Linear(32, 16)
            self.mlp4 = Linear(16, 16)
            self.lin1 = LazyLinear(self.out_channels)

        def forward(self, state, action):
            batch_size = state.shape[0]
            device = self.device

            action = action.repeat_interleave(self.num_nodes, 0).reshape(
                batch_size, self.num_nodes, -1)
            data = torch.cat((state, action), axis=2)

            values = torch.tensor(()).to(device)
            for i in range(batch_size):
                x = data[i]
                x = F.relu(self.mlp1(x))
                x = F.relu(self.mlp2(x))
                x = F.relu(self.mlp3(x))
                x = F.relu(self.mlp4(x))
                x = self.lin1(torch.flatten(x)).reshape(1, -1)
                values = torch.cat((values, x), axis=0)

            return values
