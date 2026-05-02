"""
Graph Neural Network models for datacenter thermal and power prediction.

Implements:
    - DatacenterGATv2: 3-layer GATv2 with multi-head attention for learning
      thermal propagation and inter-server dependencies
    - GNNEncoder: Compresses graph state into fixed-size embedding for RL
    - AttentionVisualizer: Extracts and visualizes attention weights to show
      which servers influence cooling decisions

Architecture Details:
    - GATv2Conv layers with dynamic attention (Brody et al., 2022)
    - Residual connections for gradient flow
    - LayerNorm for training stability
    - 3 output heads: temperature change, power prediction, thermal risk

Author: Ayush
"""

import logging
from typing import Dict, Any, Tuple, Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch

logger = logging.getLogger(__name__)


# ============================================================================
# GATv2 Model for Datacenter Thermal/Power Prediction
# ============================================================================

class DatacenterGATv2(nn.Module):
    """
    Graph Attention Network v2 for datacenter state prediction.
    
    Learns spatial dependencies between servers through multi-head attention:
        - Thermal propagation patterns (heat transfer between racks)
        - Power consumption correlations
        - Workload-induced thermal effects
    
    Architecture:
        Input (8 features) → GATv2(8→64, 8 heads) → GATv2(64→64, 8 heads)
        → GATv2(64→64, 8 heads) → Linear(64→3 outputs)
    
    Output heads:
        1. ΔTemperature: Predicted temperature change at next timestep
        2. Power: Predicted power consumption
        3. Thermal Risk: Probability of approaching thermal threshold
    
    The attention weights reveal which servers most influence each other's
    thermal state — critical for interpretability in datacenter operations.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the GATv2 model.
        
        Args:
            config: Configuration dictionary with 'gnn' section.
        """
        super().__init__()
        
        gnn_cfg = config['gnn']
        self.in_channels = config['graph']['node_features']  # 8
        self.hidden_channels = gnn_cfg['hidden_channels']     # 64
        self.num_heads = gnn_cfg['num_heads']                  # 8
        self.num_layers = gnn_cfg['num_layers']                # 3
        self.out_channels = gnn_cfg['output_channels']         # 3
        self.dropout = gnn_cfg['dropout']
        self.use_residual = gnn_cfg['use_residual']
        self.use_layer_norm = gnn_cfg['use_layer_norm']
        
        # Edge feature projection
        edge_dim = config['graph']['edge_feature_dim']  # 2
        self.edge_proj = nn.Linear(edge_dim, self.hidden_channels)
        
        # Input projection
        self.input_proj = nn.Linear(self.in_channels, self.hidden_channels)
        
        # GATv2 layers
        self.conv_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        for i in range(self.num_layers):
            # Each GATv2Conv: hidden → hidden/heads per head, concatenated
            conv = GATv2Conv(
                in_channels=self.hidden_channels,
                out_channels=self.hidden_channels // self.num_heads,
                heads=self.num_heads,
                dropout=self.dropout,
                edge_dim=self.hidden_channels,
                concat=True,         # Concatenate multi-head outputs
                add_self_loops=True,
                share_weights=False   # GATv2: separate weight matrices
            )
            self.conv_layers.append(conv)
            
            if self.use_layer_norm:
                self.norms.append(nn.LayerNorm(self.hidden_channels))
        
        # Output prediction heads
        self.temp_head = nn.Sequential(
            nn.Linear(self.hidden_channels, self.hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_channels // 2, 1)
        )
        
        self.power_head = nn.Sequential(
            nn.Linear(self.hidden_channels, self.hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_channels // 2, 1),
            nn.Sigmoid()  # Power in [0, 1]
        )
        
        self.risk_head = nn.Sequential(
            nn.Linear(self.hidden_channels, self.hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_channels // 2, 1),
            nn.Sigmoid()  # Risk probability in [0, 1]
        )
        
        # Store attention weights for visualization
        self._attention_weights: List[torch.Tensor] = []
        
        # Parameter count logging
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(
            f"🧠 DatacenterGATv2 initialized: "
            f"{trainable_params:,} trainable params / {total_params:,} total"
        )
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through GATv2 layers with prediction heads.
        
        Args:
            x: Node features [N, 8].
            edge_index: Edge connectivity [2, E].
            edge_attr: Edge features [E, 2].
            return_attention: If True, store attention weights.
            
        Returns:
            Tuple of (temp_pred [N, 1], power_pred [N, 1], risk_pred [N, 1]).
        """
        # Project edge features
        if edge_attr is not None:
            edge_attr_proj = self.edge_proj(edge_attr)
        else:
            edge_attr_proj = None
        
        # Input projection
        h = self.input_proj(x)
        
        # Clear stored attention weights
        self._attention_weights = []
        
        # GATv2 message passing layers
        for i, conv in enumerate(self.conv_layers):
            h_residual = h
            
            if return_attention:
                h, attn = conv(h, edge_index, edge_attr=edge_attr_proj,
                              return_attention_weights=True)
                self._attention_weights.append(attn[1])  # Store attention coefficients
            else:
                h = conv(h, edge_index, edge_attr=edge_attr_proj)
            
            # Residual connection
            if self.use_residual:
                h = h + h_residual
            
            # Layer normalization
            if self.use_layer_norm:
                h = self.norms[i](h)
            
            # Activation (ELU is standard for GAT)
            h = F.elu(h)
            
            # Dropout (only during training)
            h = F.dropout(h, p=self.dropout, training=self.training)
        
        # Prediction heads
        temp_pred = self.temp_head(h)
        power_pred = self.power_head(h)
        risk_pred = self.risk_head(h)
        
        return temp_pred, power_pred, risk_pred
    
    def get_attention_weights(self) -> List[torch.Tensor]:
        """
        Retrieve stored attention weights from the last forward pass.
        
        Must call forward() with return_attention=True first.
        
        Returns:
            List of attention weight tensors, one per GATv2 layer.
            Each tensor has shape [E, num_heads].
        """
        if not self._attention_weights:
            logger.warning("No attention weights stored. Run forward with return_attention=True.")
        return self._attention_weights


# ============================================================================
# GNN Encoder for RL Observation Space
# ============================================================================

class GNNEncoder(nn.Module):
    """
    Encodes a datacenter graph into a fixed-size vector for the RL agent.
    
    Uses a lightweight GATv2 backbone followed by graph-level pooling to
    produce a compact representation of the entire datacenter state.
    
    Architecture:
        GATv2(8→32, 4 heads) → GATv2(32→32, 4 heads)
        → [mean_pool ‖ max_pool] → Linear(64→128)
    
    Output: 128-dimensional embedding capturing:
        - Global thermal state
        - Workload distribution patterns
        - Power consumption structure
        - Inter-server dependency patterns
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the GNN encoder.
        
        Args:
            config: Configuration dictionary.
        """
        super().__init__()
        
        in_channels = config['graph']['node_features']  # 8
        hidden = 32
        heads = 4
        encoding_dim = config['environment']['gnn_encoding_dim']  # 128
        edge_dim = config['graph']['edge_feature_dim']
        
        self.edge_proj = nn.Linear(edge_dim, hidden)
        self.input_proj = nn.Linear(in_channels, hidden)
        
        self.conv1 = GATv2Conv(
            hidden, hidden // heads, heads=heads,
            edge_dim=hidden, concat=True, add_self_loops=True
        )
        self.norm1 = nn.LayerNorm(hidden)
        
        self.conv2 = GATv2Conv(
            hidden, hidden // heads, heads=heads,
            edge_dim=hidden, concat=True, add_self_loops=True
        )
        self.norm2 = nn.LayerNorm(hidden)
        
        # Pooling: concat mean and max for richer representation
        self.output_proj = nn.Sequential(
            nn.Linear(hidden * 2, encoding_dim),
            nn.ReLU(),
            nn.LayerNorm(encoding_dim)
        )
        
        logger.info(f"📐 GNNEncoder initialized: output_dim={encoding_dim}")
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> torch.Tensor:
        """
        Encode graph to fixed-size vector.
        
        Args:
            x: Node features [N, 8].
            edge_index: Edge connectivity [2, E].
            edge_attr: Edge features [E, 2].
            batch: Batch assignment vector for batched graphs.
            
        Returns:
            Graph-level embedding [B, 128] or [1, 128] if single graph.
        """
        if edge_attr is not None:
            edge_attr = self.edge_proj(edge_attr)
        
        h = self.input_proj(x)
        
        self._attention_weights = []
        
        # Layer 1
        if return_attention:
            out1, attn1 = self.conv1(h, edge_index, edge_attr=edge_attr, return_attention_weights=True)
            self._attention_weights.append(attn1)
            h = h + out1
        else:
            h = h + self.conv1(h, edge_index, edge_attr=edge_attr)
        h = self.norm1(h)
        h = F.elu(h)
        
        # Layer 2
        if return_attention:
            out2, attn2 = self.conv2(h, edge_index, edge_attr=edge_attr, return_attention_weights=True)
            self._attention_weights.append(attn2)
            h = h + out2
        else:
            h = h + self.conv2(h, edge_index, edge_attr=edge_attr)
        h = self.norm2(h)
        h = F.elu(h)
        
        # Graph-level pooling
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        
        mean_pool = global_mean_pool(h, batch)
        max_pool = global_max_pool(h, batch)
        
        graph_embed = torch.cat([mean_pool, max_pool], dim=-1)
        
        return self.output_proj(graph_embed)

    def get_attention_weights(self) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Retrieve stored attention weights from the last forward pass.
        
        Returns:
            List of (edge_index, attention_weights) tuples.
        """
        if not hasattr(self, '_attention_weights') or not self._attention_weights:
            logger.warning("No attention weights stored. Run forward with return_attention=True.")
            return []
        return self._attention_weights


# ============================================================================
# GNN Training Utilities
# ============================================================================

class GNNTrainer:
    """
    Training pipeline for the DatacenterGATv2 model.
    
    Handles:
        - Supervised training with MSE + BCE loss
        - Validation with early stopping
        - Checkpoint management
        - Training metric logging
    """
    
    def __init__(
        self,
        model: DatacenterGATv2,
        config: Dict[str, Any],
        device: torch.device
    ):
        """
        Initialize the trainer.
        
        Args:
            model: DatacenterGATv2 model instance.
            config: Configuration dictionary.
            device: Training device (CPU/GPU).
        """
        self.model = model.to(device)
        self.config = config
        self.device = device
        
        gnn_cfg = config['gnn']
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=gnn_cfg['learning_rate'],
            weight_decay=gnn_cfg['weight_decay']
        )
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=gnn_cfg['epochs'],
            eta_min=1e-6
        )
        
        # Loss functions
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCELoss()
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'temp_mae': [],
            'power_mae': [],
            'risk_auc': []
        }
        
        self.best_val_loss = float('inf')
    
    def train_epoch(
        self,
        train_graphs: List[Data],
        train_targets: List[torch.Tensor]
    ) -> float:
        """
        Run one training epoch.
        
        Args:
            train_graphs: List of input graph Data objects.
            train_targets: List of target tensors [N, 3].
            
        Returns:
            Average training loss for the epoch.
        """
        self.model.train()
        total_loss = 0.0
        
        # Shuffle training data
        indices = np.random.permutation(len(train_graphs))
        batch_size = self.config['gnn']['batch_size']
        
        for batch_start in range(0, len(indices), batch_size):
            batch_idx = indices[batch_start:batch_start + batch_size]
            
            batch_loss = 0.0
            self.optimizer.zero_grad()
            
            for idx in batch_idx:
                graph = train_graphs[idx].to(self.device)
                target = train_targets[idx].to(self.device)
                
                # Forward pass
                temp_pred, power_pred, risk_pred = self.model(
                    graph.x, graph.edge_index, graph.edge_attr
                )
                
                # Multi-task loss
                loss_temp = self.mse_loss(temp_pred.squeeze(), target[:, 0])
                loss_power = self.mse_loss(power_pred.squeeze(), target[:, 1])
                loss_risk = self.bce_loss(risk_pred.squeeze(), target[:, 2])
                
                loss = loss_temp + loss_power + 0.5 * loss_risk
                batch_loss += loss
            
            # Average loss over batch
            batch_loss = batch_loss / len(batch_idx)
            batch_loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            total_loss += batch_loss.item()
        
        self.scheduler.step()
        
        avg_loss = total_loss / max(len(indices) // batch_size, 1)
        return avg_loss
    
    @torch.no_grad()
    def validate(
        self,
        val_graphs: List[Data],
        val_targets: List[torch.Tensor]
    ) -> Dict[str, float]:
        """
        Run validation and compute metrics.
        
        Args:
            val_graphs: Validation graph Data objects.
            val_targets: Validation target tensors.
            
        Returns:
            Dictionary of validation metrics.
        """
        self.model.eval()
        
        total_loss = 0.0
        temp_errors = []
        power_errors = []
        
        for graph, target in zip(val_graphs, val_targets):
            graph = graph.to(self.device)
            target = target.to(self.device)
            
            temp_pred, power_pred, risk_pred = self.model(
                graph.x, graph.edge_index, graph.edge_attr
            )
            
            loss_temp = self.mse_loss(temp_pred.squeeze(), target[:, 0])
            loss_power = self.mse_loss(power_pred.squeeze(), target[:, 1])
            loss_risk = self.bce_loss(risk_pred.squeeze(), target[:, 2])
            
            total_loss += (loss_temp + loss_power + 0.5 * loss_risk).item()
            temp_errors.append(torch.abs(temp_pred.squeeze() - target[:, 0]).mean().item())
            power_errors.append(torch.abs(power_pred.squeeze() - target[:, 1]).mean().item())
        
        n = max(len(val_graphs), 1)
        
        return {
            'val_loss': total_loss / n,
            'temp_mae': np.mean(temp_errors),
            'power_mae': np.mean(power_errors)
        }
    
    def train(
        self,
        train_graphs: List[Data],
        train_targets: List[torch.Tensor],
        val_graphs: List[Data],
        val_targets: List[torch.Tensor],
        save_path: str = "data/models/gnn_best.pt"
    ) -> Dict[str, List[float]]:
        """
        Full training loop with validation and checkpointing.
        
        Args:
            train_graphs: Training data.
            train_targets: Training targets.
            val_graphs: Validation data.
            val_targets: Validation targets.
            save_path: Path to save best model checkpoint.
            
        Returns:
            Training history dictionary.
        """
        import os
        
        epochs = self.config['gnn']['epochs']
        logger.info(f"🚀 Starting GNN training for {epochs} epochs...")
        
        for epoch in range(epochs):
            # Train
            train_loss = self.train_epoch(train_graphs, train_targets)
            
            # Validate
            val_metrics = self.validate(val_graphs, val_targets)
            
            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_metrics['val_loss'])
            self.history['temp_mae'].append(val_metrics['temp_mae'])
            self.history['power_mae'].append(val_metrics['power_mae'])
            
            # Checkpoint best model
            if val_metrics['val_loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['val_loss']
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': self.best_val_loss,
                    'config': self.config['gnn']
                }, save_path)
            
            # Logging
            if (epoch + 1) % 5 == 0 or epoch == 0:
                logger.info(
                    f"  Epoch {epoch + 1:3d}/{epochs} │ "
                    f"Train Loss: {train_loss:.4f} │ "
                    f"Val Loss: {val_metrics['val_loss']:.4f} │ "
                    f"Temp MAE: {val_metrics['temp_mae']:.4f} │ "
                    f"Power MAE: {val_metrics['power_mae']:.4f}"
                )
        
        logger.info(f"✅ GNN training complete. Best val loss: {self.best_val_loss:.4f}")
        logger.info(f"💾 Best model saved to {save_path}")
        
        return self.history


# ============================================================================
# Attention Visualizer
# ============================================================================

class AttentionVisualizer:
    """
    Extracts and formats GNN attention weights for visualization.
    
    Provides methods to:
        - Compute per-node attention importance scores
        - Generate attention heatmaps between racks
        - Identify most influential server connections
    
    This is critical for interpretability: showing datacenter operators
    WHY the model makes specific cooling recommendations.
    """
    
    @staticmethod
    def get_node_importance(
        model: DatacenterGATv2,
        graph: Data,
        device: torch.device
    ) -> np.ndarray:
        """
        Compute attention-based importance score for each server node.
        
        Higher values indicate servers that receive more attention from
        neighbors — typically hotspots or high-load servers.
        
        Args:
            model: Trained DatacenterGATv2 model.
            graph: Input graph Data object.
            device: Compute device.
            
        Returns:
            Array of importance scores [N].
        """
        model.eval()
        graph = graph.to(device)
        
        with torch.no_grad():
            model(graph.x, graph.edge_index, graph.edge_attr, return_attention=True)
        
        attention_weights = model.get_attention_weights()
        
        if not attention_weights:
            return np.ones(graph.num_nodes) / graph.num_nodes
        
        # Average attention across layers and heads
        # Each attention tensor: [E, num_heads]
        node_importance = np.zeros(graph.num_nodes)
        
        for attn in attention_weights:
            attn_np = attn.cpu().numpy()
            avg_attn = attn_np.mean(axis=1)  # Average across heads
            
            edge_index = graph.edge_index.cpu().numpy()
            
            # Sum incoming attention for each node
            for e, (src, dst) in enumerate(zip(edge_index[0], edge_index[1])):
                node_importance[dst] += avg_attn[e]
        
        # Normalize to [0, 1]
        if node_importance.max() > 0:
            node_importance = node_importance / node_importance.max()
        
        return node_importance
    
    @staticmethod
    def get_rack_attention_matrix(
        model: DatacenterGATv2,
        graph: Data,
        config: Dict[str, Any],
        device: torch.device
    ) -> np.ndarray:
        """
        Compute rack-to-rack attention matrix for heatmap visualization.
        
        Aggregates node-level attention to rack level, showing which racks
        most influence each other's thermal state.
        
        Args:
            model: Trained model.
            graph: Input graph.
            config: Configuration dict.
            device: Compute device.
            
        Returns:
            Attention matrix [num_racks, num_racks].
        """
        model.eval()
        graph = graph.to(device)
        
        num_racks = config['datacenter']['num_racks']
        spr = config['datacenter']['servers_per_rack']
        
        with torch.no_grad():
            model(graph.x, graph.edge_index, graph.edge_attr, return_attention=True)
        
        attention_weights = model.get_attention_weights()
        rack_matrix = np.zeros((num_racks, num_racks))
        
        if not attention_weights:
            return rack_matrix
        
        edge_index = graph.edge_index.cpu().numpy()
        
        for attn in attention_weights:
            attn_np = attn.cpu().numpy().mean(axis=1)
            
            for e, (src, dst) in enumerate(zip(edge_index[0], edge_index[1])):
                src_rack = src // spr
                dst_rack = dst // spr
                rack_matrix[src_rack][dst_rack] += attn_np[e]
        
        # Normalize
        if rack_matrix.max() > 0:
            rack_matrix = rack_matrix / rack_matrix.max()
        
        return rack_matrix
