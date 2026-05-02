"""
Temporal forecasting module for datacenter energy and temperature prediction.

Implements:
    - TemporalGNN: Combines GATv2 spatial encoder with GRU temporal decoder
      for multi-step forecasting of energy demand and temperature
    - ForecastingTrainer: Training pipeline with sliding window datasets

The model takes a window of graph snapshots (12 timesteps = 1 hour) and
predicts the next 6 timesteps (30 minutes) of per-node features.

Architecture:
    [Graph_t-11, ..., Graph_t] → GATv2 Encoder → [h_t-11, ..., h_t]
    → GRU(128) → Linear → [Pred_t+1, ..., Pred_t+6]

Author: Ayush
"""

import logging
from typing import Dict, Any, Tuple, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool
from torch_geometric.data import Data

logger = logging.getLogger(__name__)


# ============================================================================
# Temporal GNN Forecasting Model
# ============================================================================

class TemporalGNN(nn.Module):
    """
    Spatiotemporal forecasting model combining GATv2 and GRU.
    
    Captures both:
        - Spatial dependencies: Heat transfer between servers via GATv2 attention
        - Temporal dynamics: Time-series patterns via GRU recurrence
    
    Architecture:
        1. Spatial Encoder (GATv2): Processes each graph snapshot independently
           to capture inter-server relationships
        2. Temporal Encoder (GRU): Processes the sequence of graph embeddings
           to capture temporal patterns (diurnal cycles, load ramps)
        3. Decoder: Multi-step prediction head for future timesteps
    
    Input: Window of 12 graph snapshots (1 hour at 5-min intervals)
    Output: 6 predicted graph feature vectors (30 minutes ahead)
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the Temporal GNN.
        
        Args:
            config: Configuration dictionary with 'forecasting' section.
        """
        super().__init__()
        
        fc_cfg = config['forecasting']
        self.window_size = fc_cfg['window_size']       # 12
        self.forecast_horizon = fc_cfg['forecast_horizon']  # 6
        self.gru_hidden = fc_cfg['gru_hidden']         # 128
        self.gru_layers = fc_cfg['gru_layers']         # 2
        
        node_features = config['graph']['node_features']  # 8
        num_servers = config['datacenter']['total_servers']  # 32
        edge_dim = config['graph']['edge_feature_dim']  # 2
        
        self.num_servers = num_servers
        
        # --- Spatial Encoder (lightweight GATv2) ---
        spatial_hidden = 32
        self.spatial_edge_proj = nn.Linear(edge_dim, spatial_hidden)
        self.spatial_input_proj = nn.Linear(node_features, spatial_hidden)
        
        self.spatial_conv1 = GATv2Conv(
            spatial_hidden, spatial_hidden // 4, heads=4,
            edge_dim=spatial_hidden, concat=True, add_self_loops=True
        )
        self.spatial_norm1 = nn.LayerNorm(spatial_hidden)
        
        self.spatial_conv2 = GATv2Conv(
            spatial_hidden, spatial_hidden // 4, heads=4,
            edge_dim=spatial_hidden, concat=True, add_self_loops=True
        )
        self.spatial_norm2 = nn.LayerNorm(spatial_hidden)
        
        # Graph-level pooling output dimension
        self.spatial_out_dim = spatial_hidden  # After mean pooling
        
        # --- Temporal Encoder (GRU) ---
        self.gru = nn.GRU(
            input_size=self.spatial_out_dim,
            hidden_size=self.gru_hidden,
            num_layers=self.gru_layers,
            batch_first=True,
            dropout=0.1 if self.gru_layers > 1 else 0.0
        )
        
        # --- Multi-step Decoder ---
        # Predicts future node features for each forecast step
        self.decoder = nn.Sequential(
            nn.Linear(self.gru_hidden, self.gru_hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.gru_hidden, self.forecast_horizon * node_features)
        )
        
        # Store config
        self.node_features = node_features
        
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(
            f"⏱️  TemporalGNN initialized: "
            f"window={self.window_size}, horizon={self.forecast_horizon}, "
            f"{total_params:,} params"
        )
    
    def encode_graph(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> torch.Tensor:
        """
        Encode a single graph snapshot to a fixed-size vector.
        
        Args:
            x: Node features [N, 8].
            edge_index: Edge connectivity [2, E].
            edge_attr: Edge features [E, 2].
            
        Returns:
            Graph embedding [spatial_out_dim].
        """
        # Edge projection
        if edge_attr is not None:
            edge_attr = self.spatial_edge_proj(edge_attr)
        
        h = self.spatial_input_proj(x)
        
        self._attention_weights = []
        
        # GATv2 Layer 1
        if return_attention:
            out1, attn1 = self.spatial_conv1(h, edge_index, edge_attr=edge_attr, return_attention_weights=True)
            self._attention_weights.append(attn1)
            h = h + out1
        else:
            h = h + self.spatial_conv1(h, edge_index, edge_attr=edge_attr)
        h = self.spatial_norm1(h)
        h = F.elu(h)
        
        # GATv2 Layer 2
        if return_attention:
            out2, attn2 = self.spatial_conv2(h, edge_index, edge_attr=edge_attr, return_attention_weights=True)
            self._attention_weights.append(attn2)
            h = h + out2
        else:
            h = h + self.spatial_conv2(h, edge_index, edge_attr=edge_attr)
        h = self.spatial_norm2(h)
        h = F.elu(h)
        
        # Graph-level pooling (mean)→ graph-level vector
        graph_embed = h.mean(dim=0)  # [spatial_out_dim]
        
        return graph_embed
    
    def forward(
        self,
        graph_sequence: List[Data]
    ) -> torch.Tensor:
        """
        Forward pass: encode graph sequence → GRU → decode forecast.
        
        Args:
            graph_sequence: List of T graph Data objects (T = window_size).
            
        Returns:
            Predictions [forecast_horizon, node_features] — averaged over nodes.
        """
        device = next(self.parameters()).device
        
        # Encode each graph in the sequence
        spatial_embeddings = []
        for graph in graph_sequence:
            graph = graph.to(device)
            embed = self.encode_graph(graph.x, graph.edge_index, graph.edge_attr)
            spatial_embeddings.append(embed)
        
        # Stack to sequence: [1, window_size, spatial_out_dim]
        sequence = torch.stack(spatial_embeddings).unsqueeze(0)
        
        # GRU temporal encoding
        gru_out, _ = self.gru(sequence)
        
        # Use last hidden state for prediction
        last_hidden = gru_out[:, -1, :]  # [1, gru_hidden]
        
        # Decode to multi-step predictions
        predictions = self.decoder(last_hidden)  # [1, horizon * node_features]
        
        # Reshape: [forecast_horizon, node_features]
        predictions = predictions.view(self.forecast_horizon, self.node_features)
        
        return predictions

    def get_attention_weights(self) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Retrieve stored attention weights from the last forward pass of encode_graph.
        
        Returns:
            List of (edge_index, attention_weights) tuples.
        """
        if not hasattr(self, '_attention_weights') or not self._attention_weights:
            logger.warning("No attention weights stored. Run encode_graph with return_attention=True.")
            return []
        return self._attention_weights
    
    def predict_sequence(
        self,
        graph_sequence: List[Data]
    ) -> Dict[str, np.ndarray]:
        """
        Generate human-readable forecasting predictions.
        
        Args:
            graph_sequence: Input window of graphs.
            
        Returns:
            Dict with predicted arrays for each feature over forecast horizon.
        """
        self.eval()
        with torch.no_grad():
            predictions = self.forward(graph_sequence)
        
        pred_np = predictions.cpu().numpy()
        
        feature_names = [
            'cpu_util', 'memory_util', 'inlet_temp', 'outlet_temp',
            'power', 'fan_speed', 'workload_type', 'rack_position'
        ]
        
        return {
            name: pred_np[:, i] for i, name in enumerate(feature_names)
        }


# ============================================================================
# Forecasting Trainer
# ============================================================================

class ForecastingTrainer:
    """
    Training pipeline for the TemporalGNN forecasting model.
    
    Features:
        - MSE loss on predicted vs actual future features
        - Cosine annealing learning rate schedule
        - Validation with MAPE metric
        - Best model checkpointing
    """
    
    def __init__(
        self,
        model: TemporalGNN,
        config: Dict[str, Any],
        device: torch.device
    ):
        """
        Initialize the forecasting trainer.
        
        Args:
            model: TemporalGNN model instance.
            config: Configuration dictionary.
            device: Training device.
        """
        self.model = model.to(device)
        self.config = config
        self.device = device
        
        fc_cfg = config['forecasting']
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=fc_cfg['learning_rate'],
            weight_decay=1e-4
        )
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=fc_cfg['epochs'],
            eta_min=1e-6
        )
        
        self.mse_loss = nn.MSELoss()
        
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_mape': []
        }
        
        self.best_val_loss = float('inf')
    
    def _compute_target(self, target_graphs: List[Data]) -> torch.Tensor:
        """
        Extract target features from future graph snapshots.
        
        Computes the average node features for each future timestep.
        
        Args:
            target_graphs: List of future graph Data objects.
            
        Returns:
            Target tensor [horizon, node_features].
        """
        targets = []
        for graph in target_graphs:
            # Average node features across all servers
            avg_features = graph.x.mean(dim=0)
            targets.append(avg_features)
        
        return torch.stack(targets)
    
    def train_epoch(
        self,
        input_windows: List[List[Data]],
        target_windows: List[List[Data]]
    ) -> float:
        """
        Run one training epoch.
        
        Args:
            input_windows: List of input graph sequences.
            target_windows: List of target graph sequences.
            
        Returns:
            Average training loss.
        """
        self.model.train()
        total_loss = 0.0
        
        indices = np.random.permutation(len(input_windows))
        
        for idx in indices:
            self.optimizer.zero_grad()
            
            # Forward pass
            predictions = self.model(input_windows[idx])
            target = self._compute_target(target_windows[idx]).to(self.device)
            
            # MSE loss
            loss = self.mse_loss(predictions, target)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
        
        self.scheduler.step()
        return total_loss / max(len(indices), 1)
    
    @torch.no_grad()
    def validate(
        self,
        input_windows: List[List[Data]],
        target_windows: List[List[Data]]
    ) -> Dict[str, float]:
        """
        Validate and compute metrics.
        
        Args:
            input_windows: Validation input sequences.
            target_windows: Validation target sequences.
            
        Returns:
            Dictionary of validation metrics.
        """
        self.model.eval()
        total_loss = 0.0
        mape_vals = []
        
        for input_seq, target_seq in zip(input_windows, target_windows):
            predictions = self.model(input_seq)
            target = self._compute_target(target_seq).to(self.device)
            
            loss = self.mse_loss(predictions, target)
            total_loss += loss.item()
            
            # MAPE (avoid division by zero)
            abs_target = torch.abs(target)
            mask = abs_target > 0.01
            if mask.any():
                mape = (torch.abs(predictions[mask] - target[mask]) / abs_target[mask]).mean()
                mape_vals.append(mape.item() * 100)
        
        n = max(len(input_windows), 1)
        
        return {
            'val_loss': total_loss / n,
            'val_mape': np.mean(mape_vals) if mape_vals else 0.0
        }
    
    def train(
        self,
        train_inputs: List[List[Data]],
        train_targets: List[List[Data]],
        val_inputs: List[List[Data]],
        val_targets: List[List[Data]],
        save_path: str = "data/models/forecaster_best.pt"
    ) -> Dict[str, List[float]]:
        """
        Full training loop with validation and checkpointing.
        
        Args:
            train_inputs: Training input windows.
            train_targets: Training target windows.
            val_inputs: Validation input windows.
            val_targets: Validation target windows.
            save_path: Path to save best model.
            
        Returns:
            Training history dictionary.
        """
        import os
        
        epochs = self.config['forecasting']['epochs']
        logger.info(f"🚀 Starting Forecasting training for {epochs} epochs...")
        
        for epoch in range(epochs):
            train_loss = self.train_epoch(train_inputs, train_targets)
            val_metrics = self.validate(val_inputs, val_targets)
            
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_metrics['val_loss'])
            self.history['val_mape'].append(val_metrics['val_mape'])
            
            # Checkpoint best model
            if val_metrics['val_loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['val_loss']
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'val_loss': self.best_val_loss,
                    'val_mape': val_metrics['val_mape']
                }, save_path)
            
            if (epoch + 1) % 5 == 0 or epoch == 0:
                logger.info(
                    f"  Epoch {epoch + 1:3d}/{epochs} │ "
                    f"Train: {train_loss:.4f} │ "
                    f"Val: {val_metrics['val_loss']:.4f} │ "
                    f"MAPE: {val_metrics['val_mape']:.1f}%"
                )
        
        logger.info(
            f"✅ Forecasting training complete. "
            f"Best val loss: {self.best_val_loss:.4f}"
        )
        
        return self.history
