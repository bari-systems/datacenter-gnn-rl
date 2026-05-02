"""
GATv2 Attention Heatmap Visualization

This script extracts the internal attention weights from the trained GNN
Encoder to provide Explainable AI (XAI) insights. It proves that the model
isn't just a black box, but actually "pays attention" to overheating
neighboring servers during a thermal spike.
"""

import os
import logging
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils import load_config, set_seed, get_device, setup_logging
from src.gnn_model import GNNEncoder
from src.data_processor import DatacenterSimulator, GraphConstructor

def main():
    setup_logging()
    logger = logging.getLogger(__name__)
    config = load_config()
    set_seed(config['seed'])
    device = get_device()
    
    os.makedirs("results/phase4", exist_ok=True)
    
    logger.info("="*60)
    logger.info("🔍 EXTRACTING GATv2 ATTENTION WEIGHTS")
    logger.info("="*60)
    
    # 1. Load trained GNN Encoder
    gnn_encoder = GNNEncoder(config).to(device)
    
    from src.forecasting import TemporalGNN
    
    forecaster = TemporalGNN(config).to(device)
    forecaster_path = "data/models/forecaster_best.pt"
    if os.path.exists(forecaster_path):
        checkpoint = torch.load(forecaster_path, map_location=device, weights_only=False)
        forecaster.load_state_dict(checkpoint['model_state_dict'])
        logger.info("✅ Forecaster loaded for attention extraction.")
    else:
        logger.warning("⚠️ No pre-trained Forecaster found. Using initialized weights.")
        
    forecaster.eval()
    
    # 2. Simulate a Heatwave on Rack 0
    sim = DatacenterSimulator(config)
    graph_constructor = GraphConstructor(config)
    
    state = sim.reset(pattern="burst")
    
    # Force an artificial thermal spike on the first 4 servers (Rack 0)
    state['inlet_temp'][0:4] = 95.0
    state['cpu_util'][0:4] = 1.0
    
    graph = graph_constructor.state_to_graph(state).to(device)
    
    # 3. Forward pass with return_attention=True on TemporalGNN's encode_graph
    with torch.no_grad():
        _ = forecaster.encode_graph(graph.x, graph.edge_index, graph.edge_attr, return_attention=True)
        
        # Get attention weights (Layer 1)
        attention_data = forecaster.get_attention_weights()
        if not attention_data:
            logger.error("❌ Failed to get attention weights.")
            return
            
        # attention_data[0] is from Layer 1. It is a tuple: (edge_index, attention_weights)
        edge_index, attn_weights = attention_data[0]
        
    edge_index = edge_index.cpu().numpy()
    # Average across the 4 attention heads
    attn_weights = attn_weights.mean(dim=1).cpu().numpy()
    
    # 4. Create an N x N attention matrix (32x32)
    num_servers = config['datacenter']['total_servers']
    attn_matrix = np.zeros((num_servers, num_servers))
    
    for i in range(len(attn_weights)):
        src = edge_index[0, i]
        dst = edge_index[1, i]
        attn_matrix[dst, src] = attn_weights[i]
        
    # 5. Plot the heatmap
    logger.info("📊 Generating Attention Heatmap...")
    plt.figure(figsize=(10, 8))
    
    # Mask out zero-attention pairs for cleaner visualization
    mask = attn_matrix == 0
    
    sns.heatmap(
        attn_matrix, 
        mask=mask,
        cmap="YlOrRd", 
        cbar_kws={'label': 'Attention Weight'},
        square=True,
        linewidths=0.5,
        linecolor='lightgray'
    )
    
    # Draw boxes around racks (8 servers per rack)
    for i in range(4):
        plt.axhline(y=i*8, color='k', linestyle='-', linewidth=2)
        plt.axhline(y=(i+1)*8, color='k', linestyle='-', linewidth=2)
        plt.axvline(x=i*8, color='k', linestyle='-', linewidth=2)
        plt.axvline(x=(i+1)*8, color='k', linestyle='-', linewidth=2)
        
    plt.title("GATv2 Attention Weights During Rack 0 Heatwave", fontsize=16, pad=20)
    plt.xlabel("Source Server (Heat Emitter)", fontsize=14)
    plt.ylabel("Target Server (Cooling Decision)", fontsize=14)
    
    plt.tight_layout()
    plt.savefig("results/phase4/attention_heatmap.png", dpi=300)
    logger.info("✅ XAI Heatmap saved to results/phase4/attention_heatmap.png")

if __name__ == "__main__":
    main()
