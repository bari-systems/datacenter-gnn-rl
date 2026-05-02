"""
Ablation Study: GNN vs MLP

This script trains two PPO agents on the same datacenter environment:
1. MLP Baseline (no graph structure)
2. GATv2 Agent (uses graph embeddings)

It then evaluates both over a 24-hour episode and generates
comparison plots to prove the value of the graph representation.
"""

import os
import torch
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils import load_config, set_seed, get_device
from src.data_processor import DatasetManager
from src.gnn_model import DatacenterGATv2, GNNTrainer, GNNEncoder
from src.rl_agent import DatacenterRLAgent
from src.environment import DatacenterEnv, evaluate_policy, StaticPolicy

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

def main():
    config = load_config("config.yaml")
    set_seed(config['seed'])
    device = get_device()
    
    # We will run a reduced training session for speed (e.g., 50k steps)
    # You can increase this for final paper plots.
    training_steps = 100000
    
    os.makedirs("results/ablation", exist_ok=True)
    
    # ---------------------------------------------------------
    # 1. Train MLP Baseline
    # ---------------------------------------------------------
    logger.info("="*60)
    logger.info("🚂 Training MLP Baseline Agent")
    logger.info("="*60)
    
    mlp_agent = DatacenterRLAgent(config, use_gnn=False, gnn_model=None)
    
    if not os.path.exists("results/ablation/mlp_policy.zip"):
        mlp_results = mlp_agent.train(
            total_timesteps=training_steps, 
            save_path="results/ablation/mlp_policy",
            log_path="results/ablation/mlp_log.csv"
        )
    else:
        logger.info("Loading existing MLP Baseline from results/ablation/mlp_policy.zip")
        mlp_agent.load("results/ablation/mlp_policy.zip")
    
    # ---------------------------------------------------------
    # 2. Prepare GNN
    # ---------------------------------------------------------
    logger.info("="*60)
    logger.info("🧠 Preparing GNN Encoder")
    logger.info("="*60)
    
    gnn_model = GNNEncoder(config).to(device)
    
    # Optional: Load pre-trained GNN if available (though GNNEncoder is often used as a random projection if inside Env)
    # gnn_path = config['paths']['gnn_checkpoint']
    # if os.path.exists(gnn_path):
    #     checkpoint = torch.load(gnn_path, map_location=device, weights_only=False)
    #     if "model_state_dict" in checkpoint:
    #         # Only load matching backbone weights
    #         pass
    
    gnn_model.eval()
    
    # ---------------------------------------------------------
    # 3. Train GNN Agent
    # ---------------------------------------------------------
    logger.info("="*60)
    logger.info("🚂 Training GNN-PPO Agent")
    logger.info("="*60)
    
    gnn_agent = DatacenterRLAgent(config, use_gnn=True, gnn_model=gnn_model)
    
    if not os.path.exists("results/ablation/gnn_policy.zip"):
        gnn_results = gnn_agent.train(
            total_timesteps=training_steps,
            save_path="results/ablation/gnn_policy",
            log_path="results/ablation/gnn_log.csv"
        )
    else:
        logger.info("Loading existing GNN-PPO Agent from results/ablation/gnn_policy.zip")
        gnn_agent.load("results/ablation/gnn_policy.zip")
    
    # ---------------------------------------------------------
    # 4. Evaluation & Plotting
    # ---------------------------------------------------------
    logger.info("="*60)
    logger.info("📊 Running Side-by-Side Evaluation")
    logger.info("="*60)
    
    # Run a single deterministic episode for both to get exact trajectories
    mlp_metrics, _ = mlp_agent.run_single_episode(pattern="diurnal")
    gnn_metrics, _ = gnn_agent.run_single_episode(pattern="diurnal")
    
    # Also get Static baseline for reference
    static_policy = StaticPolicy()
    env = DatacenterEnv(config)
    obs, info = env.reset(options={'pattern': 'diurnal'})
    static_metrics = []
    done = False
    while not done:
        action, _ = static_policy.predict(obs)
        obs, _, terminated, truncated, info = env.step(action)
        static_metrics.append({k: v for k,v in info.items() if isinstance(v, (int, float))})
        done = terminated or truncated
        
    # Find the minimum length among all trajectories
    min_len = min(len(mlp_metrics), len(gnn_metrics), len(static_metrics))
    
    # Extract and crop arrays to minimum length
    timesteps = np.arange(min_len) * 5 / 60  # Hours
    
    mlp_pue = [m['pue'] for m in mlp_metrics][:min_len]
    gnn_pue = [m['pue'] for m in gnn_metrics][:min_len]
    static_pue = [m['pue'] for m in static_metrics][:min_len]
    
    mlp_temp = [m['max_temp_c'] for m in mlp_metrics][:min_len]
    gnn_temp = [m['max_temp_c'] for m in gnn_metrics][:min_len]
    static_temp = [m['max_temp_c'] for m in static_metrics][:min_len]
    
    mlp_viol = sum(m['thermal_violations'] for m in mlp_metrics)
    gnn_viol = sum(m['thermal_violations'] for m in gnn_metrics)
    
    logger.info(f"MLP Violations: {mlp_viol}")
    logger.info(f"GNN Violations: {gnn_viol}")
    
    # Plot 1: PUE over time
    plt.figure(figsize=(10, 5))
    sns.set_theme(style="whitegrid")
    
    plt.plot(timesteps, static_pue, label="Static Baseline", linestyle="--", color="gray", linewidth=2)
    plt.plot(timesteps, mlp_pue, label="MLP Agent (No Graph)", color="#e74c3c", linewidth=2.5)
    plt.plot(timesteps, gnn_pue, label="GATv2 Agent (Ours)", color="#2ecc71", linewidth=2.5)
    
    plt.title("PUE Comparison: GNN vs MLP", fontsize=14, pad=15)
    plt.xlabel("Time (Hours)", fontsize=12)
    plt.ylabel("Power Usage Effectiveness (PUE)", fontsize=12)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig("results/ablation/pue_ablation.png", dpi=300)
    
    # Plot 2: Max Temperature over time
    plt.figure(figsize=(10, 5))
    plt.plot(timesteps, static_temp, label="Static Baseline", linestyle="--", color="gray", linewidth=2)
    plt.plot(timesteps, mlp_temp, label="MLP Agent", color="#e74c3c", linewidth=2.5)
    plt.plot(timesteps, gnn_temp, label="GATv2 Agent", color="#2ecc71", linewidth=2.5)
    plt.axhline(y=75.0, color='r', linestyle=':', label='Hard Safety Limit (75°C)')
    
    plt.title("Maximum Datacenter Temperature", fontsize=14, pad=15)
    plt.xlabel("Time (Hours)", fontsize=12)
    plt.ylabel("Max Temperature (°C)", fontsize=12)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig("results/ablation/temp_ablation.png", dpi=300)
    
    logger.info("✅ Plots saved to results/ablation/")

if __name__ == "__main__":
    main()
