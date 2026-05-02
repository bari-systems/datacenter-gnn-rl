import os
import logging
import torch
import numpy as np
import matplotlib.pyplot as plt

from src.utils import load_config, set_seed, get_device, setup_logging
from src.data_processor import DatasetManager
from src.gnn_model import GNNEncoder
from src.forecasting import TemporalGNN, ForecastingTrainer
from src.rl_agent import DatacenterRLAgent
from src.environment import DatacenterEnv, evaluate_policy

def main():
    # Setup
    setup_logging()
    logger = logging.getLogger(__name__)
    config = load_config()
    set_seed(config['seed'])
    device = get_device()
    
    os.makedirs("results/phase3", exist_ok=True)
    
    # ---------------------------------------------------------
    # 1. Prepare GNN Spatial Encoder (Frozen Oracle)
    # ---------------------------------------------------------
    logger.info("="*60)
    logger.info("🧠 1. Preparing GNN Spatial Encoder")
    logger.info("="*60)
    
    gnn_encoder = GNNEncoder(config).to(device)
    # Note: We use the randomly initialized GNN Encoder, which acts as a valid 
    # spatial projection matrix for graph topologies if no pre-trained weights exist.
    gnn_encoder.eval()
    
    # ---------------------------------------------------------
    # 2. Prepare TemporalGNN Forecaster (Frozen Oracle)
    # ---------------------------------------------------------
    logger.info("="*60)
    logger.info("🔮 2. Preparing TemporalGNN Forecaster")
    logger.info("="*60)
    
    forecaster = TemporalGNN(config).to(device)
    forecaster_path = config['paths']['forecaster_checkpoint']
    
    if os.path.exists(forecaster_path):
        logger.info(f"Loading existing Forecaster from {forecaster_path}")
        checkpoint = torch.load(forecaster_path, map_location=device, weights_only=False)
        if "model_state_dict" in checkpoint:
            forecaster.load_state_dict(checkpoint["model_state_dict"])
        else:
            forecaster.load_state_dict(checkpoint)
    else:
        logger.info("Training Forecaster via Supervised Learning...")
        dataset_mgr = DatasetManager(config)
        
        # Generate 15 episodes of data for supervised training
        logger.info("Generating dataset for Forecaster training...")
        episodes = dataset_mgr.generate_dataset(num_episodes=15)
        
        inputs, targets = dataset_mgr.prepare_forecasting_data(episodes)
        
        # Simple train/val split (80/20)
        split = int(0.8 * len(inputs))
        train_in, val_in = inputs[:split], inputs[split:]
        train_tgt, val_tgt = targets[:split], targets[split:]
        
        trainer = ForecastingTrainer(forecaster, config, device)
        trainer.train(train_in, train_tgt, val_in, val_tgt, save_path=forecaster_path)
    
    # Freeze Forecaster
    forecaster.eval()
    
    # ---------------------------------------------------------
    # 3. Train the Proactive Agent (Forecaster + PPO)
    # ---------------------------------------------------------
    logger.info("="*60)
    logger.info("🤖 3. Training Proactive GNN-PPO Agent (500k timesteps)")
    logger.info("="*60)
    
    proactive_agent = DatacenterRLAgent(
        config, 
        use_gnn=True, 
        gnn_model=gnn_encoder,
        use_forecaster=True,
        forecaster=forecaster
    )
    
    proactive_path = "results/phase3/proactive_policy"
    if not os.path.exists(proactive_path + ".zip"):
        proactive_agent.train(
            total_timesteps=500000,  # 500k timesteps!
            save_path=proactive_path,
            log_path="results/phase3/proactive_log.csv"
        )
    else:
        logger.info(f"Loading existing Proactive Agent from {proactive_path}")
        proactive_agent.load(proactive_path + ".zip")
    
    # ---------------------------------------------------------
    # 4. Load the Reactive Agent (GNN-PPO without Forecaster)
    # ---------------------------------------------------------
    logger.info("="*60)
    logger.info("🤖 4. Loading Reactive GNN-PPO Agent (from Phase 2)")
    logger.info("="*60)
    
    reactive_agent = DatacenterRLAgent(
        config, 
        use_gnn=True, 
        gnn_model=gnn_encoder,
        use_forecaster=False,
        forecaster=None
    )
    
    reactive_path = "results/ablation/gnn_policy.zip"
    if os.path.exists(reactive_path):
        reactive_agent.load(reactive_path)
    else:
        logger.error(f"Could not find {reactive_path}. Did Phase 2 finish properly?")
        return

    # ---------------------------------------------------------
    # 5. Side-by-Side Evaluation
    # ---------------------------------------------------------
    logger.info("="*60)
    logger.info("📊 5. Running Side-by-Side Evaluation")
    logger.info("="*60)
    
    env_proactive = proactive_agent.eval_env
    env_reactive = reactive_agent.eval_env
    
    # Run evaluation episode
    proactive_metrics, _ = proactive_agent.run_single_episode(pattern="diurnal")
    reactive_metrics, _ = reactive_agent.run_single_episode(pattern="diurnal")
    
    # Align lengths
    min_len = min(len(proactive_metrics), len(reactive_metrics))
    timesteps = np.arange(min_len) * 5 / 60  # Hours
    
    proactive_pue = [m['pue'] for m in proactive_metrics][:min_len]
    reactive_pue = [m['pue'] for m in reactive_metrics][:min_len]
    
    proactive_temp = [m['max_temp_c'] for m in proactive_metrics][:min_len]
    reactive_temp = [m['max_temp_c'] for m in reactive_metrics][:min_len]
    
    # Plot PUE
    plt.figure(figsize=(10, 6))
    plt.plot(timesteps, reactive_pue, label="Reactive GNN-PPO (No Forecaster)", color="#e74c3c", linewidth=2, linestyle="--")
    plt.plot(timesteps, proactive_pue, label="Proactive GNN-PPO (With Forecaster)", color="#2ecc71", linewidth=2.5)
    plt.title("PUE: Reactive vs Proactive Agent", fontsize=14, pad=15)
    plt.xlabel("Time (Hours)", fontsize=12)
    plt.ylabel("Power Usage Effectiveness (PUE)", fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/phase3/pue_comparison.png", dpi=300)
    plt.close()
    
    # Plot Temperature
    plt.figure(figsize=(10, 6))
    plt.axhline(y=75.0, color='r', linestyle=':', label='Safety Threshold (75°C)', linewidth=2)
    plt.plot(timesteps, reactive_temp, label="Reactive GNN-PPO", color="#e74c3c", linewidth=2, linestyle="--")
    plt.plot(timesteps, proactive_temp, label="Proactive GNN-PPO", color="#2ecc71", linewidth=2.5)
    plt.title("Thermal Safety: Reactive vs Proactive Agent", fontsize=14, pad=15)
    plt.xlabel("Time (Hours)", fontsize=12)
    plt.ylabel("Max Server Inlet Temperature (°C)", fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/phase3/temp_comparison.png", dpi=300)
    plt.close()
    
    logger.info("✅ Phase 3 Complete! Plots saved to results/phase3/")

if __name__ == "__main__":
    main()
