"""
Multi-City Calibration Evaluation

This script evaluates the trained Proactive GNN-PPO Agent (from Phase 3)
across three distinct climatic profiles to prove its global generalization:
1. Mumbai, India (38°C - Tropical)
2. Dubai, UAE (45°C - Extreme Desert)
3. Singapore (32°C - Equatorial)
"""

import os
import logging
import copy
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils import load_config, set_seed, get_device, setup_logging
from src.gnn_model import GNNEncoder
from src.forecasting import TemporalGNN
from src.rl_agent import DatacenterRLAgent
from src.environment import DatacenterEnv

def main():
    setup_logging()
    logger = logging.getLogger(__name__)
    base_config = load_config()
    set_seed(base_config['seed'])
    device = get_device()
    
    os.makedirs("results/phase4", exist_ok=True)
    
    logger.info("="*60)
    logger.info("🌍 MULTI-CITY CALIBRATION")
    logger.info("="*60)
    
    # We need the GNN Encoder and Forecaster for the Proactive Agent
    gnn_encoder = GNNEncoder(base_config).to(device)
    forecaster = TemporalGNN(base_config).to(device)
    
    forecaster_path = "data/models/forecaster_best.pt"
    if os.path.exists(forecaster_path):
        import torch
        checkpoint = torch.load(forecaster_path, map_location=device, weights_only=False)
        forecaster.load_state_dict(checkpoint['model_state_dict'])
        forecaster.eval()
        logger.info("✅ Forecaster loaded.")
    else:
        logger.error("❌ Forecaster not found! Run phase 3 first.")
        return

    # Load the agent once
    agent = DatacenterRLAgent(
        base_config, 
        use_gnn=True, 
        gnn_model=gnn_encoder,
        use_forecaster=True,
        forecaster=forecaster
    )
    agent_path = "results/phase3/proactive_policy.zip"
    if os.path.exists(agent_path):
        agent.load(agent_path)
        logger.info("✅ Proactive Agent loaded.")
    else:
        logger.error("❌ Agent not found! Run phase 3 first.")
        return
        
    cities = {
        "Singapore": {"temp": 32.0, "color": "#3498db"}, # Blue
        "Mumbai": {"temp": 38.0, "color": "#2ecc71"},    # Green
        "Dubai": {"temp": 45.0, "color": "#e74c3c"}      # Red
    }
    
    city_metrics = {}
    
    # Evaluate for each city
    for city, props in cities.items():
        logger.info(f"\n✈️  Evaluating in {city} (Ambient: {props['temp']}°C)")
        
        # Override config
        city_config = copy.deepcopy(base_config)
        city_config['datacenter']['ambient_temp'] = props['temp']
        
        # Update agent's config temporarily
        agent.config = city_config
        
        # Run episode
        metrics, _ = agent.run_single_episode(pattern="diurnal")
        city_metrics[city] = metrics
        
        avg_pue = np.mean([m['pue'] for m in metrics])
        max_temp = np.max([m['max_temp_c'] for m in metrics])
        viol = sum(m['thermal_violations'] for m in metrics)
        
        logger.info(f"   Results -> Avg PUE: {avg_pue:.3f} | Max Temp: {max_temp:.1f}°C | Violations: {viol}")

    # Plotting
    logger.info("\n📊 Generating combined plots...")
    
    min_len = min(len(m) for m in city_metrics.values())
    timesteps = np.arange(min_len) * 5 / 60  # Hours
    
    # Plot PUE
    plt.figure(figsize=(10, 5))
    sns.set_theme(style="whitegrid")
    
    for city, props in cities.items():
        pue = [m['pue'] for m in city_metrics[city]][:min_len]
        plt.plot(timesteps, pue, label=f"{city} ({props['temp']}°C)", color=props['color'], linewidth=2.5)
        
    plt.title("Proactive Agent Efficiency Across Global Climates", fontsize=14, pad=15)
    plt.xlabel("Time (Hours)", fontsize=12)
    plt.ylabel("Power Usage Effectiveness (PUE)", fontsize=12)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig("results/phase4/multicity_pue.png", dpi=300)
    
    # Plot Temperature
    plt.figure(figsize=(10, 5))
    for city, props in cities.items():
        temp = [m['max_temp_c'] for m in city_metrics[city]][:min_len]
        plt.plot(timesteps, temp, label=f"{city} ({props['temp']}°C)", color=props['color'], linewidth=2.5)
        
    plt.axhline(y=75.0, color='r', linestyle=':', label='Hard Safety Limit (75°C)')
    plt.title("Maximum Datacenter Temperature Across Climates", fontsize=14, pad=15)
    plt.xlabel("Time (Hours)", fontsize=12)
    plt.ylabel("Max Temperature (°C)", fontsize=12)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig("results/phase4/multicity_temp.png", dpi=300)
    
    logger.info("✅ Phase 4 Multi-City Evaluation Complete! Plots saved to results/phase4/")

if __name__ == "__main__":
    main()
