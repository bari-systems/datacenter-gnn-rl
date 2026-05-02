"""
Reinforcement Learning agent for datacenter energy optimization.

Implements:
    - PPO training pipeline via Stable-Baselines3
    - Custom evaluation callback with logging
    - Baseline comparison framework
    - Model save/load utilities
    - Training result analysis and plotting

The agent learns to control 5 datacenter parameters (CRAH setpoint,
chiller power, workload migration, power management, fan speed) to
minimize energy consumption while maintaining thermal safety.

Author: Ayush
"""

import os
import logging
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

from src.environment import (
    DatacenterEnv,
    RuleBasedPolicy,
    RandomPolicy,
    StaticPolicy,
    evaluate_policy
)
from src.utils import (
    load_config,
    setup_logging,
    plot_training_curves,
    plot_comparison_bars,
    calculate_energy_savings
)

logger = logging.getLogger(__name__)


# ============================================================================
# Custom Training Callback
# ============================================================================

class DatacenterCallback(BaseCallback):
    """
    Custom callback for logging datacenter-specific metrics during PPO training.
    
    Tracks:
        - Episode rewards and lengths
        - Energy savings percentage vs baseline
        - PUE and WUE trends
        - Thermal violation counts
        - Carbon emission reduction
    
    Logs metrics every `log_freq` steps and saves training progress.
    """
    
    def __init__(
        self,
        log_freq: int = 5000,
        save_path: str = "results/training_log.csv",
        verbose: int = 1
    ):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.save_path = save_path
        
        self.episode_rewards = []
        self.episode_lengths = []
        self.energy_savings = []
        self.pue_values = []
        self.wue_values = []
        self.carbon_values = []
        self.violation_counts = []
        
        self._current_episode_reward = 0
        self._current_episode_length = 0
    
    def _on_step(self) -> bool:
        """Called at each training step."""
        # Track episode reward
        self._current_episode_reward += self.locals.get('rewards', [0])[0]
        self._current_episode_length += 1
        
        # Check for episode end
        dones = self.locals.get('dones', [False])
        if dones[0]:
            self.episode_rewards.append(self._current_episode_reward)
            self.episode_lengths.append(self._current_episode_length)
            
            # Extract info metrics
            infos = self.locals.get('infos', [{}])
            if infos:
                info = infos[0]
                self.energy_savings.append(info.get('energy_savings_pct', 0))
                self.pue_values.append(info.get('pue', 1.5))
                self.wue_values.append(info.get('wue', 1.0))
                self.carbon_values.append(info.get('carbon_kg', 0))
                self.violation_counts.append(info.get('thermal_violations', 0))
            
            self._current_episode_reward = 0
            self._current_episode_length = 0
        
        # Periodic logging
        if self.num_timesteps % self.log_freq == 0 and self.episode_rewards:
            recent_rewards = self.episode_rewards[-10:]
            recent_savings = self.energy_savings[-10:] if self.energy_savings else [0]
            recent_pue = self.pue_values[-10:] if self.pue_values else [1.5]
            
            logger.info(
                f"  Step {self.num_timesteps:>8d} │ "
                f"Reward: {np.mean(recent_rewards):>7.1f} │ "
                f"Energy Saved: {np.mean(recent_savings):>5.1f}% │ "
                f"PUE: {np.mean(recent_pue):.3f} │ "
                f"Episodes: {len(self.episode_rewards)}"
            )
        
        return True
    
    def _on_training_end(self) -> None:
        """Save training log when training completes."""
        self._save_log()
    
    def _save_log(self) -> None:
        """Save training metrics to CSV."""
        import pandas as pd
        
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        
        max_len = len(self.episode_rewards)
        
        df = pd.DataFrame({
            'episode': range(max_len),
            'reward': self.episode_rewards[:max_len],
            'length': self.episode_lengths[:max_len],
            'energy_savings_pct': (self.energy_savings[:max_len] + 
                                    [0] * (max_len - len(self.energy_savings))),
            'pue': (self.pue_values[:max_len] + 
                    [1.5] * (max_len - len(self.pue_values))),
            'wue': (self.wue_values[:max_len] + 
                    [1.0] * (max_len - len(self.wue_values)))
        })
        
        df.to_csv(self.save_path, index=False)
        logger.info(f"📁 Training log saved to {self.save_path}")
    
    def get_training_history(self) -> Dict[str, List[float]]:
        """Return training history for plotting."""
        return {
            'Episode Reward': self.episode_rewards,
            'Energy Savings (%)': self.energy_savings,
            'PUE': self.pue_values,
            'WUE': self.wue_values
        }


# ============================================================================
# PPO Agent Wrapper
# ============================================================================

class DatacenterRLAgent:
    """
    High-level wrapper for training and evaluating a PPO agent.
    
    Manages:
        - Environment creation and wrapping
        - PPO model instantiation with custom architecture
        - Training with monitoring and checkpointing
        - Baseline comparison (Rule-based, Random, Static)
        - Model save/load
    
    Architecture:
        PPO with MLP policy [256, 256, 128] using separate
        value and policy networks.
    """
    
    def __init__(
        self,
        config: Dict[str, Any],
        use_gnn: bool = False,
        gnn_model = None,
        use_forecaster: bool = False,
        forecaster = None
    ):
        """
        Initialize the RL agent.
        
        Args:
            config: Configuration dictionary from config.yaml.
            use_gnn: Whether to use the GNN encoder.
            gnn_model: Pre-trained GNN model (if use_gnn is True).
            use_forecaster: Whether to use the TemporalGNN forecaster.
            forecaster: Pre-trained TemporalGNN model.
        """
        self.config = config
        self.use_gnn = use_gnn
        self.gnn_model = gnn_model
        self.use_forecaster = use_forecaster
        self.forecaster = forecaster
        rl_cfg = config['rl']
        
        # Create training environment
        self.train_env = self._make_env()
        
        # Create evaluation environment
        self.eval_env = self._make_env()
        
        # PPO model
        policy_kwargs = {
            'net_arch': rl_cfg['policy_kwargs']['net_arch'],
            'activation_fn': torch.nn.ReLU
        }
        
        self.model = PPO(
            policy=rl_cfg['policy'],
            env=self.train_env,
            learning_rate=rl_cfg['learning_rate'],
            n_steps=rl_cfg['n_steps'],
            batch_size=rl_cfg['batch_size'],
            n_epochs=rl_cfg['n_epochs'],
            gamma=rl_cfg['gamma'],
            gae_lambda=rl_cfg['gae_lambda'],
            clip_range=rl_cfg['clip_range'],
            ent_coef=rl_cfg['ent_coef'],
            vf_coef=rl_cfg['vf_coef'],
            max_grad_norm=rl_cfg['max_grad_norm'],
            policy_kwargs=policy_kwargs,
            verbose=0,
            seed=config['seed']
        )
        
        self.callback = None
        self.training_results = None
        
        total_params = sum(
            p.numel() for p in self.model.policy.parameters()
        )
        logger.info(
            f"🤖 PPO Agent initialized: "
            f"{total_params:,} policy params, "
            f"lr={rl_cfg['learning_rate']}, "
            f"arch={rl_cfg['policy_kwargs']['net_arch']}"
        )
    
    def _make_env(self) -> DummyVecEnv:
        """Create a vectorized environment."""
        def _init():
            env = DatacenterEnv(
                self.config, 
                use_gnn_encoder=self.use_gnn, 
                gnn_encoder=self.gnn_model,
                use_forecaster=self.use_forecaster,
                forecaster=self.forecaster
            )
            env = Monitor(env)
            return env
        
        return DummyVecEnv([_init])
    
    def train(
        self,
        total_timesteps: Optional[int] = None,
        save_path: Optional[str] = None,
        log_path: str = "results/training_log.csv"
    ) -> Dict[str, Any]:
        """
        Train the PPO agent.
        
        Args:
            total_timesteps: Override total training steps (default from config).
            save_path: Path to save the trained model.
            log_path: Path for training log CSV.
            
        Returns:
            Training results dictionary.
        """
        if total_timesteps is None:
            total_timesteps = self.config['rl']['total_timesteps']
        
        if save_path is None:
            save_path = self.config['paths']['rl_checkpoint']
        
        logger.info(f"🚀 Starting PPO training for {total_timesteps:,} timesteps...")
        
        # Custom callback
        self.callback = DatacenterCallback(
            log_freq=self.config['rl']['eval_freq'],
            save_path=log_path
        )
        
        # Train
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=self.callback,
            progress_bar=False
        )
        
        # Save model
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        self.model.save(save_path)
        logger.info(f"💾 Model saved to {save_path}")
        
        # Evaluate final performance
        self.training_results = self.evaluate()
        
        return self.training_results
    
    def evaluate(self, num_episodes: int = 5) -> Dict[str, float]:
        """
        Evaluate the trained agent.
        
        Args:
            num_episodes: Number of evaluation episodes.
            
        Returns:
            Averaged evaluation metrics.
        """
        env = DatacenterEnv(
            self.config,
            use_gnn_encoder=self.use_gnn,
            gnn_encoder=self.gnn_model,
            use_forecaster=getattr(self, 'use_forecaster', False),
            forecaster=getattr(self, 'forecaster', None)
        )
        
        all_summaries = []
        
        for ep in range(num_episodes):
            obs, info = env.reset(seed=self.config['seed'] + ep + 1000)
            done = False
            total_reward = 0
            
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                done = terminated or truncated
            
            summary = env.get_episode_summary()
            summary['total_reward'] = total_reward
            all_summaries.append(summary)
        
        # Average across episodes
        avg_results = {}
        for key in all_summaries[0]:
            values = [s[key] for s in all_summaries]
            avg_results[key] = float(np.mean(values))
        
        logger.info(
            f"📊 PPO Evaluation ({num_episodes} episodes): "
            f"Reward={avg_results['total_reward']:.1f}, "
            f"Energy Saved={avg_results['energy_savings_pct']:.1f}%, "
            f"PUE={avg_results['avg_pue']:.3f}, "
            f"WUE={avg_results['avg_wue']:.3f}"
        )
        
        return avg_results
    
    def compare_with_baselines(
        self,
        num_episodes: int = 5
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare PPO agent against all baseline policies.
        
        Baselines:
            1. Rule-based PID controller
            2. Random policy
            3. Static (no optimization)
        
        Args:
            num_episodes: Number of episodes per policy.
            
        Returns:
            Dictionary mapping policy names to their metrics.
        """
        env = DatacenterEnv(
            self.config,
            use_gnn_encoder=self.use_gnn,
            gnn_encoder=self.gnn_model
        )
        
        results = {}
        
        # Evaluate baselines
        baselines = [
            RuleBasedPolicy(self.config),
            RandomPolicy(),
            StaticPolicy()
        ]
        
        for baseline in baselines:
            logger.info(f"  Evaluating baseline: {baseline.name}...")
            results[baseline.name] = evaluate_policy(
                env, baseline, num_episodes, seed=self.config['seed']
            )
        
        # Evaluate PPO
        logger.info("  Evaluating PPO agent...")
        results['PPO (Ours)'] = self.evaluate(num_episodes)
        
        # Log comparison
        logger.info("\n" + "=" * 70)
        logger.info("📊 POLICY COMPARISON RESULTS")
        logger.info("=" * 70)
        
        header = f"{'Policy':<20} {'Power(kW)':<12} {'PUE':<8} {'WUE':<8} {'Savings%':<10} {'Violations':<12}"
        logger.info(header)
        logger.info("-" * 70)
        
        for name, metrics in results.items():
            logger.info(
                f"{name:<20} "
                f"{metrics.get('avg_power_kw', 0):<12.2f} "
                f"{metrics.get('avg_pue', 0):<8.3f} "
                f"{metrics.get('avg_wue', 0):<8.3f} "
                f"{metrics.get('energy_savings_pct', 0):<10.1f} "
                f"{metrics.get('total_thermal_violations', 0):<12.0f}"
            )
        
        logger.info("=" * 70)
        
        return results
    
    def load(self, path: Optional[str] = None) -> None:
        """
        Load a pre-trained model.
        
        Args:
            path: Path to the saved model. Default from config.
        """
        if path is None:
            path = self.config['paths']['rl_checkpoint']
        
        if os.path.exists(path + ".zip") or os.path.exists(path):
            self.model = PPO.load(path, env=self.train_env)
            logger.info(f"✅ Model loaded from {path}")
        else:
            logger.warning(f"⚠️ No saved model found at {path}")
    
    def get_training_curves(self) -> Optional[Dict[str, List[float]]]:
        """Get training history from callback."""
        if self.callback:
            return self.callback.get_training_history()
        return None
    
    def run_single_episode(
        self,
        pattern: str = 'diurnal',
        deterministic: bool = True
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Run a single episode and return step-by-step data for visualization.
        
        Args:
            pattern: Workload pattern for the episode.
            deterministic: If True, use deterministic policy.
            
        Returns:
            Tuple of (step_metrics, step_actions) lists.
        """
        env = DatacenterEnv(
            self.config,
            use_gnn_encoder=self.use_gnn,
            gnn_encoder=self.gnn_model,
            use_forecaster=getattr(self, 'use_forecaster', False),
            forecaster=getattr(self, 'forecaster', None)
        )
        obs, info = env.reset(options={'pattern': pattern})
        
        step_metrics = []
        step_actions = []
        done = False
        
        while not done:
            action, _ = self.model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            
            step_metrics.append({k: v for k, v in info.items() 
                               if isinstance(v, (int, float))})
            step_actions.append(info.get('actions', {}))
            
            done = terminated or truncated
        
        return step_metrics, step_actions


# ============================================================================
# Quick Training Script
# ============================================================================

def train_full_pipeline(
    config_path: str = "config.yaml",
    quick_mode: bool = False
) -> Dict[str, Any]:
    """
    Run the complete training pipeline: GNN → Forecasting → RL.
    
    Args:
        config_path: Path to configuration file.
        quick_mode: If True, use reduced training steps for testing.
        
    Returns:
        Dictionary with all results.
    """
    from src.utils import load_config, set_seed, get_device, ensure_directories
    from src.data_processor import DatasetManager
    from src.gnn_model import DatacenterGATv2, GNNTrainer
    from src.forecasting import TemporalGNN, ForecastingTrainer
    
    # Setup
    config = load_config(config_path)
    set_seed(config['seed'])
    ensure_directories(config)
    device = get_device()
    
    if quick_mode:
        config['gnn']['epochs'] = 10
        config['forecasting']['epochs'] = 10
        config['rl']['total_timesteps'] = 50000
    
    results = {}
    
    # --- Phase 1: Generate Training Data ---
    logger.info("=" * 60)
    logger.info("📊 PHASE 1: Generating datacenter simulation data")
    logger.info("=" * 60)
    
    dataset_mgr = DatasetManager(config)
    episodes = dataset_mgr.generate_dataset(
        num_episodes=20 if quick_mode else config['simulation']['num_train_episodes']
    )
    
    # Split episodes
    n_train = int(len(episodes) * 0.7)
    n_val = int(len(episodes) * 0.15)
    
    train_episodes = episodes[:n_train]
    val_episodes = episodes[n_train:n_train + n_val]
    
    # --- Phase 2: Train GNN ---
    logger.info("\n" + "=" * 60)
    logger.info("🧠 PHASE 2: Training GATv2 Graph Neural Network")
    logger.info("=" * 60)
    
    gnn_model = DatacenterGATv2(config)
    gnn_trainer = GNNTrainer(gnn_model, config, device)
    
    train_graphs, train_targets = dataset_mgr.prepare_gnn_training_data(train_episodes)
    val_graphs, val_targets = dataset_mgr.prepare_gnn_training_data(val_episodes)
    
    # Subsample for faster training
    max_samples = 5000 if quick_mode else 20000
    if len(train_graphs) > max_samples:
        idx = np.random.choice(len(train_graphs), max_samples, replace=False)
        train_graphs = [train_graphs[i] for i in idx]
        train_targets = [train_targets[i] for i in idx]
    
    if len(val_graphs) > max_samples // 4:
        idx = np.random.choice(len(val_graphs), max_samples // 4, replace=False)
        val_graphs = [val_graphs[i] for i in idx]
        val_targets = [val_targets[i] for i in idx]
    
    gnn_history = gnn_trainer.train(
        train_graphs, train_targets,
        val_graphs, val_targets,
        save_path=config['paths']['gnn_checkpoint']
    )
    results['gnn_history'] = gnn_history
    
    # --- Phase 3: Train Forecasting Model ---
    logger.info("\n" + "=" * 60)
    logger.info("⏱️  PHASE 3: Training Temporal GNN Forecaster")
    logger.info("=" * 60)
    
    forecast_model = TemporalGNN(config)
    forecast_trainer = ForecastingTrainer(forecast_model, config, device)
    
    train_inputs, train_targets_fc = dataset_mgr.prepare_forecasting_data(train_episodes)
    val_inputs, val_targets_fc = dataset_mgr.prepare_forecasting_data(val_episodes)
    
    # Subsample forecasting data
    max_fc = 500 if quick_mode else 2000
    if len(train_inputs) > max_fc:
        idx = np.random.choice(len(train_inputs), max_fc, replace=False)
        train_inputs = [train_inputs[i] for i in idx]
        train_targets_fc = [train_targets_fc[i] for i in idx]
    
    if len(val_inputs) > max_fc // 4:
        idx = np.random.choice(len(val_inputs), max_fc // 4, replace=False)
        val_inputs = [val_inputs[i] for i in idx]
        val_targets_fc = [val_targets_fc[i] for i in idx]
    
    fc_history = forecast_trainer.train(
        train_inputs, train_targets_fc,
        val_inputs, val_targets_fc,
        save_path=config['paths']['forecaster_checkpoint']
    )
    results['forecasting_history'] = fc_history
    
    # --- Phase 4: Train RL Agent ---
    logger.info("\n" + "=" * 60)
    logger.info("🤖 PHASE 4: Training PPO Reinforcement Learning Agent (with GNN)")
    logger.info("=" * 60)
    
    rl_agent = DatacenterRLAgent(config, use_gnn=True, gnn_model=gnn_model)
    rl_results = rl_agent.train()
    results['rl_results'] = rl_results
    
    # --- Phase 5: Compare with Baselines ---
    logger.info("\n" + "=" * 60)
    logger.info("📊 PHASE 5: Comparing with Baseline Policies")
    logger.info("=" * 60)
    
    comparison = rl_agent.compare_with_baselines(num_episodes=3)
    results['baseline_comparison'] = comparison
    
    # --- Save Results ---
    logger.info("\n" + "=" * 60)
    logger.info("✅ TRAINING COMPLETE!")
    logger.info("=" * 60)
    
    # Plot training curves
    if gnn_history:
        plot_training_curves(
            {'Train Loss': gnn_history['train_loss'],
             'Val Loss': gnn_history['val_loss']},
            title="GNN Training Progress",
            save_path="results/gnn_training_curves.png"
        )
    
    return results
