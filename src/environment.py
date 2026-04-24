"""
Gymnasium environment for datacenter energy optimization via RL.

Implements a physics-based datacenter simulation wrapped as a standard
Gymnasium environment, compatible with Stable-Baselines3.

The agent controls 5 continuous actions:
    1. CRAH setpoint adjustment (°C)
    2. Chiller power fraction [0.2, 1.0]
    3. Workload migration intensity [0, 1]
    4. Server power management aggressiveness [0, 1]
    5. Fan speed multiplier [0.5, 2.0]

The reward balances energy efficiency, thermal safety, action smoothness,
renewable utilization, and water usage (for NEOM net-zero alignment).

Observation space includes GNN-encoded graph state, global metrics,
and forecasting features for look-ahead planning.

Author: Ayush
"""

import logging
from typing import Dict, Any, Tuple, Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.data_processor import DatacenterSimulator, GraphConstructor
from src.utils import calculate_pue, calculate_wue, calculate_carbon_emissions

logger = logging.getLogger(__name__)


class DatacenterEnv(gym.Env):
    """
    Gymnasium environment for datacenter cooling and workload optimization.
    
    Simulates a 32-server datacenter over 24-hour episodes (288 steps).
    
    The observation includes:
        - Flattened and normalized server features (32 × 8 = 256 dims,
          optionally compressed to 128 via GNN encoder)
        - Global metrics: PUE, WUE, total power, outside temp, time encoding
        - Previous action (for smoothness calculation)
    
    The environment models realistic thermal dynamics influenced by the
    Google Cluster Trace 2019 workload distributions and Cold Source
    Control Dataset thermal patterns.
    
    Reward Design (multi-objective):
        R = -α·P_total - β·max(0, T_max - T_safe) - γ·‖ΔA‖ + δ·R_renew - ε·W_water
        
        α = 1.0   : Energy minimization
        β = 10.0  : Thermal safety penalty (hard constraint)
        γ = 0.1   : Action smoothness (prevent oscillation)
        δ = 0.5   : Renewable usage bonus
        ε = 0.3   : Water usage penalty (NEOM net-zero)
    """
    
    metadata = {"render_modes": ["human"]}
    
    def __init__(
        self,
        config: Dict[str, Any],
        use_gnn_encoder: bool = False,
        gnn_encoder=None,
        use_forecaster: bool = False,
        forecaster=None,
        render_mode: Optional[str] = None
    ):
        """
        Initialize the datacenter environment.
        
        Args:
            config: Configuration dictionary from config.yaml.
            use_gnn_encoder: If True, use GNN to compress graph features.
            gnn_encoder: Pre-trained GNNEncoder model (required if use_gnn_encoder=True).
            use_forecaster: If True, append TemporalGNN 6-step forecast embedding to obs.
                            Requires a pre-trained TemporalGNN and RETRAINING the PPO agent
                            with the expanded observation space. Default False preserves
                            backward compatibility with the existing rl_best.zip checkpoint.
            forecaster: Pre-trained TemporalGNN model (required if use_forecaster=True).
            render_mode: Gymnasium render mode.
        """
        super().__init__()
        
        self.config = config
        dc_cfg = config['datacenter']
        env_cfg = config['environment']
        
        self.render_mode = render_mode
        
        # Datacenter simulator
        self.simulator = DatacenterSimulator(config)
        self.graph_constructor = GraphConstructor(config)
        
        # Environment parameters
        self.num_servers = dc_cfg['total_servers']
        self.max_safe_temp = dc_cfg['max_safe_temp']
        self.steps_per_episode = env_cfg['steps_per_episode']
        self.timestep_minutes = env_cfg['timestep_minutes']
        
        # Feature encoding
        self.use_gnn_encoder = use_gnn_encoder
        self.gnn_encoder = gnn_encoder
        
        # Forecaster integration (optional — requires retraining PPO if enabled)
        self.use_forecaster = use_forecaster
        self.forecaster = forecaster
        fc_cfg = config.get('forecasting', {})
        self._window_size = fc_cfg.get('window_size', 12)       # 12-step lookback
        self._gru_hidden = fc_cfg.get('gru_hidden', 128)        # Forecaster embedding dim
        self._graph_history = []                                  # Sliding window buffer
        
        # Observation dimension
        if use_gnn_encoder and gnn_encoder is not None:
            state_dim = env_cfg['gnn_encoding_dim']  # 128
        else:
            state_dim = self.num_servers * 8  # 256 (flattened node features)
        
        global_dim = env_cfg['global_features']  # 6
        action_dim = 5
        # When forecaster is active, append gru_hidden-dim forecast embedding
        forecast_dim = self._gru_hidden if (use_forecaster and forecaster is not None) else 0
        
        self.obs_dim = state_dim + global_dim + action_dim + forecast_dim
        
        # --- Action Space ---
        # 5 continuous actions normalized to [-1, 1]
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(5,),
            dtype=np.float32
        )
        
        # --- Observation Space ---
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.obs_dim,),
            dtype=np.float32
        )
        
        # Reward weights
        rw = env_cfg['reward']
        self.alpha = rw['energy_weight']
        self.beta = rw['thermal_penalty']
        self.gamma = rw['smoothness_weight']
        self.delta = rw['renewable_bonus']
        self.epsilon = rw['water_penalty']
        
        # Action scaling parameters
        act_cfg = env_cfg['actions']
        self.action_scales = {
            'crah_delta': act_cfg['crah_setpoint_range'],
            'chiller_frac': act_cfg['chiller_power_range'],
            'migration': act_cfg['migration_intensity'],
            'power_mgmt': act_cfg['power_management'],
            'fan_mult': act_cfg['fan_speed_multiplier']
        }
        
        # State tracking
        self.current_step = 0
        self.previous_action = np.zeros(5, dtype=np.float32)
        self.episode_metrics = []
        self.workload_patterns = config['simulation']['workload_patterns']
        
        # Baseline metrics (computed during reset for comparison)
        self.baseline_power = None
        
        if use_forecaster and forecaster is not None:
            logger.info(
                f"🌐 DatacenterEnv initialized: obs_dim={self.obs_dim} "
                f"(+{self._gru_hidden} forecaster embedding), action_dim=5, "
                f"episode_steps={self.steps_per_episode}"
            )
        else:
            logger.info(
                f"🌐 DatacenterEnv initialized: obs_dim={self.obs_dim}, action_dim=5, "
                f"episode_steps={self.steps_per_episode}"
            )
    
    def _scale_action(self, action: np.ndarray) -> Tuple[float, ...]:
        """
        Scale normalized actions [-1, 1] to physical ranges.
        
        Args:
            action: Normalized action vector [5].
            
        Returns:
            Tuple of (crah_delta, chiller_frac, migration, power_mgmt, fan_mult).
        """
        a = np.clip(action, -1.0, 1.0)
        
        # CRAH delta: [-3, 3] °C
        crah_range = self.action_scales['crah_delta']
        crah_delta = (a[0] + 1) / 2 * (crah_range[1] - crah_range[0]) + crah_range[0]
        
        # Chiller fraction: [0.2, 1.0]
        chiller_range = self.action_scales['chiller_frac']
        chiller_frac = (a[1] + 1) / 2 * (chiller_range[1] - chiller_range[0]) + chiller_range[0]
        
        # Migration intensity: [0, 1]
        mig_range = self.action_scales['migration']
        migration = (a[2] + 1) / 2 * (mig_range[1] - mig_range[0]) + mig_range[0]
        
        # Power management: [0, 1]
        pm_range = self.action_scales['power_mgmt']
        power_mgmt = (a[3] + 1) / 2 * (pm_range[1] - pm_range[0]) + pm_range[0]
        
        # Fan multiplier: [0.5, 2.0]
        fan_range = self.action_scales['fan_mult']
        fan_mult = (a[4] + 1) / 2 * (fan_range[1] - fan_range[0]) + fan_range[0]
        
        return crah_delta, chiller_frac, migration, power_mgmt, fan_mult
    
    def _get_observation(
        self,
        state: Dict[str, np.ndarray],
        metrics: Optional[Dict[str, float]] = None
    ) -> np.ndarray:
        """
        Construct observation vector from state and metrics.
        
        When use_forecaster=True, appends a 128-dim embedding from the TemporalGNN
        (GRU last hidden state over the last 12 graph snapshots). This gives the
        PPO agent genuine 30-minute thermal look-ahead. Requires retraining the
        PPO agent with the expanded observation space.
        
        Args:
            state: Server state dictionary.
            metrics: Current metrics (None on initial reset).
            
        Returns:
            Observation vector [obs_dim].
        """
        import torch
        
        # Node features
        if self.use_gnn_encoder and self.gnn_encoder is not None:
            # GNN compression
            graph = self.graph_constructor.state_to_graph(state)
            with torch.no_grad():
                device = next(self.gnn_encoder.parameters()).device
                graph = graph.to(device)
                encoded = self.gnn_encoder(
                    graph.x, graph.edge_index, graph.edge_attr
                ).cpu().numpy().flatten()
        else:
            # Flatten raw features
            features = np.stack([
                state['cpu_util'],
                state['memory_util'],
                state['inlet_temp'] / 100.0,
                state['outlet_temp'] / 100.0,
                state['power'],
                state['fan_speed'],
                state['workload_type'],
                state['rack_position']
            ], axis=1)
            encoded = features.flatten()
        
        # Global metrics
        if metrics is not None:
            hour = metrics.get('hour', 0.0)
            global_feats = np.array([
                metrics.get('pue', 1.5) / 3.0,
                metrics.get('wue', 1.0) / 5.0,
                metrics.get('total_power_kw', 10.0) / 50.0,
                metrics.get('outside_temp_c', 25.0) / 50.0,
                np.sin(2 * np.pi * hour / 24),
                np.cos(2 * np.pi * hour / 24)
            ], dtype=np.float32)
        else:
            global_feats = np.zeros(6, dtype=np.float32)
        
        # Forecaster embedding (optional)
        forecast_embed = np.zeros(0, dtype=np.float32)
        if self.use_forecaster and self.forecaster is not None:
            # Update sliding window with current graph snapshot
            current_graph = self.graph_constructor.state_to_graph(state)
            self._graph_history.append(current_graph)
            # Keep only the last window_size snapshots
            if len(self._graph_history) > self._window_size:
                self._graph_history.pop(0)
            
            # Only run forecaster when we have a full window
            if len(self._graph_history) == self._window_size:
                with torch.no_grad():
                    # Forward through spatial encoder + GRU, extract last hidden state
                    device = next(self.forecaster.parameters()).device
                    spatial_embeddings = []
                    for g in self._graph_history:
                        g = g.to(device)
                        embed = self.forecaster.encode_graph(
                            g.x, g.edge_index, g.edge_attr
                        )
                        spatial_embeddings.append(embed)
                    sequence = torch.stack(spatial_embeddings).unsqueeze(0)  # [1, T, D]
                    gru_out, _ = self.forecaster.gru(sequence)               # [1, T, H]
                    forecast_embed = gru_out[0, -1, :].cpu().numpy()         # [gru_hidden]
            else:
                # Not enough history yet — zero-pad
                forecast_embed = np.zeros(self._gru_hidden, dtype=np.float32)
        
        # Concatenate: encoded state + global features + previous action [+ forecast]
        obs = np.concatenate([
            encoded.astype(np.float32),
            global_feats,
            self.previous_action,
            forecast_embed
        ])
        
        return obs.astype(np.float32)
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        """
        Reset environment to start a new 24-hour episode.
        
        Args:
            seed: Random seed for reproducible resets.
            options: Additional options (e.g., 'pattern' for workload type).
            
        Returns:
            Tuple of (observation, info_dict).
        """
        super().reset(seed=seed)
        
        # Select workload pattern
        if options and 'pattern' in options:
            pattern = options['pattern']
        else:
            pattern = np.random.choice(self.workload_patterns)
        
        # Reset simulator
        state = self.simulator.reset(pattern=pattern)
        
        # Reset tracking
        self.current_step = 0
        self.previous_action = np.zeros(5, dtype=np.float32)
        self.episode_metrics = []
        self._graph_history = []  # Clear forecaster sliding window
        
        # Compute baseline (no optimization) for this episode
        self.baseline_power = self._estimate_baseline_power(state)
        
        # Construct observation
        obs = self._get_observation(state)
        
        info = {
            'pattern': pattern,
            'baseline_power': self.baseline_power,
            'num_servers': self.num_servers
        }
        
        return obs, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one timestep (5 minutes) with the given action.
        
        Args:
            action: Normalized action vector [5] in [-1, 1].
            
        Returns:
            Tuple of (observation, reward, terminated, truncated, info).
        """
        self.current_step += 1
        
        # Scale actions to physical ranges
        crah_delta, chiller_frac, migration, power_mgmt, fan_mult = \
            self._scale_action(action)
        
        # Step the simulator
        state, metrics = self.simulator.step(
            crah_delta=crah_delta,
            chiller_frac=chiller_frac,
            migration_intensity=migration,
            power_management=power_mgmt,
            fan_multiplier=fan_mult
        )
        
        # Calculate reward
        reward = self._compute_reward(metrics, action)
        
        # Store metrics for episode summary
        self.episode_metrics.append(metrics)
        
        # Episode termination
        terminated = False
        truncated = self.current_step >= self.steps_per_episode
        
        # Critical safety violation → early termination with large penalty
        if metrics['thermal_violations'] > self.num_servers * 0.5:
            terminated = True
            reward -= 50.0
            logger.warning(
                f"⚠️ Critical thermal violation! "
                f"{metrics['thermal_violations']} servers over {self.max_safe_temp}°C"
            )
        
        # Update previous action
        self.previous_action = action.astype(np.float32)
        
        # Construct observation
        obs = self._get_observation(state, metrics)
        
        # Info dict
        info = {
            **metrics,
            'actions': {
                'crah_delta': crah_delta,
                'chiller_frac': chiller_frac,
                'migration': migration,
                'power_mgmt': power_mgmt,
                'fan_mult': fan_mult
            },
            'reward_components': self._get_reward_components(metrics, action),
            'step': self.current_step,
            'energy_savings_pct': max(0, (self.baseline_power - metrics['total_power_kw']) /
                                      max(self.baseline_power, 1e-8) * 100)
        }
        
        return obs, reward, terminated, truncated, info
    
    def _compute_reward(
        self,
        metrics: Dict[str, float],
        action: np.ndarray
    ) -> float:
        """
        Compute multi-objective reward signal.
        
        Reward = -α·P_normalized - β·thermal_penalty - γ·action_smoothness
                 + δ·renewable_bonus - ε·water_penalty
        
        Args:
            metrics: Current timestep metrics.
            action: Current action vector.
            
        Returns:
            Scalar reward value.
        """
        # Normalize power to [0, 1] range (relative to max possible)
        max_power = (
            self.config['datacenter']['server_max_power'] * self.num_servers +
            self.config['datacenter']['cooling_max_power']
        )
        power_normalized = metrics['total_power_kw'] / max_power
        
        # Energy penalty
        energy_penalty = self.alpha * power_normalized
        
        # Thermal safety penalty (exponential for hard constraint)
        temp_violation = max(0, metrics['max_temp_c'] - self.max_safe_temp)
        thermal_penalty = self.beta * (temp_violation ** 2)
        
        # Soft warning penalty
        warning_temp = self.config['datacenter']['warning_temp']
        soft_warning = max(0, metrics['max_temp_c'] - warning_temp)
        thermal_penalty += 0.5 * soft_warning
        
        # Action smoothness penalty
        action_diff = np.linalg.norm(action - self.previous_action)
        smoothness_penalty = self.gamma * action_diff
        
        # Renewable utilization bonus
        renewable_bonus = self.delta * metrics['renewable_fraction']
        
        # Water usage penalty (normalized)
        wue_normalized = metrics['wue'] / 5.0  # Normalize WUE
        water_penalty = self.epsilon * wue_normalized
        
        # Total reward
        reward = (
            - energy_penalty
            - thermal_penalty
            - smoothness_penalty
            + renewable_bonus
            - water_penalty
        )
        
        # Scale reward for stable training
        return float(reward * 10.0)
    
    def _get_reward_components(
        self,
        metrics: Dict[str, float],
        action: np.ndarray
    ) -> Dict[str, float]:
        """Get breakdown of reward components for debugging."""
        max_power = (
            self.config['datacenter']['server_max_power'] * self.num_servers +
            self.config['datacenter']['cooling_max_power']
        )
        
        return {
            'energy': -self.alpha * metrics['total_power_kw'] / max_power,
            'thermal': -self.beta * max(0, metrics['max_temp_c'] - self.max_safe_temp) ** 2,
            'smoothness': -self.gamma * np.linalg.norm(action - self.previous_action),
            'renewable': self.delta * metrics['renewable_fraction'],
            'water': -self.epsilon * metrics['wue'] / 5.0
        }
    
    def _estimate_baseline_power(self, initial_state: Dict[str, np.ndarray]) -> float:
        """
        Estimate baseline power consumption (no optimization).
        
        Simple heuristic: idle power + average load * (max - idle).
        """
        avg_util = np.mean(initial_state['cpu_util'])
        it_power = self.num_servers * (
            self.config['datacenter']['server_idle_power'] +
            (self.config['datacenter']['server_max_power'] -
             self.config['datacenter']['server_idle_power']) * avg_util ** 1.4
        )
        cooling_power = self.config['datacenter']['cooling_base_power'] + \
                        (self.config['datacenter']['cooling_max_power'] -
                         self.config['datacenter']['cooling_base_power']) * 0.6
        
        return it_power + cooling_power
    
    def get_episode_summary(self) -> Dict[str, float]:
        """
        Compute summary statistics for the completed episode.
        
        Returns:
            Dictionary with episode-level metrics.
        """
        if not self.episode_metrics:
            return {}
        
        powers = [m['total_power_kw'] for m in self.episode_metrics]
        pues = [m['pue'] for m in self.episode_metrics]
        wues = [m['wue'] for m in self.episode_metrics]
        carbons = [m['carbon_kg'] for m in self.episode_metrics]
        max_temps = [m['max_temp_c'] for m in self.episode_metrics]
        violations = sum(m['thermal_violations'] for m in self.episode_metrics)
        
        return {
            'avg_power_kw': np.mean(powers),
            'total_energy_kwh': np.sum(powers) * self.timestep_minutes / 60,
            'avg_pue': np.mean(pues),
            'avg_wue': np.mean(wues),
            'total_carbon_kg': np.sum(carbons) * self.timestep_minutes / 60,
            'max_temperature_c': np.max(max_temps),
            'avg_max_temp_c': np.mean(max_temps),
            'total_thermal_violations': violations,
            'baseline_power_kw': self.baseline_power or 0,
            'energy_savings_pct': max(
                0, (self.baseline_power - np.mean(powers)) /
                max(self.baseline_power, 1e-8) * 100
            ) if self.baseline_power else 0,
            'num_steps': len(self.episode_metrics)
        }


# ============================================================================
# Baseline Policies for Comparison
# ============================================================================

class RuleBasedPolicy:
    """
    Rule-based cooling controller using threshold-triggered PID logic.
    
    Simple heuristic:
        - If max temp > 75°C: increase cooling aggressively
        - If max temp < 60°C: reduce cooling to save energy
        - Otherwise: maintain moderate cooling
    
    This represents a typical manual datacenter cooling strategy.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.warning_temp = config['datacenter']['warning_temp']
        self.target_temp = 65.0
        self.name = "Rule-Based PID"
    
    def predict(self, obs: np.ndarray, **kwargs) -> Tuple[np.ndarray, None]:
        """Generate action based on temperature rules."""
        # Extract approximate max temperature from observation
        # (node features are in the first part of the observation)
        node_features = obs[:256] if len(obs) > 256 else obs[:len(obs) - 11]
        
        # Estimate max temperature (index 2 in each 8-feature block = inlet_temp)
        if len(node_features) >= 8:
            temps = node_features[2::8]  # Every 8th starting from index 2
            max_temp = np.max(temps) * 100  # De-normalize
        else:
            max_temp = 65.0
        
        if max_temp > self.warning_temp:
            # Aggressive cooling
            action = np.array([-0.8, 0.8, 0.3, 0.2, 0.6], dtype=np.float32)
        elif max_temp > self.target_temp:
            # Moderate cooling
            action = np.array([-0.3, 0.4, 0.1, 0.1, 0.3], dtype=np.float32)
        elif max_temp < 55.0:
            # Reduce cooling (save energy)
            action = np.array([0.3, -0.3, 0.0, 0.0, -0.2], dtype=np.float32)
        else:
            # Maintain
            action = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        
        return action, None


class RandomPolicy:
    """
    Random policy baseline — uniform random actions.
    
    Serves as a lower bound for RL performance comparison.
    """
    
    def __init__(self):
        self.name = "Random"
    
    def predict(self, obs: np.ndarray, **kwargs) -> Tuple[np.ndarray, None]:
        """Generate random action."""
        action = np.random.uniform(-1.0, 1.0, size=5).astype(np.float32)
        return action, None


class StaticPolicy:
    """
    Static workload scheduling — fixed cooling, no optimization.

    Sends a zero-vector action every step. Due to the linear action scaling
    in DatacenterEnv._scale_action(), this maps to physical values of:

        action[0]=0.0  → crah_delta   = 0.0°C   (no setpoint change)
        action[1]=0.0  → chiller_frac = 0.6      (60% chiller power)
        action[2]=0.0  → migration    = 0.5      (moderate migration)
        action[3]=0.0  → power_mgmt   = 0.5      (moderate power mgmt)
        action[4]=0.0  → fan_mult     = 1.25     (above-baseline fan speed)

    chiller_frac=0.6 produces:
        cooling_power = 20 + (100-20) × 0.6 = 68 kW

    This is 3.4× above cooling_base_power (20 kW). StaticPolicy is NOT
    a passive/zero-cooling baseline — it is a legitimate "set and forget"
    fixed midpoint operating schedule, matching real-world static DC ops.
    The PUE comparison against PPO is therefore a fair apples-to-apples
    comparison between fixed-setpoint operation and dynamic optimization.
    """

    def __init__(self):
        self.name = "Static (fixed midpoint setpoint — 68 kW cooling)"

    def predict(self, obs: np.ndarray, **kwargs) -> Tuple[np.ndarray, None]:
        """Return fixed zero action → chiller_frac=0.6, cooling=68kW (see class docstring)."""
        action = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return action, None


def evaluate_policy(
    env: DatacenterEnv,
    policy,
    num_episodes: int = 5,
    seed: int = 42
) -> Dict[str, float]:
    """
    Evaluate a policy over multiple episodes and return averaged metrics.
    
    Args:
        env: DatacenterEnv instance.
        policy: Policy object with predict(obs) method.
        num_episodes: Number of evaluation episodes.
        seed: Random seed.
        
    Returns:
        Dictionary with averaged performance metrics.
    """
    all_summaries = []
    
    for ep in range(num_episodes):
        obs, info = env.reset(seed=seed + ep)
        done = False
        total_reward = 0
        
        while not done:
            action, _ = policy.predict(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
        
        summary = env.get_episode_summary()
        summary['total_reward'] = total_reward
        all_summaries.append(summary)
    
    # Average across episodes
    avg_metrics = {}
    for key in all_summaries[0]:
        values = [s[key] for s in all_summaries]
        avg_metrics[key] = np.mean(values)
    
    return avg_metrics
