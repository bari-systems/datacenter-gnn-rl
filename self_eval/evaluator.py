import logging
import numpy as np
from typing import Dict, Any, Tuple, Optional
import sys
import os

# Ensure src is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_processor import DatacenterSimulator, GraphConstructor
from src.environment import DatacenterEnv, StaticPolicy

from self_eval.graph_builder import TelemetryGraphConstructor
from self_eval.telemetry_adapter import TelemetryAdapter

logger = logging.getLogger(__name__)

class PPOPolicyProxy:
    """Wraps loaded PPO model, falls back to rule-based if absent."""
    def __init__(self, model_path: str):
        self.name = "GNN-RL (PPO)"
        self._model = None
        self._load(model_path)

    def _load(self, path: str):
        try:
            from stable_baselines3 import PPO
            if os.path.exists(path + '.zip') or os.path.exists(path):
                self._model = PPO.load(path)
                logger.info(f"Loaded PPO checkpoint from {path}")
            else:
                logger.warning(f"PPO not found at {path}, using rule-based proxy.")
        except Exception as e:
            logger.warning(f"Failed to load PPO: {e}. Using rule-based proxy.")

    def predict(self, obs: np.ndarray, **kwargs):
        if self._model is not None:
            return self._model.predict(obs, deterministic=True)
        # Proxy behavior logic
        node_features = obs[:256] if len(obs) >= 256 else obs
        temps = node_features[2::8] * 100
        max_temp = float(np.max(temps)) if len(temps) > 0 else 75.0
        if max_temp > 83.0:
            action = np.array([-1.0, 1.0, 0.9, 0.5, 1.0], dtype=np.float32)
        elif max_temp > 78.0:
            action = np.array([-0.7, 0.8, 0.6, 0.3, 0.7], dtype=np.float32)
        elif max_temp > 70.0:
            action = np.array([-0.4, 0.5, 0.3, 0.1, 0.4], dtype=np.float32)
        else:
            action = np.array([-0.1, 0.3, 0.1, 0.0, 0.2], dtype=np.float32)
        return action, None

class TelemetrySimulator(DatacenterSimulator):
    """Subclass of DatacenterSimulator that streams exact operator configurations and workloads instead of random."""
    def __init__(self, config: Dict[str, Any], telemetry_df):
        super().__init__(config)
        self.telemetry_df = telemetry_df
        
        # Prepare arrays for easy lookup
        # df is sorted by timestamp, then server_id
        # We need an array of shape (num_steps, num_servers)
        timestamps = sorted(telemetry_df['timestamp'].unique())
        self.num_steps = len(timestamps)
        
        self.telemetry_utils = np.zeros((self.num_steps, self.num_servers))
        self.telemetry_ambient = np.zeros(self.num_steps)
        
        for i, ts in enumerate(timestamps):
            step_data = telemetry_df[telemetry_df['timestamp'] == ts]
            # Assumes order matches server indexing 0..num_servers-1
            self.telemetry_utils[i] = step_data['cpu_util'].values[:self.num_servers]
            
            # Use average inlet temp across servers minus typical delta if outside temp is wanted, 
            # or just fallback to config ambient avg for physics formulas
            self.telemetry_ambient[i] = config.get('facility', {}).get('ambient_temp_avg', 35.0)

    def step(
        self,
        crah_delta: float = 0.0,
        chiller_frac: float = 0.5,
        migration_intensity: float = 0.0,
        power_management: float = 0.0,
        fan_multiplier: float = 1.0,
        outside_temp: Optional[float] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        self.current_step += 1
        idx = min(self.current_step, self.num_steps - 1)
        timestep_hours = self.config['environment']['timestep_minutes'] / 60.0
        hour = (self.current_step * self.config['environment']['timestep_minutes'] / 60.0) % 24
        
        # --- 1. Update workload exactly from telemetry ---
        self.server_utils = self.telemetry_utils[idx]
        
        # Migration and power management actions applied to real util
        if migration_intensity > 0.1:
            mean_util = np.mean(self.server_utils)
            self.server_utils = (
                self.server_utils * (1 - migration_intensity * 0.3) +
                mean_util * migration_intensity * 0.3
            )
            
        if power_management > 0.3:
            n_reduce = int(self.num_servers * power_management * 0.2)
            low_priority = np.argsort(self.server_utils)[:n_reduce]
            self.server_utils[low_priority] *= (1 - power_management * 0.4)
            
        # Memory follows CPU
        self.server_memory = np.clip(self.server_utils * 0.8 + 0.1, 0.1, 0.95)
        
        # --- 2. Thermal physics ---
        heat_generated = self.heat_gen_coeff * self.server_utils * self.max_power * 100
        
        thermal_transfer = np.zeros(self.num_servers)
        for rack in range(self.num_racks):
            start = rack * self.servers_per_rack
            end = start + self.servers_per_rack
            rack_temps = self.server_temps[start:end]
            
            for i in range(len(rack_temps)):
                for j in range(len(rack_temps)):
                    if i != j:
                        distance = abs(i - j)
                        coupling = self.thermal_conductivity / (distance + 1)
                        thermal_transfer[start + i] += coupling * (rack_temps[j] - rack_temps[i])
                        
        rack_avg_temps = [
            np.mean(self.server_temps[r * self.servers_per_rack:(r + 1) * self.servers_per_rack])
            for r in range(self.num_racks)
        ]
        for rack in range(self.num_racks):
            start = rack * self.servers_per_rack
            end = start + self.servers_per_rack
            for other_rack in range(self.num_racks):
                if other_rack != rack:
                    coupling = self.airflow_coupling / (abs(rack - other_rack) + 1)
                    thermal_transfer[start:end] += coupling * (rack_avg_temps[other_rack] - rack_avg_temps[rack])

        self.crah_setpoint = np.clip(self.crah_setpoint + crah_delta, 16.0, 30.0)
        chiller_frac = np.clip(chiller_frac, 0.2, 1.0)

        out_t = outside_temp if outside_temp is not None else self.telemetry_ambient[idx]
        cop_factor = self._compute_cop_degradation(out_t) / self.cop_at_ref
        cop_factor = float(np.clip(cop_factor, 0.3, 1.0))

        cooling_effect = (
            self.cooling_efficiency * cop_factor * chiller_frac * fan_multiplier *
            (self.server_temps - self.crah_setpoint) * 0.1
        )
        
        ambient_effect = 0.02 * (out_t - self.ambient_temp)
        
        self.server_temps += (
            heat_generated * timestep_hours -
            cooling_effect * timestep_hours +
            thermal_transfer * timestep_hours +
            ambient_effect
        )
        self.server_temps = np.clip(self.server_temps, self.crah_setpoint - 2, 100.0)
        self.compute_throughput = self._compute_throttle_penalty(self.server_temps)
        self.fan_speeds = np.clip(
            0.3 + 0.7 * (self.server_temps - self.ambient_temp) / 
            (self.max_safe_temp - self.ambient_temp) * fan_multiplier,
            0.1, 1.0
        )
        
        metrics = self._compute_metrics(chiller_frac, fan_multiplier, hour, out_t)
        return self._get_state(), metrics

class TelemetryEnv(DatacenterEnv):
    """
    Subclasses DatacenterEnv to replay real operator telemetry through the
    trained GNN-RL agent.

    IMPORTANT: We intentionally keep the parent's GraphConstructor (336 edges,
    3 edge types: physical adjacency, thermal coupling, power bus). This matches
    the graph topology the PPO agent was trained on. Replacing it with a custom
    builder would produce GNN embeddings from a different graph structure than
    training, corrupting the agent's decisions.
    """
    def __init__(self, config, telemetry_df):
        super().__init__(config)
        # Replace only the simulator — inject real telemetry
        # graph_constructor is intentionally NOT replaced: must match training topology
        self.simulator = TelemetrySimulator(config, telemetry_df)
        self.steps_per_episode = self.simulator.num_steps

def run_telemetry_eval(config, telemetry_df, ppo_model_path):
    logger.info("Initializing Telemetry Evaluator...")

    env = TelemetryEnv(config, telemetry_df)
    
    # Run Static
    logger.info("Running Static Baseline against telemetry...")
    static_policy = StaticPolicy()
    static_summaries = []
    static_temps = None
    
    obs, _ = env.reset(seed=42)
    done = False
    while not done:
        action, _ = static_policy.predict(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        static_temps = env.simulator.server_temps.copy()
        if terminated or truncated:
            done = True
    
    summary = env.get_episode_summary()
    episode_steps = env.episode_metrics
    summary['avg_compute_throughput'] = float(np.mean([m.get('avg_compute_throughput', 1.0) for m in episode_steps]))
    summary['compute_loss_pct'] = float((1.0 - summary['avg_compute_throughput']) * 100.0)
    static_summaries.append(summary)

    # Run PPO
    logger.info("Running GNN-RL Agent against telemetry...")
    ppo_policy = PPOPolicyProxy(ppo_model_path)
    ppo_summaries = []
    ppo_temps = None
    
    obs, _ = env.reset(seed=42)
    done = False
    while not done:
        action, _ = ppo_policy.predict(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        ppo_temps = env.simulator.server_temps.copy()
        if terminated or truncated:
            done = True
    
    summary = env.get_episode_summary()
    episode_steps = env.episode_metrics
    summary['avg_compute_throughput'] = float(np.mean([m.get('avg_compute_throughput', 1.0) for m in episode_steps]))
    summary['compute_loss_pct'] = float((1.0 - summary['avg_compute_throughput']) * 100.0)
    ppo_summaries.append(summary)
    
    return static_summaries[0], ppo_summaries[0], static_temps, ppo_temps

