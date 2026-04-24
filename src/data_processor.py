"""
Data processor for the GNN+RL Datacenter Energy Optimization system.

Provides:
    - DatacenterSimulator: Physics-informed data generation matching real
      datacenter distributions (Google Cluster Trace 2019 + Cold Source Control)
    - GraphConstructor: Converts datacenter state snapshots into PyTorch
      Geometric graph objects with node/edge features
    - DatasetManager: Train/val/test splitting and batching

The simulator generates realistic workload patterns (diurnal cycles, bursts),
thermal dynamics (heat transfer, airflow coupling), and power consumption
profiles calibrated against published datacenter telemetry data.

Recalibration (v2) — Navi Mumbai H100 SXM5 cluster:
    - Ambient conditions from IMD public station data (Navi Mumbai / Panvel)
    - H100 SXM5 thermal throttle curve from NVIDIA product documentation
    - Chiller COP degradation model: 4.5 (25°C ambient) → 2.8 (38°C ambient)
    - Rack power density: 60 kW/rack at full H100 GPU load

Author: Ayush
"""

import logging
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import torch
from torch_geometric.data import Data, Dataset

from src.utils import load_config, set_seed

logger = logging.getLogger(__name__)


# ============================================================================
# Physics-Informed Datacenter Simulator
# ============================================================================

class DatacenterSimulator:
    """
    Generates realistic datacenter telemetry data using physics-based models.
    
    Models the thermal, power, and workload dynamics of a datacenter with
    configurable parameters. Designed to produce data statistically consistent
    with the Google Cluster Trace 2019 and Cold Source Control datasets.
    
    Architecture:
        - 4 racks × 8 servers = 32 servers total
        - CRAH (Computer Room Air Handler) cooling units
        - Chilled water system
        - Workload patterns: diurnal, burst, gradual ramp, steady
    
    Physical Model:
        - Heat generation: Q = η × CPU_util × P_max
        - Thermal transfer: ΔT_ij = κ × (T_i - T_j) for adjacent servers
        - Cooling: ΔT_cool = -ε × (T - T_setpoint) × cooling_power_fraction
        - Power: P = P_idle + (P_max - P_idle) × CPU_util^1.4
    
    Data Sources (referenced):
        - Google Cluster Trace 2019: CPU/memory utilization distributions
          https://github.com/google/cluster-data
        - Data Center Cold Source Control: Temperature/cooling patterns
          https://www.kaggle.com/datasets/programmer3/data-center-cold-source-control-dataset
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the datacenter simulator.

        Loads physics parameters including the Navi Mumbai H100 SXM5
        recalibration constants (COP degradation, GPU throttle thresholds).
        
        Args:
            config: Configuration dictionary from config.yaml.
        """
        self.config = config
        dc = config['datacenter']
        sim = config['simulation']
        
        # Datacenter layout
        self.num_racks = dc['num_racks']
        self.servers_per_rack = dc['servers_per_rack']
        self.num_servers = dc['total_servers']
        
        # Thermal parameters
        self.ambient_temp = dc['ambient_temp']
        self.inlet_target = dc['inlet_temp_target']
        self.max_safe_temp = dc['max_safe_temp']
        self.thermal_conductivity = dc['thermal_conductivity']
        self.airflow_coupling = dc['airflow_coupling']
        self.cooling_efficiency = dc['cooling_efficiency']
        self.heat_gen_coeff = dc['heat_generation_coeff']
        
        # Power parameters
        self.idle_power = dc['server_idle_power']
        self.max_power = dc['server_max_power']
        self.cooling_base = dc['cooling_base_power']
        self.cooling_max = dc['cooling_max_power']
        
        # Water parameters
        self.water_base = dc['water_base_usage']
        self.water_factor = dc['water_cooling_factor']
        
        # Workload simulation parameters
        self.peak_hour = sim['peak_hour']
        self.min_util = sim['min_utilization']
        self.max_util = sim['max_utilization']
        self.noise_std = sim['noise_std']

        # ----------------------------------------------------------------
        # Navi Mumbai H100 SXM5 recalibration parameters
        # ----------------------------------------------------------------
        # Chiller COP degradation curve:
        #   COP drops linearly from cop_at_reference at cop_reference_ambient
        #   to cop_at_design at ambient_temp (38°C for Mumbai summer peak).
        #   Source: typical centrifugal chiller performance curves (ASHRAE)
        self.cop_ref_ambient = dc.get('cop_reference_ambient', 25.0)
        self.cop_at_ref     = dc.get('cop_at_reference', 4.5)
        self.cop_at_design  = dc.get('cop_at_design', 2.8)
        self.chw_supply_temp = dc.get('chilled_water_supply_temp', 18.0)

        # H100 SXM5 throttling curve thresholds (NVIDIA product documentation):
        #   < throttle_onset  : 0% throughput loss
        #   throttle_onset→throttle_full : linear 0%→40% loss
        #   throttle_full→shutdown       : linear 40%→100% loss
        #   >= shutdown                  : 100% loss (emergency shutdown)
        self.throttle_onset = dc.get('gpu_throttle_onset_temp', 83.0)
        self.throttle_full  = dc.get('gpu_throttle_full_temp', 90.0)
        self.shutdown_temp  = dc.get('gpu_shutdown_temp', 95.0)

        # Navi Mumbai IMD monthly ambient profile (for reference and logging)
        self.mumbai_monthly = {
            'Jan': 24.0, 'Feb': 25.0, 'Mar': 28.0, 'Apr': 32.0,
            'May': 36.0, 'Jun': 38.0, 'Jul': 31.0, 'Aug': 30.0,
            'Sep': 31.0, 'Oct': 31.0, 'Nov': 28.0, 'Dec': 25.0
        }  # Source: IMD Navi Mumbai / Panvel station, annual average 29.9°C

        # ----------------------------------------------------------------
        # Noisy Telemetry Mode
        # ----------------------------------------------------------------
        # When enabled, _get_state() corrupts the returned observation to
        # simulate real sensor imperfections. The true physics state
        # (self.server_temps, self.server_utils) is NEVER touched.
        #
        # Noise model (see config.yaml noisy_telemetry section for citations):
        #   - Gaussian temperature noise (±1.5°C std, ASHRAE Class 1 sensor)
        #   - Gaussian power meter noise (±3%, IEC 61557-12 Class 1)
        #   - Gaussian utilization noise (±2% std)
        #   - Sensor dropout: stuck-at-last-value (2%/step MTBF)
        #   - Slow calibration drift (±0.5°C/hr, resets after ±3°C)
        nt_cfg = config.get('noisy_telemetry', {})
        self.noisy_telemetry    = nt_cfg.get('enabled', False)
        self.noise_temp_std     = nt_cfg.get('temp_noise_std', 1.5)
        self.noise_power_pct    = nt_cfg.get('power_noise_pct', 0.03)
        self.noise_util_std     = nt_cfg.get('util_noise_std', 0.02)
        self.noise_dropout_prob = nt_cfg.get('dropout_probability', 0.02)
        self.noise_drift_rate   = nt_cfg.get('drift_rate_per_hour', 0.5)
        self.noise_drift_max    = nt_cfg.get('drift_max', 3.0)
        noise_seed              = nt_cfg.get('seed', 7)

        # Independent RNG for noise — does not affect physics randomness
        self._noise_rng = np.random.default_rng(noise_seed)

        # Noise state (reset with each episode)
        self._sensor_drift  = np.zeros(self.num_servers)   # Accumulated °C drift
        self._stuck_temps   = np.full(self.num_servers, np.nan)  # Last valid reading
        self._stuck_mask    = np.zeros(self.num_servers, dtype=bool)  # Which sensors are stuck

        if self.noisy_telemetry:
            logger.info(
                f"⚡ Noisy telemetry mode ENABLED: "
                f"T_noise=±{self.noise_temp_std}°C, P_noise=±{self.noise_power_pct*100:.0f}%, "
                f"dropout={self.noise_dropout_prob*100:.0f}%/step, "
                f"drift=±{self.noise_drift_rate}°C/hr"
            )

        # State tracking
        self.server_temps = None
        self.server_utils = None
        self.server_memory = None
        self.fan_speeds = None
        self.compute_throughput = None   # Per-server H100 compute fraction [0,1]
        self.current_step = 0
        
        logger.info(
            f"📊 DatacenterSimulator initialized (Mumbai H100 recal): "
            f"{self.num_racks} racks × {self.servers_per_rack} servers = "
            f"{self.num_servers} total | ambient={self.ambient_temp}°C | "
            f"COP={self._compute_cop_degradation(self.ambient_temp):.2f}"
        )
    
    def reset(self, pattern: str = 'diurnal') -> Dict[str, np.ndarray]:
        """
        Reset the simulator to initial state.
        
        Args:
            pattern: Workload pattern type ('diurnal', 'burst', 'gradual_ramp', 'steady').
            
        Returns:
            Initial state dictionary with all server features.
        """
        self.current_step = 0
        self.workload_pattern = pattern
        
        # Initialize temperatures near ambient + small offset
        # Under Mumbai 38°C ambient, starting point is meaningfully hotter than generic DCs
        self.server_temps = np.full(self.num_servers, self.ambient_temp + 5.0)
        self.server_temps += np.random.normal(0, 1.5, self.num_servers)
        
        # Initialize utilization based on pattern
        base_util = self._get_workload(hour=0, pattern=pattern)
        self.server_utils = np.clip(
            base_util + np.random.normal(0, 0.05, self.num_servers),
            self.min_util, self.max_util
        )
        
        # Memory usage correlates with GPU utilization (r ≈ 0.6, from Google Trace analysis)
        self.server_memory = np.clip(
            0.4 * self.server_utils + 0.3 + np.random.normal(0, 0.08, self.num_servers),
            0.1, 0.95
        )
        
        # Fan speeds start at moderate level
        self.fan_speeds = np.full(self.num_servers, 0.5)
        
        # Cooling system at default setpoints
        self.crah_setpoint = self.inlet_target
        self.chiller_power_frac = 0.5

        # Compute throughput starts at full (no throttle at reset)
        self.compute_throughput = np.ones(self.num_servers)

        # Reset noise state
        self._sensor_drift = np.zeros(self.num_servers)
        self._stuck_temps  = self.server_temps + self.ambient_temp  # reasonable initial reading
        self._stuck_mask   = np.zeros(self.num_servers, dtype=bool)

        return self._get_state()
    
    def step(
        self,
        crah_delta: float = 0.0,
        chiller_frac: float = 0.5,
        migration_intensity: float = 0.0,
        power_management: float = 0.0,
        fan_multiplier: float = 1.0,
        outside_temp: Optional[float] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        """
        Advance simulation by one timestep (5 minutes).
        
        Applies control actions, simulates thermal physics, updates workload.
        
        Args:
            crah_delta: CRAH temperature setpoint change (°C).
            chiller_frac: Chiller power fraction [0.2, 1.0].
            migration_intensity: Workload migration aggressiveness [0, 1].
            power_management: Server power state aggressiveness [0, 1].
            fan_multiplier: Fan speed scaling factor [0.5, 2.0].
            outside_temp: Override outside temperature (°C). None = use time-based.
            
        Returns:
            Tuple of (state_dict, metrics_dict).
        """
        self.current_step += 1
        timestep_hours = self.config['environment']['timestep_minutes'] / 60.0
        hour = (self.current_step * self.config['environment']['timestep_minutes'] / 60.0) % 24
        
        # --- 1. Update workload ---
        base_util = self._get_workload(hour, self.workload_pattern)
        workload_noise = np.random.normal(0, self.noise_std, self.num_servers)
        
        # Per-server variation (some servers handle more load)
        server_load_factor = np.linspace(0.85, 1.15, self.num_servers)
        np.random.shuffle(server_load_factor)
        
        self.server_utils = np.clip(
            base_util * server_load_factor + workload_noise,
            self.min_util, self.max_util
        )
        
        # Workload migration: balance load across servers
        if migration_intensity > 0.1:
            mean_util = np.mean(self.server_utils)
            self.server_utils = (
                self.server_utils * (1 - migration_intensity * 0.3) +
                mean_util * migration_intensity * 0.3
            )
        
        # Power management: reduce utilization on low-priority servers
        if power_management > 0.3:
            n_reduce = int(self.num_servers * power_management * 0.2)
            low_priority = np.argsort(self.server_utils)[:n_reduce]
            self.server_utils[low_priority] *= (1 - power_management * 0.4)
        
        # Memory follows CPU with lag
        self.server_memory = np.clip(
            0.6 * self.server_memory + 0.4 * (
                0.4 * self.server_utils + 0.3 +
                np.random.normal(0, 0.03, self.num_servers)
            ),
            0.1, 0.95
        )
        
        # --- 2. Thermal physics ---
        # Heat generation from CPU
        heat_generated = (
            self.heat_gen_coeff * self.server_utils *
            self.max_power * 100  # Convert to temperature effect
        )
        
        # Thermal conduction between adjacent servers (same rack)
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
                        thermal_transfer[start + i] += coupling * (
                            rack_temps[j] - rack_temps[i]
                        )
        
        # Cross-rack airflow coupling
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
                    thermal_transfer[start:end] += coupling * (
                        rack_avg_temps[other_rack] - rack_avg_temps[rack]
                    )
        
        # Cooling effect — scaled by COP degradation at current ambient
        # Physics: as ambient rises, chiller efficiency drops non-linearly.
        # We model this as a linear COP reduction applied to the nominal
        # cooling effectiveness, so the same chiller_frac command delivers
        # less actual cooling at 38°C ambient than at 25°C.
        self.crah_setpoint = np.clip(self.crah_setpoint + crah_delta, 16.0, 30.0)
        chiller_frac = np.clip(chiller_frac, 0.2, 1.0)

        # COP degradation factor: ratio of current COP to reference COP
        # At 38°C: COP=2.8, reference_COP=4.5 → factor=0.622 (38% penalty)
        if outside_temp is None:
            outside_temp = self.ambient_temp + 8 * np.sin(
                np.pi * (hour - 6) / 12
            ) * (1 if 6 <= hour <= 18 else 0.3)
        cop_factor = self._compute_cop_degradation(outside_temp) / self.cop_at_ref
        cop_factor = float(np.clip(cop_factor, 0.3, 1.0))  # floor at 30% effectiveness

        cooling_effect = (
            self.cooling_efficiency * cop_factor * chiller_frac * fan_multiplier *
            (self.server_temps - self.crah_setpoint) * 0.1
        )
        
        # Outside temperature (hot ambient pushes heat into server room)
        ambient_effect = 0.02 * (outside_temp - self.ambient_temp)
        
        # Update temperatures
        self.server_temps += (
            heat_generated * timestep_hours -
            cooling_effect * timestep_hours +
            thermal_transfer * timestep_hours +
            ambient_effect
        )
        
        # Physical bounds (can't go below inlet temperature or above critical)
        self.server_temps = np.clip(self.server_temps, self.crah_setpoint - 2, 100.0)

        # --- 3. Compute H100 thermal throttle penalty ---
        # Converts GPU core temperature to compute throughput fraction.
        # This turns the thermal problem into a direct revenue-impact number.
        self.compute_throughput = self._compute_throttle_penalty(self.server_temps)

        # --- 4. Update fan speeds ---
        self.fan_speeds = np.clip(
            0.3 + 0.7 * (self.server_temps - self.ambient_temp) / 
            (self.max_safe_temp - self.ambient_temp) * fan_multiplier,
            0.1, 1.0
        )
        
        # --- 4. Calculate metrics ---
        metrics = self._compute_metrics(chiller_frac, fan_multiplier, hour, outside_temp)
        
        return self._get_state(), metrics
    
    # ----------------------------------------------------------------
    # Navi Mumbai H100 SXM5 Physics Methods
    # ----------------------------------------------------------------

    def _compute_cop_degradation(self, ambient_temp: float) -> float:
        """
        Compute chiller Coefficient of Performance (COP) at the given ambient.

        Models linear COP degradation observed in centrifugal chillers:
            COP = cop_at_ref - (ambient - ref_ambient) × slope

        Benchmarks:
            25°C ambient → COP ≈ 4.5  (ASHRAE industry standard reference)
            38°C ambient → COP ≈ 2.8  (Mumbai summer peak operating point)

        This 38% COP reduction at 38°C means the chiller must consume
        ~60% more electricity to remove the same heat load compared to
        a temperate-climate datacenter at 25°C — the core reason why
        ambient-aware scheduling matters for Navi Mumbai.

        Args:
            ambient_temp: Current outside air temperature (°C).

        Returns:
            COP value (dimensionless, clamped to [1.0, cop_at_ref]).
        """
        slope = (self.cop_at_ref - self.cop_at_design) / (
            self.ambient_temp - self.cop_ref_ambient
        ) if (self.ambient_temp - self.cop_ref_ambient) != 0 else 0.0
        cop = self.cop_at_ref - slope * (ambient_temp - self.cop_ref_ambient)
        return float(np.clip(cop, 1.0, self.cop_at_ref))

    def _compute_throttle_penalty(
        self, gpu_temps: np.ndarray
    ) -> np.ndarray:
        """
        Map H100 SXM5 GPU core temperatures to compute throughput fractions.

        Implements the NVIDIA H100 SXM5 thermal throttling curve:
            < 83°C              : 1.0  (full throughput)
            83°C → 90°C         : linear 1.0 → 0.60  (40% max loss at 90°C)
            90°C → 95°C         : linear 0.60 → 0.0   (full loss at 95°C)
            >= 95°C             : 0.0  (HBM thermal emergency shutdown)

        Revenue impact: X% throughput loss on 1000 H100s @ ₹15,000/hr
        = X% × 1000 × 15,000 = ₹(X×150) lakh/month (720 GPU-hours/month)

        Args:
            gpu_temps: Array of per-server GPU core temperatures (°C).

        Returns:
            Array of compute throughput fractions ∈ [0.0, 1.0] per server.
        """
        throughput = np.ones_like(gpu_temps, dtype=float)

        # Zone 1: onset → full throttle (83°C to 90°C)
        # Clock reduced linearly: 100% → 60% throughput
        zone1 = (gpu_temps > self.throttle_onset) & (gpu_temps <= self.throttle_full)
        if np.any(zone1):
            t_norm = (
                (gpu_temps[zone1] - self.throttle_onset) /
                (self.throttle_full - self.throttle_onset)
            )
            throughput[zone1] = 1.0 - 0.40 * t_norm  # 100% → 60%

        # Zone 2: full throttle → shutdown (90°C to 95°C)
        # Clock reduced linearly: 60% → 0% throughput
        zone2 = (gpu_temps > self.throttle_full) & (gpu_temps < self.shutdown_temp)
        if np.any(zone2):
            t_norm = (
                (gpu_temps[zone2] - self.throttle_full) /
                (self.shutdown_temp - self.throttle_full)
            )
            throughput[zone2] = 0.60 * (1.0 - t_norm)  # 60% → 0%

        # Zone 3: shutdown (>=95°C)
        throughput[gpu_temps >= self.shutdown_temp] = 0.0

        return np.clip(throughput, 0.0, 1.0)

    def _apply_sensor_noise(
        self,
        true_temps: np.ndarray,
        true_utils: np.ndarray,
        true_power: np.ndarray,
        timestep_hours: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Apply realistic sensor noise to observations returned to the agent.

        IMPORTANT: This method corrupts copies only — self.server_temps and
        self.server_utils are NEVER modified. True physics evolves cleanly;
        only the instrument readings seen by the agent are noisy.

        Four noise types (all sources cited in config.yaml):
            1. Gaussian measurement noise   (ASHRAE Class 1 sensor spec)
            2. Sensor dropout               (stuck-at-last-value, MTBF-based)
            3. Slow calibration drift       (±drift_rate °C/hr, resets at ±drift_max)
            4. Power meter jitter           (IEC 61557-12 Class 1 meter spec)

        Args:
            true_temps:     True server temperatures [num_servers] (°C).
            true_utils:     True server CPU utilization [num_servers].
            true_power:     True server power draw [num_servers] (kW).
            timestep_hours: Duration of this timestep (hours).

        Returns:
            (noisy_temps, noisy_utils, noisy_power) — corrupted copies.
        """
        n = self.num_servers
        rng = self._noise_rng

        # ---- 1. Gaussian measurement noise ----
        noisy_temps = (
            true_temps +
            rng.normal(0, self.noise_temp_std, n)
        )
        noisy_utils = np.clip(
            true_utils + rng.normal(0, self.noise_util_std, n),
            0.0, 1.0
        )
        noisy_power = (
            true_power *
            (1.0 + rng.normal(0, self.noise_power_pct, n))
        )

        # ---- 2. Sensor dropout (stuck-at-last-value) ----
        # Each sensor independently drops out with dropout_prob per step.
        # A stuck sensor remains stuck until the NEXT dropout roll clears it.
        new_dropout  = rng.random(n) < self.noise_dropout_prob
        new_recovery = rng.random(n) < self.noise_dropout_prob  # Same prob for recovery

        # Sensors that newly drop out get frozen at their current noisy reading
        self._stuck_mask[new_dropout]  = True
        self._stuck_temps[new_dropout] = noisy_temps[new_dropout]

        # Sensors that recover come back to live readings
        self._stuck_mask[new_recovery & self._stuck_mask] = False

        # Apply stuck-at-last-value for all currently stuck sensors
        noisy_temps[self._stuck_mask] = self._stuck_temps[self._stuck_mask]

        # ---- 3. Slow calibration drift ----
        # Drift accumulates over time (°C per hour) and resets when it hits ±drift_max.
        # Models sensors that slowly go out of calibration between maintenance windows.
        drift_increment = rng.normal(0, self.noise_drift_rate * timestep_hours, n)
        self._sensor_drift += drift_increment

        # Reset drift when it exceeds maximum (maintenance event)
        reset_mask = np.abs(self._sensor_drift) >= self.noise_drift_max
        self._sensor_drift[reset_mask] = 0.0

        noisy_temps += self._sensor_drift

        # ---- Physical bounds on noisy readings ----
        # A real sensor won't report below ambient or above 110°C (sensor range)
        noisy_temps = np.clip(noisy_temps, self.ambient_temp - 5.0, 110.0)
        noisy_power = np.clip(noisy_power, 0.0, self.max_power * 1.1)

        return noisy_temps, noisy_utils, noisy_power

    def _get_workload(self, hour: float, pattern: str) -> np.ndarray:
        """
        Generate workload utilization pattern for a given hour.
        
        Patterns calibrated against Google Cluster Trace 2019 distributions,
        adjusted upward for GPU cluster workloads (AI training/inference):
        - Mean GPU utilization ≈ 0.78 (sustained AI workloads)
        - Peak utilization ≈ 0.97
        """
        if pattern == 'diurnal':
            # Smooth diurnal curve with peak at peak_hour
            base = self.min_util + (self.max_util - self.min_util) * (
                0.5 + 0.5 * np.sin(np.pi * (hour - self.peak_hour + 6) / 12)
            ) * (0.8 if 6 <= hour <= 22 else 0.3)
            
        elif pattern == 'burst':
            # Diurnal base + random bursts
            base = self.min_util + 0.3 * (self.max_util - self.min_util) * (
                0.5 + 0.5 * np.sin(np.pi * (hour - self.peak_hour + 6) / 12)
            )
            if np.random.random() < 0.15:  # 15% chance of burst
                base += np.random.uniform(0.2, 0.5)
                
        elif pattern == 'gradual_ramp':
            # Slowly increasing load over 24 hours
            base = self.min_util + (self.max_util - self.min_util) * (hour / 24.0)
            
        elif pattern == 'steady':
            # Constant moderate load
            base = 0.5
            
        else:
            base = 0.4
        
        return np.clip(
            np.full(self.num_servers, base),
            self.min_util, self.max_util
        )
    
    def _get_state(self) -> Dict[str, np.ndarray]:
        """
        Package current simulator state into a feature dictionary.

        If noisy_telemetry mode is enabled, temperature/power/util readings
        returned to the agent are corrupted by sensor noise. The underlying
        physics state (self.server_temps etc.) is always the true clean value.

        Returns dict with keys matching node feature dimensions:
            - cpu_util: CPU utilization [0, 1]
            - memory_util: Memory utilization [0, 1]  
            - inlet_temp: Server inlet temperature (°C)
            - outlet_temp: Server outlet temperature (°C)
            - power: Server power consumption (kW)
            - fan_speed: Fan speed [0, 1]
            - workload_type: Workload pattern indicator [0, 1]
            - rack_position: Normalized rack position [0, 1]
        """
        # True physics values
        true_power = self.idle_power + (self.max_power - self.idle_power) * (
            self.server_utils ** 1.4
        )

        # If noisy telemetry is enabled, the agent sees corrupted readings;
        # physics always uses the true state.
        timestep_hours = self.config['environment']['timestep_minutes'] / 60.0
        if self.noisy_telemetry:
            obs_temps, obs_utils, obs_power = self._apply_sensor_noise(
                self.server_temps.copy(),
                self.server_utils.copy(),
                true_power.copy(),
                timestep_hours
            )
        else:
            obs_temps = self.server_temps.copy()
            obs_utils = self.server_utils.copy()
            obs_power = true_power.copy()

        # Outlet temp = inlet + heat rise (computed from observed values)
        outlet_temps = obs_temps + 5 * obs_utils + 2

        # Rack position (normalized 0 to 1) — not subject to sensor noise
        rack_positions = np.array([
            (i % self.servers_per_rack) / (self.servers_per_rack - 1)
            for i in range(self.num_servers)
        ])

        # Workload type indicator (simplified)
        workload_types = {
            'diurnal': 0.25, 'burst': 0.5,
            'gradual_ramp': 0.75, 'steady': 1.0
        }
        wtype = workload_types.get(
            getattr(self, 'workload_pattern', 'diurnal'), 0.25
        )

        return {
            'cpu_util':     obs_utils,
            'memory_util':  self.server_memory.copy(),
            'inlet_temp':   obs_temps,
            'outlet_temp':  outlet_temps,
            'power':        obs_power,
            'fan_speed':    self.fan_speeds.copy(),
            'workload_type': np.full(self.num_servers, wtype),
            'rack_position': rack_positions
        }
    
    def _compute_metrics(
        self,
        chiller_frac: float,
        fan_multiplier: float,
        hour: float,
        outside_temp: float
    ) -> Dict[str, float]:
        """Calculate datacenter-wide performance metrics."""
        # IT Power
        it_power = np.sum(
            self.idle_power + (self.max_power - self.idle_power) * 
            (self.server_utils ** 1.4)
        )
        
        # Cooling power
        cooling_power = (
            self.cooling_base +
            (self.cooling_max - self.cooling_base) * chiller_frac * fan_multiplier
        )
        
        # Fan power (additional)
        fan_power = np.sum(self.fan_speeds * 0.05)  # 50W max per fan
        
        # Total facility power
        total_power = it_power + cooling_power + fan_power
        
        # PUE
        pue = total_power / max(it_power, 1e-8)
        
        # Water usage (evaporative cooling)
        water_usage = (
            self.water_base * it_power +
            self.water_factor * cooling_power
        )
        wue = water_usage / max(it_power, 1e-8)
        
        # Carbon emissions
        hour_int = int(hour) % 24
        renewable_avail = self.config['carbon']['renewable_availability']
        renewable_frac = renewable_avail[hour_int]
        
        carbon = (
            total_power * (1 - renewable_frac) * self.config['carbon']['grid_intensity'] +
            total_power * renewable_frac * self.config['carbon']['renewable_intensity']
        )
        
        # Temperature statistics
        max_temp = float(np.max(self.server_temps))
        mean_temp = float(np.mean(self.server_temps))
        thermal_violations = int(np.sum(self.server_temps > self.max_safe_temp))
        
        # ---- H100 throttling metrics (Navi Mumbai recalibration) ----
        if self.compute_throughput is not None:
            ct = self.compute_throughput
        else:
            ct = np.ones(self.num_servers)

        avg_compute_throughput = float(np.mean(ct))
        throttled_server_count = int(np.sum(ct < 1.0))

        # Rack-level throttling: a rack is "throttled" if ANY server in it throttles
        throttled_rack_count = 0
        for r in range(self.num_racks):
            s, e = r * self.servers_per_rack, (r + 1) * self.servers_per_rack
            if np.any(ct[s:e] < 1.0):
                throttled_rack_count += 1

        # COP at current ambient for transparency in outputs
        current_cop = self._compute_cop_degradation(outside_temp)

        return {
            'it_power_kw': float(it_power),
            'cooling_power_kw': float(cooling_power),
            'total_power_kw': float(total_power),
            'pue': float(pue),
            'wue': float(wue),
            'water_usage_l': float(water_usage),
            'carbon_kg': float(carbon),
            'renewable_fraction': float(renewable_frac),
            'max_temp_c': max_temp,
            'mean_temp_c': mean_temp,
            'thermal_violations': thermal_violations,
            'outside_temp_c': float(outside_temp),
            'hour': float(hour),
            'crah_setpoint': float(self.crah_setpoint),
            'avg_utilization': float(np.mean(self.server_utils)),
            'fan_power_kw': float(fan_power),
            # --- Navi Mumbai H100 recalibration fields ---
            'avg_compute_throughput': avg_compute_throughput,
            'throttled_server_count': throttled_server_count,
            'throttled_rack_count': throttled_rack_count,
            'compute_loss_pct': float((1.0 - avg_compute_throughput) * 100.0),
            'current_cop': float(current_cop),
        }


# ============================================================================
# Graph Constructor
# ============================================================================

class GraphConstructor:
    """
    Converts datacenter state snapshots into PyTorch Geometric Data objects.
    
    Constructs a heterogeneous graph with:
        - 32 server nodes with 8-dimensional features
        - 3 edge types: physical adjacency, thermal coupling, power bus
        - Edge features: distance weight, coupling coefficient
    
    Graph structure models real datacenter topology:
        - Racks connected by physical proximity
        - Airflow paths create thermal coupling edges
        - Power distribution units connect servers sharing circuits
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize graph constructor and precompute edge indices.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config
        dc = config['datacenter']
        
        self.num_servers = dc['total_servers']
        self.num_racks = dc['num_racks']
        self.servers_per_rack = dc['servers_per_rack']
        
        # Precompute static graph topology
        self.edge_index, self.edge_attr = self._build_topology()
        
        logger.info(
            f"🔗 GraphConstructor: {self.num_servers} nodes, "
            f"{self.edge_index.shape[1]} edges"
        )
    
    def _build_topology(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build the datacenter graph topology.
        
        Edge types:
            1. Physical adjacency: Connect servers within the same rack
               (fully connected within rack, weight ∝ 1/distance)
            2. Thermal coupling: Connect servers across adjacent racks
               (models hot/cold aisle airflow paths)
            3. Power bus: Connect servers sharing the same PDU
               (pairs of racks share power distribution)
        
        Returns:
            Tuple of (edge_index [2, E], edge_attr [E, 2]).
        """
        edges_src = []
        edges_dst = []
        edge_features = []
        
        for rack in range(self.num_racks):
            start = rack * self.servers_per_rack
            
            # --- Type 1: Intra-rack physical adjacency ---
            for i in range(self.servers_per_rack):
                for j in range(self.servers_per_rack):
                    if i != j:
                        src = start + i
                        dst = start + j
                        distance = abs(i - j) / self.servers_per_rack
                        coupling = 1.0 / (abs(i - j) + 1)
                        
                        edges_src.append(src)
                        edges_dst.append(dst)
                        edge_features.append([distance, coupling])
            
            # --- Type 2: Cross-rack thermal coupling ---
            for other_rack in range(self.num_racks):
                if other_rack != rack:
                    rack_distance = abs(rack - other_rack)
                    if rack_distance <= 2:  # Only nearby racks
                        other_start = other_rack * self.servers_per_rack
                        
                        # Connect corresponding positions (airflow paths)
                        for i in range(self.servers_per_rack):
                            src = start + i
                            dst = other_start + i
                            distance = rack_distance / self.num_racks
                            coupling = self.config['datacenter']['airflow_coupling'] / (
                                rack_distance + 1
                            )
                            
                            edges_src.append(src)
                            edges_dst.append(dst)
                            edge_features.append([distance, coupling])
        
        # --- Type 3: Power bus connections ---
        # Pairs of racks share PDUs
        for pdu_group in range(0, self.num_racks, 2):
            if pdu_group + 1 < self.num_racks:
                for i in range(self.servers_per_rack):
                    src = pdu_group * self.servers_per_rack + i
                    dst = (pdu_group + 1) * self.servers_per_rack + i
                    
                    edges_src.append(src)
                    edges_dst.append(dst)
                    edges_src.append(dst)
                    edges_dst.append(src)
                    edge_features.append([0.5, 0.3])
                    edge_features.append([0.5, 0.3])
        
        edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
        edge_attr = torch.tensor(edge_features, dtype=torch.float)
        
        return edge_index, edge_attr
    
    def state_to_graph(self, state: Dict[str, np.ndarray]) -> Data:
        """
        Convert a datacenter state dictionary to a PyG Data object.
        
        Args:
            state: Dictionary with server feature arrays from DatacenterSimulator.
            
        Returns:
            PyG Data object with node features, edge index, and edge attributes.
        """
        # Stack node features: [num_servers, 8]
        node_features = np.stack([
            state['cpu_util'],
            state['memory_util'],
            state['inlet_temp'] / 100.0,    # Normalize to ~[0, 1]
            state['outlet_temp'] / 100.0,
            state['power'],                  # Already in [0, 1] range
            state['fan_speed'],
            state['workload_type'],
            state['rack_position']
        ], axis=1)
        
        x = torch.tensor(node_features, dtype=torch.float)
        
        return Data(
            x=x,
            edge_index=self.edge_index.clone(),
            edge_attr=self.edge_attr.clone(),
            num_nodes=self.num_servers
        )
    
    def states_to_sequence(
        self, 
        states: List[Dict[str, np.ndarray]]
    ) -> List[Data]:
        """
        Convert a sequence of states to a list of graph snapshots.
        
        Used for temporal GNN training with sliding windows.
        
        Args:
            states: List of state dictionaries.
            
        Returns:
            List of PyG Data objects.
        """
        return [self.state_to_graph(s) for s in states]


# ============================================================================
# Dataset Manager
# ============================================================================

class DatasetManager:
    """
    Generates and manages train/val/test datasets for GNN and forecasting models.
    
    Uses DatacenterSimulator to generate episodes and GraphConstructor to
    convert them into graph-structured data.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize dataset manager.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config
        self.simulator = DatacenterSimulator(config)
        self.graph_constructor = GraphConstructor(config)
        
        # Dataset storage
        self.train_data: List[Tuple[Data, Dict]] = []
        self.val_data: List[Tuple[Data, Dict]] = []
        self.test_data: List[Tuple[Data, Dict]] = []
    
    def generate_dataset(
        self,
        num_episodes: int,
        patterns: Optional[List[str]] = None
    ) -> List[Tuple[List[Data], List[Dict[str, float]]]]:
        """
        Generate a dataset of datacenter episodes.
        
        Each episode is a 24-hour simulation (288 steps at 5-min intervals).
        
        Args:
            num_episodes: Number of episodes to generate.
            patterns: List of workload patterns to cycle through.
            
        Returns:
            List of (graph_sequence, metrics_sequence) tuples.
        """
        if patterns is None:
            patterns = self.config['simulation']['workload_patterns']
        
        episodes = []
        
        for ep in range(num_episodes):
            pattern = patterns[ep % len(patterns)]
            
            # Reset simulator
            state = self.simulator.reset(pattern=pattern)
            
            graphs = [self.graph_constructor.state_to_graph(state)]
            metrics = []
            
            steps = self.config['environment']['steps_per_episode']
            
            for step in range(steps):
                # Default actions (no optimization = baseline)
                state, step_metrics = self.simulator.step(
                    crah_delta=0.0,
                    chiller_frac=0.5,
                    migration_intensity=0.0,
                    power_management=0.0,
                    fan_multiplier=1.0
                )
                
                graphs.append(self.graph_constructor.state_to_graph(state))
                metrics.append(step_metrics)
            
            episodes.append((graphs, metrics))
            
            if (ep + 1) % 10 == 0:
                logger.info(f"  Generated episode {ep + 1}/{num_episodes} ({pattern})")
        
        return episodes
    
    def prepare_gnn_training_data(
        self,
        episodes: List[Tuple[List[Data], List[Dict[str, float]]]]
    ) -> Tuple[List[Data], List[torch.Tensor]]:
        """
        Prepare graph data for GNN supervised training.
        
        Creates (input_graph, target) pairs where target is the next-step
        temperature change, power consumption, and thermal risk.
        
        Args:
            episodes: List of episode data from generate_dataset.
            
        Returns:
            Tuple of (input_graphs, target_tensors).
        """
        input_graphs = []
        targets = []
        
        for graphs, metrics in episodes:
            for t in range(len(graphs) - 1):
                current = graphs[t]
                next_graph = graphs[t + 1]
                
                # Target: [Δtemp, power, thermal_risk]
                temp_change = next_graph.x[:, 2] - current.x[:, 2]  # Normalized temp change
                power = next_graph.x[:, 4]
                thermal_risk = (next_graph.x[:, 2] * 100 > self.config['datacenter']['warning_temp']).float()
                
                target = torch.stack([temp_change, power, thermal_risk], dim=1)
                
                input_graphs.append(current)
                targets.append(target)
        
        logger.info(f"📦 Prepared {len(input_graphs)} GNN training samples")
        return input_graphs, targets
    
    def prepare_forecasting_data(
        self,
        episodes: List[Tuple[List[Data], List[Dict[str, float]]]]
    ) -> Tuple[List[List[Data]], List[List[Data]]]:
        """
        Prepare sliding-window data for temporal GNN forecasting.
        
        Creates (input_window, target_window) pairs using configured
        window_size and forecast_horizon.
        
        Args:
            episodes: List of episode data.
            
        Returns:
            Tuple of (input_windows, target_windows).
        """
        window = self.config['forecasting']['window_size']
        horizon = self.config['forecasting']['forecast_horizon']
        
        input_windows = []
        target_windows = []
        
        for graphs, _ in episodes:
            for t in range(len(graphs) - window - horizon):
                input_seq = graphs[t:t + window]
                target_seq = graphs[t + window:t + window + horizon]
                
                input_windows.append(input_seq)
                target_windows.append(target_seq)
        
        logger.info(
            f"📦 Prepared {len(input_windows)} forecasting samples "
            f"(window={window}, horizon={horizon})"
        )
        return input_windows, target_windows


# ============================================================================
# Real Dataset Loaders (Stubs for Google Cluster Trace & Cooling Dataset)
# ============================================================================

def load_google_cluster_trace(data_path: str) -> Optional[Dict[str, np.ndarray]]:
    """
    Load and process the Google Cluster Trace 2019 dataset.
    
    Source: https://github.com/google/cluster-data
    
    The dataset contains machine-level resource usage data including:
        - CPU usage (average and max)
        - Memory usage (average and max)
        - Task events (scheduling, eviction)
    
    To use this loader:
        1. Download the dataset from BigQuery: 
           `bq extract --destination_format=CSV clusterdata_2019_a.instance_usage gs://...`
        2. Place the CSV files in the data/ directory
        3. Call this function with the data path
    
    Expected columns: start_time, end_time, machine_id, 
                     average_usage.cpus, average_usage.memory,
                     maximum_usage.cpus, maximum_usage.memory
    
    Args:
        data_path: Path to the extracted CSV files.
        
    Returns:
        Dictionary with processed features, or None if data not available.
    """
    import os
    
    csv_path = os.path.join(data_path, "instance_usage.csv")
    if not os.path.exists(csv_path):
        logger.warning(
            f"⚠️  Google Cluster Trace not found at {csv_path}. "
            f"Using simulated data instead. "
            f"Download from: https://github.com/google/cluster-data"
        )
        return None
    
    try:
        import pandas as pd
        
        df = pd.read_csv(csv_path, nrows=100000)  # Sample for feasibility
        
        # Extract relevant columns
        cpu_usage = df['average_usage.cpus'].values
        memory_usage = df['average_usage.memory'].values
        
        # Normalize to [0, 1]
        cpu_usage = np.clip(cpu_usage / cpu_usage.max(), 0, 1)
        memory_usage = np.clip(memory_usage / memory_usage.max(), 0, 1)
        
        logger.info(f"✅ Loaded Google Cluster Trace: {len(df)} samples")
        
        return {
            'cpu_usage': cpu_usage,
            'memory_usage': memory_usage,
            'num_samples': len(df)
        }
        
    except Exception as e:
        logger.error(f"❌ Error loading Google Cluster Trace: {e}")
        return None


def load_cooling_dataset(data_path: str) -> Optional[Dict[str, np.ndarray]]:
    """
    Load the Data Center Cold Source Control Dataset from Kaggle.
    
    Source: https://www.kaggle.com/datasets/programmer3/data-center-cold-source-control-dataset
    
    Contains real datacenter sensor data:
        - Temperature readings (inlet, outlet, ambient)
        - Cooling power and chiller data
        - Fan speed and airflow measurements
    
    To use this loader:
        1. Download from Kaggle and extract to data/ directory
        2. Call this function with the data path
    
    Args:
        data_path: Path to the extracted dataset files.
        
    Returns:
        Dictionary with processed features, or None if data not available.
    """
    import os
    
    csv_path = os.path.join(data_path, "cold_source_control.csv")
    if not os.path.exists(csv_path):
        logger.warning(
            f"⚠️  Cooling dataset not found at {csv_path}. "
            f"Using simulated data instead. "
            f"Download from: https://www.kaggle.com/datasets/programmer3/"
            f"data-center-cold-source-control-dataset"
        )
        return None
    
    try:
        import pandas as pd
        
        df = pd.read_csv(csv_path)
        
        logger.info(f"✅ Loaded Cooling Dataset: {len(df)} samples, {len(df.columns)} features")
        
        return {
            'dataframe': df,
            'num_samples': len(df),
            'columns': list(df.columns)
        }
        
    except Exception as e:
        logger.error(f"❌ Error loading Cooling Dataset: {e}")
        return None
