"""
Utility functions for the GNN+RL Datacenter Energy Optimization system.

Provides:
    - Configuration loading and validation
    - Reproducibility (seed fixing)
    - Metric calculations (PUE, WUE, Carbon Emissions)
    - Logging and visualization helpers
    - Training curve plotting

Author: Ayush
"""

import os
import random
import logging
from typing import Dict, Any, Optional, Tuple, List

import yaml
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server environments


# ============================================================================
# Configuration Management
# ============================================================================

def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """
    Load and validate the YAML configuration file.
    
    Args:
        config_path: Path to the YAML configuration file.
        
    Returns:
        Dictionary containing all configuration parameters.
        
    Raises:
        FileNotFoundError: If config file doesn't exist.
        yaml.YAMLError: If config file is malformed.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}\n"
            f"Please ensure config.yaml exists in the project root."
        )
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Validate critical parameters
    assert config['datacenter']['total_servers'] == (
        config['datacenter']['num_racks'] * config['datacenter']['servers_per_rack']
    ), "total_servers must equal num_racks × servers_per_rack"
    
    assert config['datacenter']['max_safe_temp'] > config['datacenter']['ambient_temp'], \
        "max_safe_temp must be greater than ambient_temp"
    
    logging.info(f"✅ Configuration loaded from {config_path}")
    return config


def ensure_directories(config: Dict[str, Any]) -> None:
    """Create all required output directories if they don't exist."""
    paths = config.get('paths', {})
    for key, path in paths.items():
        if key.endswith('_dir'):
            os.makedirs(path, exist_ok=True)
            logging.debug(f"Directory ensured: {path}")
    
    # Also ensure models subdirectory
    models_dir = paths.get('models_dir', 'data/models/')
    os.makedirs(models_dir, exist_ok=True)


# ============================================================================
# Reproducibility
# ============================================================================

def set_seed(seed: int = 42) -> None:
    """
    Fix all random seeds for reproducible experiments.
    
    Sets seeds for: Python random, NumPy, PyTorch (CPU & CUDA).
    Also configures PyTorch for deterministic operations.
    
    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Deterministic algorithms (slight performance cost)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    logging.info(f"🎲 Random seed fixed to {seed}")


def get_device() -> torch.device:
    """Auto-detect the best available compute device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logging.info(f"🚀 Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        logging.info("💻 Using CPU")
    return device


# ============================================================================
# Datacenter Metrics
# ============================================================================

def calculate_pue(
    total_facility_power: float,
    it_equipment_power: float,
    epsilon: float = 1e-8
) -> float:
    """
    Calculate Power Usage Effectiveness (PUE).
    
    PUE = Total Facility Power / IT Equipment Power
    
    Ideal PUE = 1.0 (all power goes to IT).
    Industry average ≈ 1.58, best-in-class ≈ 1.1.
    
    Args:
        total_facility_power: Total power consumed by facility (IT + cooling + overhead).
        it_equipment_power: Power consumed by IT equipment only.
        epsilon: Small value to prevent division by zero.
        
    Returns:
        PUE value (≥ 1.0).
    """
    pue = total_facility_power / max(it_equipment_power, epsilon)
    return max(pue, 1.0)  # PUE cannot be less than 1.0


def calculate_wue(
    water_usage_liters: float,
    it_equipment_power: float,
    epsilon: float = 1e-8
) -> float:
    """
    Calculate Water Usage Effectiveness (WUE).
    
    WUE = Annual Water Usage (L) / IT Equipment Energy (kWh)
    
    Industry average ≈ 1.8 L/kWh, best-in-class ≈ 0.5 L/kWh.
    Critical metric for NEOM's net-zero water goals.
    
    Args:
        water_usage_liters: Water consumed for cooling (liters).
        it_equipment_power: IT equipment energy consumption (kWh).
        epsilon: Small value to prevent division by zero.
        
    Returns:
        WUE value (L/kWh).
    """
    return water_usage_liters / max(it_equipment_power, epsilon)


def calculate_carbon_emissions(
    power_kwh: float,
    renewable_fraction: float,
    grid_intensity: float = 0.5,
    renewable_intensity: float = 0.02
) -> float:
    """
    Estimate carbon emissions from power consumption.
    
    Args:
        power_kwh: Total power consumption in kWh.
        renewable_fraction: Fraction of power from renewable sources [0, 1].
        grid_intensity: Grid carbon intensity (kg CO₂/kWh).
        renewable_intensity: Renewable carbon intensity (kg CO₂/kWh).
        
    Returns:
        Estimated CO₂ emissions in kg.
    """
    grid_power = power_kwh * (1 - renewable_fraction)
    renewable_power = power_kwh * renewable_fraction
    
    return grid_power * grid_intensity + renewable_power * renewable_intensity


def calculate_energy_savings(
    baseline_power: float,
    optimized_power: float
) -> Tuple[float, float]:
    """
    Calculate energy savings percentage and absolute value.
    
    Args:
        baseline_power: Power consumption without optimization (kW).
        optimized_power: Power consumption with optimization (kW).
        
    Returns:
        Tuple of (savings_percentage, absolute_savings_kw).
    """
    if baseline_power <= 0:
        return 0.0, 0.0
    
    savings = baseline_power - optimized_power
    percentage = (savings / baseline_power) * 100
    
    return percentage, savings


# ============================================================================
# Logging Setup
# ============================================================================

def setup_logging(level: str = "INFO") -> logging.Logger:
    """
    Configure project-wide logging with formatted output.
    
    Args:
        level: Logging level string (DEBUG, INFO, WARNING, ERROR).
        
    Returns:
        Configured root logger.
    """
    log_format = (
        "%(asctime)s │ %(levelname)-8s │ %(name)-20s │ %(message)s"
    )
    date_format = "%Y-%m-%d %H:%M:%S"
    
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=log_format,
        datefmt=date_format,
        force=True
    )
    
    # Suppress noisy third-party loggers
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    logging.getLogger('PIL').setLevel(logging.WARNING)
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    
    logger = logging.getLogger("DatacenterOptimizer")
    logger.info("🏢 GNN+RL Datacenter Energy Optimizer initialized")
    
    return logger


# ============================================================================
# Visualization Helpers
# ============================================================================

def plot_training_curves(
    metrics: Dict[str, List[float]],
    title: str = "Training Progress",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 5)
) -> plt.Figure:
    """
    Plot training loss and metric curves.
    
    Args:
        metrics: Dictionary mapping metric names to lists of values.
        title: Plot title.
        save_path: If provided, saves the figure to this path.
        figsize: Figure dimensions.
        
    Returns:
        Matplotlib figure object.
    """
    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=figsize)
    
    if n_metrics == 1:
        axes = [axes]
    
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']
    
    for idx, (name, values) in enumerate(metrics.items()):
        ax = axes[idx]
        color = colors[idx % len(colors)]
        
        ax.plot(values, color=color, linewidth=2, alpha=0.9)
        ax.set_title(name, fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch', fontsize=10)
        ax.set_ylabel(name, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        logging.info(f"📊 Training curves saved to {save_path}")
    
    return fig


def plot_comparison_bars(
    policies: List[str],
    metrics: Dict[str, List[float]],
    title: str = "Policy Comparison",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot bar chart comparing different policies across metrics.
    
    Args:
        policies: List of policy names.
        metrics: Dict mapping metric names to lists of values (one per policy).
        title: Chart title.
        save_path: Optional save path.
        
    Returns:
        Matplotlib figure.
    """
    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 5))
    
    if n_metrics == 1:
        axes = [axes]
    
    colors = ['#e74c3c', '#95a5a6', '#f39c12', '#2ecc71']  # Red, Gray, Orange, Green
    
    for idx, (metric_name, values) in enumerate(metrics.items()):
        ax = axes[idx]
        bars = ax.bar(policies, values, color=colors[:len(policies)], alpha=0.85, 
                       edgecolor='white', linewidth=1.5)
        ax.set_title(metric_name, fontsize=12, fontweight='bold')
        ax.set_ylabel(metric_name, fontsize=10)
        ax.grid(True, alpha=0.2, axis='y')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


# ============================================================================
# Data Normalization
# ============================================================================

class FeatureNormalizer:
    """
    Min-Max feature normalizer with save/load capability.
    
    Normalizes features to [0, 1] range based on observed min/max values.
    Stores parameters for consistent normalization during inference.
    """
    
    def __init__(self):
        self.min_vals: Optional[np.ndarray] = None
        self.max_vals: Optional[np.ndarray] = None
        self.fitted = False
    
    def fit(self, data: np.ndarray) -> 'FeatureNormalizer':
        """Compute min/max from training data."""
        self.min_vals = data.min(axis=0)
        self.max_vals = data.max(axis=0)
        self.fitted = True
        return self
    
    def transform(self, data: np.ndarray) -> np.ndarray:
        """Normalize data using stored parameters."""
        if not self.fitted:
            raise RuntimeError("Normalizer must be fitted before transform.")
        
        range_vals = self.max_vals - self.min_vals
        range_vals[range_vals == 0] = 1.0  # Prevent division by zero
        
        return (data - self.min_vals) / range_vals
    
    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(data).transform(data)
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """Reverse normalization to original scale."""
        if not self.fitted:
            raise RuntimeError("Normalizer must be fitted before inverse_transform.")
        
        range_vals = self.max_vals - self.min_vals
        return data * range_vals + self.min_vals
    
    def save(self, path: str) -> None:
        """Save normalizer parameters to file."""
        np.savez(path, min_vals=self.min_vals, max_vals=self.max_vals)
    
    def load(self, path: str) -> 'FeatureNormalizer':
        """Load normalizer parameters from file."""
        data = np.load(path)
        self.min_vals = data['min_vals']
        self.max_vals = data['max_vals']
        self.fitted = True
        return self
