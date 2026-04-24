import pandas as pd
import numpy as np
import yaml
import logging

logger = logging.getLogger(__name__)

class TelemetryAdapter:
    """
    Parses and normalizes operator telemetry data.
    Gracefully estimates missing columns using physical datacenter relationships.
    """
    def __init__(self, telemetry_path, topology_config_path):
        self.telemetry_path = telemetry_path
        with open(topology_config_path, 'r', encoding='utf-8') as f:
            self.topo_config = yaml.safe_load(f)
            
        self.mapping = self.topo_config['telemetry_mapping']
        
        # Hardware specs for estimation
        self.p_idle = 1.4  # fallback, better to extract from config but let's assume standard H100
        self.p_max = 5.6
        if 'racks' in self.topo_config:
            racks = self.topo_config['racks']
            gpu_tdp = racks.get('gpu_tdp_watts', 700)
            gpus = racks.get('gpu_per_server', 8)
            self.p_max = (gpu_tdp * gpus) / 1000.0  # kW
            self.p_idle = self.p_max * 0.25         # approximate 25% idle power
            
        self.ambient_avg = self.topo_config.get('facility', {}).get('ambient_temp_avg', 30.0)

    def load_and_normalize(self):
        """Loads CSV, applies mapping, interpolates, and outputs sorted internal format."""
        logger.info(f"Loading telemetry from {self.telemetry_path}")
        df = pd.read_csv(self.telemetry_path)
        
        # Standardize column names based on mapping
        rename_map = {}
        for internal_col, user_col in self.mapping.items():
            if user_col and user_col in df.columns:
                rename_map[user_col] = internal_col
                
        df = df.rename(columns=rename_map)
        
        # Check required columns
        required = ['timestamp_col', 'server_id_col', 'inlet_temp_col', 'power_draw_col']
        missing = [col for col in required if col not in df.columns]
        if missing:
            msg = (f"CRITICAL ERROR: Missing required columns in telemetry data. "
                   f"The following mapped columns were not found: {missing}. "
                   f"Please check your topology_config.yaml 'telemetry_mapping' and ensure your CSV has these columns.")
            raise ValueError(msg)
            
        # Parse timestamp
        df['timestamp'] = pd.to_datetime(df['timestamp_col'])
        df = df.sort_values(['timestamp', 'server_id_col']).reset_index(drop=True)
        
        # Graceful degradation - Estimates
        
        # Estimate CPU util if missing
        if 'cpu_util_col' not in df.columns or df['cpu_util_col'].isna().all():
            logger.warning("cpu_utilization missing or invalid. Estimating CPU util from power_draw using physics model.")
            # P = P_idle + (P_max - P_idle) * (cpu_util ** 1.4)
            # cpu_util = ((P - P_idle) / (P_max - P_idle)) ** (1/1.4)
            p_val = np.clip(df['power_draw_col'], self.p_idle, self.p_max)
            try:
                util = ((p_val - self.p_idle) / (self.p_max - self.p_idle)) ** (1.0/1.4)
                df['cpu_util_col'] = np.clip(util, 0.0, 1.0)
            except Exception as e:
                df['cpu_util_col'] = 0.5
        
        # Estimate Outlet Temp if missing
        if 'outlet_temp_col' not in df.columns or df['outlet_temp_col'].isna().all():
            logger.warning("outlet_temp missing. Estimating from inlet_temp and computed CPU util.")
            # typical delta = 5 * util + 2
            df['outlet_temp_col'] = df['inlet_temp_col'] + 5.0 * df['cpu_util_col'] + 2.0
            
        # Estimate Memory Util if missing
        if 'memory_util_col' not in df.columns or df['memory_util_col'].isna().all():
            logger.info("memory_util missing. Assuming correlation with CPU util.")
            df['memory_util_col'] = np.clip(df['cpu_util_col'] * 0.8 + 0.1, 0.0, 1.0)
            
        # Estimate Fan Speed if missing
        if 'fan_speed_col' not in df.columns or df['fan_speed_col'].isna().all():
            logger.info("fan_speed missing. Assuming default scaling.")
            df['fan_speed_col'] = np.clip(0.3 + 0.5 * df['cpu_util_col'], 0.1, 1.0)

        # Standardize for output
        clean_df = pd.DataFrame({
            'timestamp': df['timestamp'],
            'server_id': df['server_id_col'],
            'inlet_temp': df['inlet_temp_col'],
            'outlet_temp': df['outlet_temp_col'],
            'power': df['power_draw_col'],
            'cpu_util': df['cpu_util_col'],
            'memory_util': df['memory_util_col'],
            'fan_speed': df['fan_speed_col']
        })
        
        # Interpolate any remaining per-column NaNs resulting from dropouts
        clean_df = clean_df.sort_values(['server_id', 'timestamp'])
        for col in ['inlet_temp', 'outlet_temp', 'power', 'cpu_util', 'memory_util', 'fan_speed']:
            clean_df[col] = clean_df.groupby('server_id')[col].ffill().bfill()
        
        clean_df = clean_df.sort_values(['timestamp', 'server_id']).reset_index(drop=True)
        return clean_df
