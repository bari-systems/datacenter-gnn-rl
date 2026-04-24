import argparse
import sys
import os
import logging
import yaml
import time

# Ensure src is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_config, setup_logging
from self_eval.telemetry_adapter import TelemetryAdapter
from self_eval.evaluator import run_telemetry_eval
from self_eval.report_generator import ReportGenerator

# Ensure no network requests comment is present as requested
# "This script makes no network requests. Your telemetry data never leaves your infrastructure."

def main():
    parser = argparse.ArgumentParser(description="Datacenter AI Self-Evaluation Framework")
    parser.add_argument('--telemetry', type=str, required=True, help="Path to your telemetry CSV file")
    parser.add_argument('--topology', type=str, required=True, help="Path to your topology_config.yaml")
    parser.add_argument('--tariff', type=float, default=8.0, help="Electricity tariff in rupees per kWh")
    args = parser.parse_args()

    # Minimal console logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
    logger = logging.getLogger("SelfEval")
    
    logger.info("======================================================================")
    logger.info("  Datacenter AI Self-Evaluation Framework started")
    logger.info("  This script makes no network requests. Your telemetry data never leaves your infrastructure.")
    logger.info("======================================================================")
    
    start_time = time.time()
    
    # Load primary app config for physics constants
    app_config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config.yaml')
    config = load_config(app_config_path)
    
    # 1. Adapt Telemetry
    adapter = TelemetryAdapter(args.telemetry, args.topology)
    telemetry_df = adapter.load_and_normalize()
    
    num_servers = len(telemetry_df['server_id'].unique())
    num_steps = len(telemetry_df['timestamp'].unique())
    hours = (num_steps * config['environment']['timestep_minutes']) / 60.0
    
    logger.info(f"Loaded telemetry: {num_servers} servers over {num_steps} steps ({hours:.1f} hours).")
    
    # 2. Evaluate Policy
    ppo_model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'models', 'rl_best')
    static_summary, ppo_summary, static_temps, ppo_temps = run_telemetry_eval(
        config, telemetry_df, ppo_model_path
    )
    
    # 3. Generate Report
    logger.info("Generating reports...")
    rg = ReportGenerator(output_dir='results')
    rg.generate_all(
        static_summary, ppo_summary, static_temps, ppo_temps, 
        args.tariff, num_servers, hours
    )
    
    elapsed = time.time() - start_time
    logger.info("======================================================================")
    logger.info(f"✅ Self-Evaluation Complete in {elapsed:.1f}s")
    logger.info("   Results are ready in the 'results/' directory.")
    logger.info("   Open 'results/self_eval_report.html' in your browser to view.")

if __name__ == "__main__":
    main()
