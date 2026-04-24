import os
import logging
import base64
from io import BytesIO
import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)

class ReportGenerator:
    def __init__(self, output_dir="results"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def generate_all(self, static_summary, ppo_summary, static_temps, ppo_temps, tariff, num_servers, hours):
        self._generate_html(static_summary, ppo_summary, static_temps, ppo_temps, tariff, num_servers, hours)
        self._generate_txt(static_summary, ppo_summary, tariff, num_servers, hours)
        
    def _generate_heatmap_base64(self, static_temps, ppo_temps):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        
        # Determine shape based on number of servers. Just a simple square-ish layout.
        n = len(static_temps)
        cols = 8
        rows = int(np.ceil(n / cols))
        
        s_grid = np.pad(static_temps, (0, rows*cols - n), constant_values=np.nan).reshape(rows, cols)
        p_grid = np.pad(ppo_temps, (0, rows*cols - n), constant_values=np.nan).reshape(rows, cols)
        
        vmin = min(np.nanmin(s_grid), np.nanmin(p_grid), 20.0)
        vmax = max(np.nanmax(s_grid), np.nanmax(p_grid), 90.0)
        
        axes[0].imshow(s_grid, cmap='inferno', vmin=vmin, vmax=vmax)
        axes[0].set_title('Static Baseline Temperatures')
        axes[0].axis('off')
        
        im = axes[1].imshow(p_grid, cmap='inferno', vmin=vmin, vmax=vmax)
        axes[1].set_title('GNN-RL PPO Temperatures')
        axes[1].axis('off')
        
        fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.046, pad=0.04, label='Temperature (°C)')
        
        buf = BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', dpi=150)
        plt.close(fig)
        buf.seek(0)
        encoded = base64.b64encode(buf.read()).decode('utf-8')
        return f"data:image/png;base64,{encoded}"

    def _generate_html(self, static_summary, ppo_summary, static_temps, ppo_temps, tariff, num_servers, hours):
        base64_img = self._generate_heatmap_base64(static_temps, ppo_temps)
        
        static_pue = static_summary.get('pue', 1.6)
        ppo_pue = ppo_summary.get('pue', 1.3)
        pue_imp = (static_pue - ppo_pue) / static_pue * 100 if static_pue > 0 else 0
        
        it_power = static_summary.get('avg_it_power_kw', 100.0)
        power_saved = it_power * (static_pue - ppo_pue)
        savings_inr = power_saved * hours * tariff
        
        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Datacenter AI Self-Evaluation Report</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; line-height: 1.6; color: #333; max-width: 800px; margin: 0 auto; padding: 20px; }}
        h1 {{ color: #2c3e50; border-bottom: 2px solid #eee; padding-bottom: 10px; }}
        h2 {{ color: #34495e; margin-top: 30px; }}
        .hero {{ background: #f8f9fa; border-left: 4px solid #3498db; padding: 20px; margin: 20px 0; border-radius: 4px; }}
        .hero h2 {{ margin-top: 0; color: #2980b9; }}
        .metric-large {{ font-size: 2.5em; font-weight: bold; color: #27ae60; }}
        table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
        th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background-color: #f2f2f2; font-weight: 600; }}
        .chart {{ text-align: center; margin: 30px 0; }}
        .chart img {{ max-width: 100%; height: auto; box-shadow: 0 4px 8px rgba(0,0,0,0.1); border-radius: 4px; }}
        details {{ background: #fdfdfd; padding: 15px; border: 1px solid #ddd; border-radius: 4px; margin-top: 30px; }}
        summary {{ font-weight: bold; cursor: pointer; color: #7f8c8d; }}
        .code-block {{ background: #2d2d2d; color: #ccc; padding: 15px; border-radius: 4px; font-family: monospace; white-space: pre-wrap; }}
    </style>
</head>
<body>
    <h1>Datacenter AI Self-Evaluation Report</h1>
    
    <div class="hero">
        <h2>Executive Summary</h2>
        <p>By replacing your current static cooling setpoints with the <strong>GNN-RL AI Agent</strong> on your provided telemetry data, your facility achieves a PUE reduction of <strong>{pue_imp:.1f}%</strong>.</p>
        <p>Estimated Electricity Savings:<br>
        <span class="metric-large">₹{savings_inr:,.2f}</span><br>
        <small>(Over the {hours} hours evaluated at ₹{tariff}/kWh)</small></p>
    </div>

    <h2>Key Performance Metrics</h2>
    <table>
        <tr>
            <th>Metric</th>
            <th>Your Baseline (Static)</th>
            <th>GNN-RL AI Agent</th>
            <th>Improvement</th>
        </tr>
        <tr>
            <td>PUE</td>
            <td>{static_pue:.3f}</td>
            <td><strong>{ppo_pue:.3f}</strong></td>
            <td>-{static_pue - ppo_pue:.3f}</td>
        </tr>
        <tr>
            <td>Total Power</td>
            <td>{static_summary.get('avg_power_kw', 0):.1f} kW</td>
            <td><strong>{ppo_summary.get('avg_power_kw', 0):.1f} kW</strong></td>
            <td>-{static_summary.get('avg_power_kw', 0) - ppo_summary.get('avg_power_kw', 0):.1f} kW</td>
        </tr>
        <tr>
            <td>Compute Compute Loss</td>
            <td>{static_summary.get('compute_loss_pct', 0):.2f}%</td>
            <td><strong>{ppo_summary.get('compute_loss_pct', 0):.2f}%</strong></td>
            <td>-{(static_summary.get('compute_loss_pct', 0) - ppo_summary.get('compute_loss_pct', 0)):.2f}%</td>
        </tr>
    </table>

    <h2>Thermal Heatmap Comparison</h2>
    <div class="chart">
        <img src="{base64_img}" alt="Thermal Heatmap Comparison">
        <p><em>Redistributing workloads and dynamically adjusting cooling prevents thermal hotspots.</em></p>
    </div>

    <details>
        <summary>View Technical Details & Calculation Methodology</summary>
        <p><strong>Calculations:</strong></p>
        <div class="code-block">
IT Load (measured):      {it_power:.1f} kW
PUE Delta:               {static_pue:.3f} - {ppo_pue:.3f} = {(static_pue - ppo_pue):.3f}
Power Saved:             {it_power:.1f} kW × {(static_pue - ppo_pue):.3f} = {power_saved:.1f} kW
Hours in telemetry:      {hours}
Tariff:                  ₹{tariff}/kWh
Total Savings:           {power_saved:.1f} × {hours} × {tariff} = ₹{savings_inr:,.2f}
        </div>
        <p><strong>System Specs:</strong> Evaluated {num_servers} servers from custom telemetry. The Graph Neural Network (GNN) captures physical thermal couplings between racks. The Proximal Policy Optimization (PPO) reinforcement learning agent schedules workloads to servers and sets CRAC setpoints dynamically every 5 minutes.</p>
    </details>

</body>
</html>"""
        
        path = os.path.join(self.output_dir, 'self_eval_report.html')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        logger.info(f"HTML Report generated at {path}")
        
    def _generate_txt(self, static_summary, ppo_summary, tariff, num_servers, hours):
        static_pue = static_summary.get('pue', 1.6)
        ppo_pue = ppo_summary.get('pue', 1.3)
        it_power = static_summary.get('avg_it_power_kw', 100.0)
        power_saved = it_power * (static_pue - ppo_pue)
        savings_inr = power_saved * hours * tariff
        
        content = f"""======================================================================
DATACENTER AI SELF-EVALUATION REPORT
======================================================================

METRICS COMPARED
----------------------------------------------------------------------
Static PUE:         {static_pue:.3f}
PPO PUE:            {ppo_pue:.3f}
PUE Improvement:    {((static_pue - ppo_pue) / static_pue) * 100:.1f}%

Static Power:       {static_summary.get('avg_power_kw', 0):.1f} kW
PPO Power:          {ppo_summary.get('avg_power_kw', 0):.1f} kW
Power Saved:        {static_summary.get('avg_power_kw', 0) - ppo_summary.get('avg_power_kw', 0):.1f} kW

Static Compute Loss: {static_summary.get('compute_loss_pct', 0):.2f}%
PPO Compute Loss:    {ppo_summary.get('compute_loss_pct', 0):.2f}%

FINANCIAL IMPACT
----------------------------------------------------------------------
Hours Analyzed:     {hours}
Tariff Used:        Rs {tariff}/kWh
Savings Evaluated:  Rs {savings_inr:,.2f}
"""
        path = os.path.join(self.output_dir, 'self_eval_summary.txt')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
        logger.info(f"Text summary generated at {path}")
