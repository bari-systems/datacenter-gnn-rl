# Data Directory

## Model Checkpoints (`data/models/`)

Pre-trained model weights are included in this repository:

| File | Size | Description |
|------|------|-------------|
| `gnn_best.pt` | ~578 KB | GATv2 thermal propagation model (best validation checkpoint) |
| `forecaster_best.pt` | ~757 KB | Temporal GNN forecaster (GATv2 + GRU, best checkpoint) |
| `rl_best.zip` | ~3.9 MB | PPO control agent (Stable-Baselines3 format) |

Load them via:
```python
from src.gnn_model import GNNModel
import torch
model = GNNModel(...)
model.load_state_dict(torch.load('data/models/gnn_best.pt'))
```

---

## Real-World Validation Data (`data/real_world/`)

The LBNL FDD Chiller Plant dataset (388 MB) is **not included** in this
repository due to file size limits. Download it separately:

**Source:** Lawrence Berkeley National Laboratory / U.S. Department of Energy
**DOI:** [10.6084/m9.figshare.22338244](https://doi.org/10.6084/m9.figshare.22338244)
**File needed:** `ChillerPlant.csv`

After downloading, place it at:
```
data/real_world/ChillerPlant.csv
```

Then run the COP validation:
```bash
python validate_cop_model.py
```

Output: `results/cop_validation_lbnl.png` and `results/cop_validation_report.md`
