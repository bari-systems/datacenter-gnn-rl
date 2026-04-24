# Model Weights

Pretrained model checkpoints are **not stored in this repository** (too large for git).

## Download

Download the pretrained weights from the [GitHub Releases](../../releases/latest) page:

| File | Description | Size |
|------|-------------|------|
| `gnn_best.pt` | GATv2 thermal propagation model | ~580 KB |
| `forecaster_best.pt` | Temporal GNN (GATv2 + GRU) forecaster | ~760 KB |
| `rl_best.zip` | PPO RL agent checkpoint (stable-baselines3) | ~4 MB |

## Place Downloaded Files Here

After downloading, place all three files in this directory:

```
data/models/
├── gnn_best.pt
├── forecaster_best.pt
└── rl_best.zip
```

Then run:

```bash
streamlit run app.py
```

## Train From Scratch

If you prefer to train your own models:

```bash
# Quick (~5 minutes, CPU)
python -c "from src.rl_agent import train_full_pipeline; train_full_pipeline(quick_mode=True)"

# Full training (~30–60 minutes)
python -c "from src.rl_agent import train_full_pipeline; train_full_pipeline()"
```
