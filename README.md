# Flow Matching for Sports Trajectory Generation

Conditional flow matching model that generates realistic multi-agent sports trajectories (basketball/soccer player movements). Given a starting formation and game context, the model learns to generate how all players move over time.

## Why Flow Matching?

Flow matching is a simpler, faster alternative to diffusion models for generative modeling. Instead of learning to reverse a noisy diffusion process, flow matching learns a **velocity field** that transports samples from a simple prior (Gaussian noise) to the data distribution along straight-line paths.

Key advantages over diffusion:
- **Simpler training objective** — just regress a velocity field (MSE loss)
- **Fewer sampling steps** — straight paths need fewer integration steps
- **More stable training** — no noise schedule tuning needed
- **Theoretically elegant** — optimal transport connections

## Project Overview

### Problem
Generate realistic multi-agent trajectories for basketball plays:
- **Input**: Initial player positions (5v5), play type / game context
- **Output**: Full trajectory sequences (T timesteps × 10 players × 2D positions)

### Architecture
```
Noise (Gaussian) ──→ [Velocity Network] ──→ Realistic Trajectories
                          ↑
                    Conditioning:
                    - Starting formation
                    - Play type
                    - Game context
```

The velocity network is a temporal transformer that processes all player positions jointly, respecting permutation symmetries within teams.

### Data
- **NBA SportVU** tracking data (player x,y positions at 25Hz)
- **NFL Big Data Bowl** (Kaggle) — player tracking data
- Preprocessed into fixed-length trajectory clips

## Project Structure

```
flow-match-trajectories/
├── README.md
├── requirements.txt
├── setup.py
├── configs/
│   └── default.yaml          # Training hyperparameters
├── data/
│   ├── download.py            # Data acquisition scripts
│   ├── preprocess.py          # Raw data → trajectory clips
│   └── dataset.py             # PyTorch Dataset / DataLoader
├── models/
│   ├── __init__.py
│   ├── flow_matching.py       # Core flow matching logic (OT-CFM)
│   ├── velocity_net.py        # Temporal transformer velocity field
│   └── components.py          # Attention blocks, positional encoding
├── training/
│   ├── train.py               # Training loop
│   ├── losses.py              # Flow matching loss (conditional)
│   └── scheduler.py           # LR scheduling
├── evaluation/
│   ├── metrics.py             # FID-like metrics for trajectories
│   ├── visualize.py           # Animated trajectory plots
│   └── compare.py             # Baseline comparisons
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_flow_matching_intro.ipynb
│   └── 03_results_analysis.ipynb
└── scripts/
    ├── train.sh
    └── generate.sh
```

## Quick Start

```bash
# Install dependencies
pip install -e .

# Download and preprocess data
python data/download.py
python data/preprocess.py

# Train the model
python training/train.py --config configs/default.yaml

# Generate trajectories
python scripts/generate.py --checkpoint checkpoints/best.pt --num_samples 16

# Visualize
python evaluation/visualize.py --samples outputs/generated.pt
```

## Key References

- [Flow Matching Guide and Code](https://arxiv.org/abs/2412.06264) — Official PyTorch tutorial
- [Conditional Flow Matching](https://github.com/ulrikisdahl/Conditional-Flow-Matching) — Simple implementation
- [SMGDiff](https://arxiv.org/abs/2312.07583) — Soccer motion generation with diffusion
- [JointDiff](https://arxiv.org/abs/2312.04582) — Multi-agent trajectory prediction for ball games
- [Optimal Transport CFM](https://arxiv.org/abs/2302.00482) — Lipman et al., foundational paper

## Hardware

Developed on:
- NVIDIA RTX 5070
- AMD Ryzen AI 9 HX 370
- 96 GB RAM

Training a full model takes ~2-4 hours on this hardware due to the low dimensionality of trajectory data.

## License

MIT
