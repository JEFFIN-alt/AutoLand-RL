# AutoLand-RL

### Autonomous Spacecraft Landing with Deep Reinforcement Learning

AutoLand-RL is an experimental reinforcement learning project exploring autonomous spacecraft landing, precision control, and robustness across varying gravitational conditions.

The system uses Proximal Policy Optimization (PPO) to learn landing strategies inside Gymnasium's LunarLander-v3 physics simulator.

## Features

- Autonomous landing using PPO
- Precision-oriented reward shaping
- Gravity domain randomization
- Landing accuracy evaluation
- Performance benchmarking
- Recorded simulation demonstrations

## Technology Stack

Python · PyTorch · Gymnasium · Stable-Baselines3 · Box2D

## Experimental Results

### Precision Landing

| Metric | Standard PPO | Precision PPO |
|---|---:|---:|
| Successful landings | 90% | 96% |
| Precision landings | 33% | 89% |
| Average reward | 214.68 | 252.19 |
| Mean centre error | 1.905 | 0.428 |

Results from 100 evaluation episodes per model.

### Gravity Generalization

| Gravity | V2 Precision | V3 Precision |
|---|---:|---:|
| -5.0 | 41% | 59% |
| -10.0 | 90% | 93% |
| -11.5 | 92% | 89% |

Each gravity setting was tested across 100 episodes.

V3 received 500,000 additional training steps. Improvements cannot yet be attributed exclusively to gravity randomization.

## Getting Started

Tested on Ubuntu WSL2 with Python 3.12.

```bash
git clone https://github.com/JEFFIN-alt/AutoLand-RL.git
cd AutoLand-RL

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
python src/train.py
```

### Train the baseline

```bash
python src/train.py
```

### Evaluate the baseline

```bash
python src/evaluate.py
```

Evaluation requires the corresponding trained models. Pretrained models are not currently included in this repository.

## Project Structure

- `src/` — Training, evaluation, and environment wrappers
- `results/` — Experimental measurements
- `demos/` — Recorded simulation demonstrations
- `models/` — Local trained models, excluded from Git

## Research Limitations

- All experiments use simulated spacecraft dynamics.
- Results are preliminary.
- Equal-training-budget comparisons and additional validation are required.
- This project is not intended for real spacecraft deployment.

## Roadmap

- [x] PPO landing baseline
- [x] Precision reward shaping
- [x] Gravity generalization experiments
- [ ] Low-gravity failure diagnosis
- [ ] Improved gravity robustness
- [ ] Wind and turbulence experiments
- [ ] Engine failure recovery

## License

A license has not yet been selected.
