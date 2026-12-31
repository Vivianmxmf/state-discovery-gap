# Checkpoint Reload Explains Most of the Measured State Gap in Two State Discovery Reproductions

**Weijia Han** and **Lisha Qu** — University of Washington (equal contribution)<br>
NeurIPS 2026 Workshop on Foundation Models for Temporal Systems (FMTS)<br>
[Paper](https://arxiv.org/abs/2610.34891) · [OpenReview](https://openreview.net/forum?id=S2pDIvtYZa)

World Machine stores latent states during training and reconstructs them from zero at inference. The last training epoch updates the state table, but early stopping then reloads the best validation checkpoint. How much of the gap comes from that switch? In two Toy1D runs, keeping the table fixed and switching the rollout back to the final weights reduced the gap by **90–91%**.

## Quickstart

Run from the repository root with Python 3.10+. Both commands use the recorded metrics in [results.json](results.json) and require no extra packages.

```bash
python3 report.py
python3 report.py --table
```

The first command computes the reduction in pooled Wasserstein distance (W₁) across 8,000 validation items. The second shows the Table 1 comparisons on 1,600 items. Neither causal distillation nor five frozen State Discovery updates met the paper’s success criteria.

| Seed | Best checkpoint W₁ | Final checkpoint W₁ | Reduction |
| ---: | ---: | ---: | ---: |
| 42 | 0.03438 | 0.00313 | 90.90% |
| 7 | 0.03759 | 0.00361 | 90.39% |

## Analyze your own run

Save three arrays in `run.npz` with identical item order and shape `(items, time, features)`. Use `stored` for the validation table, `best` for the zero-start rollout after reload and `last` for the rollout with the final pre-reload weights.

```bash
python3 -m pip install numpy
python3 report.py --states run.npz
```

To export these arrays from [World Machine](https://github.com/H-IAAC/WorldMachine/tree/7627d648cafbd5bec13298892b3a1ef514bb8a01), add `torch.save(model.state_dict(), "last.pt")` immediately before the reload in `EarlyStopper.post_train`. After training, call the following in your Toy1D script with this repository on your Python path.

```python
from checkpoints import evaluate

evaluate(info["toy1d_model_trained"], "last.pt", dataloaders["val"], "run.npz")
```

The export uses PyTorch. To train the causal TCN and evaluate five frozen updates, install `scikit-learn` and pass `distill=True` to `evaluate`. The original checkpoints and raw states are excluded.

## Citation

```bibtex
@misc{han2026checkpoint,
  author        = {Han, Weijia and Qu, Lisha},
  title         = {Checkpoint Reload Explains Most of the Measured State Gap in Two State Discovery Reproductions},
  howpublished  = {{NeurIPS} 2026 Workshop on Foundation Models for Temporal Systems ({FMTS})},
  year          = {2026},
  doi           = {10.48550/arXiv.2610.34891},
  eprint        = {2610.34891},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2610.34891}
}
```
