"""Paired rollouts and frozen State Discovery updates for World Machine on Toy1D."""

from copy import deepcopy

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from metrics import probe_r2, score


def load_last(best, path):
    """Restore the pre-reload weights, excluding temporary recall heads."""
    last = deepcopy(best)
    weights = torch.load(path, map_location="cpu", weights_only=True)
    for key in weights.keys() - last.state_dict().keys():
        if key.startswith(("_sensory_decoders.past", "_sensory_decoders.future")):
            del weights[key]
    last.load_state_dict(weights, strict=True)
    return last.eval()


@torch.no_grad()
def rollout(model, inputs, initial):
    states = torch.zeros_like(initial)
    logits = model.inference(states, inputs, total_size=states.size(1))
    states[:, 1:] = logits["state"][:, :-1]
    return states


@torch.no_grad()
def refine(model, inputs, states, steps=5):
    """Apply parallel REPLACE updates with the initial position held fixed."""
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    for _ in range(steps):
        out = model(state=states, sensory_data=inputs, sensory_masks=None)
        states = torch.cat((states[:, :1], out["state"][:, :-1]), dim=1)
    return states


def evaluate(best, last_path, val_loader, output, *, distill=False):
    """Export aligned rollouts and optionally score the RF-63 student on the final fifth."""
    data = val_loader.dataset
    if data._states is None:
        raise ValueError("Validation dataset has no stored state table")
    stored = data._states.detach().cpu()
    if len(stored) != len(data):
        raise ValueError("Stored table must cover the validation dataset")
    if distill and (len(data) < 10 or stored.shape[1] < 65):
        raise ValueError("Distillation and probing need at least 10 items and 65 time steps")
    device = next(best.parameters()).device
    models = {"best": best.eval(), "last": load_last(best, last_path)}

    def ordered(dataset):
        return DataLoader(
            dataset,
            batch_size=val_loader.batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=val_loader.collate_fn,
        )

    runs = {key: torch.empty(stored.shape, dtype=stored.dtype) for key in models}
    obs, truth = [], []
    offset = 0
    for batch in ordered(data):
        index = batch["index"].cpu().long()
        if not torch.equal(index, torch.arange(offset, offset + len(index))):
            raise ValueError("Validation items are out of table order")
        offset += len(index)
        inputs = batch["inputs"].to(device)
        initial = stored[index].to(device)
        for key, model in models.items():
            runs[key][index] = rollout(model, inputs, initial).cpu()
        if distill:
            obs.append(inputs["measurement"].cpu())
            truth.append(batch["targets"]["state_decoded"].cpu())
    np.savez(output, stored=stored.numpy(), best=runs["best"].numpy(), last=runs["last"].numpy())
    if not distill:
        return

    from student import fit_student

    split = len(data) - len(data) // 5
    student = fit_student(torch.cat(obs)[:split], stored[:split], device=device)
    predictions = {key: [] for key in models}
    raw = []
    with torch.no_grad():
        for batch in ordered(Subset(data, range(split, len(data)))):
            inputs = batch["inputs"].to(device)
            states = student.states(inputs["measurement"])
            raw.append(states.cpu())
            for key, model in models.items():
                predictions[key].append(refine(model, inputs, states).cpu())

    target = torch.cat(truth)[split:].numpy()
    reference = stored[split:].numpy()
    analysis = {"stored_r2": probe_r2(reference, target)}
    tcn = score(reference, torch.cat(raw).numpy(), target)
    for key in models:
        analysis[key] = {
            "rollout": score(reference, runs[key][split:].numpy(), target),
            "tcn": tcn,
            "tcn_sd5": score(reference, torch.cat(predictions[key]).numpy(), target),
        }
    return analysis
