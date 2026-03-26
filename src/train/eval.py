import math

import torch


def evaluate(model, dataset, batch_size: int, max_batches: int, device: torch.device, amp_dtype=None) -> dict:
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in dataset.iter_eval_batches(batch_size=batch_size, max_batches=max_batches, device=device):
            use_amp = device.type == "cuda" and amp_dtype is not None
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(batch.input_ids, batch.targets)
            losses.append(loss.item())
    mean_loss = sum(losses) / max(1, len(losses))
    return {
        "loss": mean_loss,
        "ppl": math.exp(mean_loss) if mean_loss < 20 else float("inf"),
        "num_batches": len(losses),
    }
