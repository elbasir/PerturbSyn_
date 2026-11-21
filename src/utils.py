import os, json, random
import numpy as np, torch, torch.nn.functional as F


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def load_data(path):
    data = torch.load(path, weights_only=False)
    print(f"Loaded: {path}")
    return data


def load_manifest(path):
    with open(path, 'r') as f: return json.load(f)


def compute_class_weights(labels) -> torch.Tensor:
    """Class weights for CrossEntropyLoss: [weight_class_0, weight_class_1]."""
    labels = np.asarray(labels)
    n_pos = float((labels == 1).sum())
    n_neg = float((labels == 0).sum())
    if n_pos == 0:
        raise ValueError("No positive examples found.")
    return torch.tensor([1.0, n_neg / n_pos], dtype=torch.float32)


class EarlyStopping:
    def __init__(self, patience=15, min_delta=1e-4, mode='max'):
        self.patience = patience; self.min_delta = min_delta; self.mode = mode
        self.best_score = -float('inf') if mode == 'max' else float('inf')
        self.counter = 0; self.should_stop = False

    def step(self, score):
        improved = (score > self.best_score + self.min_delta) if self.mode == 'max' \
            else (score < self.best_score - self.min_delta)
        if improved:
            self.best_score = score; self.counter = 0; return True
        self.counter += 1
        if self.counter >= self.patience: self.should_stop = True
        return False


def save_checkpoint(path, model, optimizer, epoch, best_val_score, args, metric_name='val_r2'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch, 'best_val_score': best_val_score,
                'metric_name': metric_name, 'args': vars(args)}, path)


def load_checkpoint(path, model, optimizer=None, device='cpu'):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    if optimizer and 'optimizer_state_dict' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    return ckpt
