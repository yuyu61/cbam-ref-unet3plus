import torch


class Metrics:
    """Accumulates batch-level TP/TN/FP/FN then computes epoch metrics."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.tp = self.tn = self.fp = self.fn = None

    @torch.no_grad()
    def update(self, pred: torch.Tensor, target: torch.Tensor):
        pred_bin = (pred >= self.threshold).float()
        target = target.float()
        tp = (pred_bin * target).sum()
        tn = ((1 - pred_bin) * (1 - target)).sum()
        fp = (pred_bin * (1 - target)).sum()
        fn = ((1 - pred_bin) * target).sum()
        if self.tp is None:
            self.tp, self.tn, self.fp, self.fn = tp, tn, fp, fn
        else:
            self.tp += tp
            self.tn += tn
            self.fp += fp
            self.fn += fn

    def compute(self) -> dict:
        # single GPU→CPU sync for the entire epoch
        tp, tn, fp, fn = self.tp.item(), self.tn.item(), self.fp.item(), self.fn.item()
        eps = 1e-8
        acc = (tp + tn) / (tp + tn + fp + fn + eps)
        se  = tp / (tp + fn + eps)
        pre = tp / (tp + fp + eps)
        f1  = 2 * pre * se / (pre + se + eps)
        dc  = 2 * tp / (2 * tp + fp + fn + eps)
        js  = tp / (tp + fp + fn + eps)
        return dict(ACC=acc, SE=se, PRE=pre, F1=f1, DC=dc, JS=js)
