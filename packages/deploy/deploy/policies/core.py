"""Loads the trained point-track model and runs one prediction (torch; pixi `vision` feature).

Models (policy.model.module): deploy.policies.vn_transformer:Policy (packages/policy/model.py, train.py) and
deploy.policies.models.aina:AinaPolicy (AINA's network, aina_fit.py), both on origin/imitation_learning_force.
Checkpoint formats: a bare state_dict (policy_*.pt), {"model": state_dict, "opt", ...} (train.py's last.pt) or
{"model": state_dict, "mean", "std"} (aina_fit.py). Normalisation: per-axis mean/std over all training points;
the model sees (x - mean) / std and its output is unnormalised. Taken from policy.model.stats (a stats.pt) if set,
else from the checkpoint if it has them, else none (raw metres).
"""
import importlib

import numpy as np
import torch

from deploy import config as cfg

DEFAULT_MODEL = "deploy.policies.vn_transformer:Policy"


def _load(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except Exception:  # noqa: BLE001  older checkpoints with pickled extras
        return torch.load(path, map_location=device, weights_only=False)


class PolicyCore:
    def __init__(self, model_conf, checkpoint, device=None):
        """model_conf: station.yaml policy.model. checkpoint: path (relative to packages/deploy/) or None
        (random weights: plumbing tests only)."""
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.k = int(model_conf.get("keypoints", 8))
        self.t_in, self.t_out = int(model_conf.get("t_in", 10)), int(model_conf.get("t_out", 30))
        module, cls = model_conf.get("module", DEFAULT_MODEL).split(":")
        kwargs = dict(model_conf.get("kwargs") or {})
        self.model = getattr(importlib.import_module(module), cls)(
            n_hand=self.k, t_in=self.t_in, t_out=self.t_out, n_obj_points=int(model_conf.get("n_obj_points", 500)),
            **kwargs)
        self.checkpoint, embedded = None, None
        if checkpoint:
            path = cfg.resolve(checkpoint)
            sd = _load(path, self.device)
            if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
                if "mean" in sd and "std" in sd:
                    embedded = sd
                sd = sd["model"]
            self.model.check_state_dict(sd)
            self.model.load_state_dict(sd, strict=True)
            self.checkpoint = str(path)
        self.model.to(self.device).eval()
        self.forward = getattr(self.model, "predict_points", self.model)
        st = _load(cfg.resolve(model_conf["stats"]), "cpu") if model_conf.get("stats") else embedded
        self.mean = self.std = None
        if st is not None:
            self.mean = torch.as_tensor(st["mean"], dtype=torch.float32, device=self.device).reshape(3)
            self.std = torch.as_tensor(st["std"], dtype=torch.float32, device=self.device).reshape(3)
        self.normalised = self.mean is not None
        # warm up now: the first CUDA call takes ~0.5 s, which made policy_node's first tick fault on stale
        # observations (its executor is blocked meanwhile, so hand_state ages past hand.stale_s)
        n_obj = int(model_conf.get("n_obj_points", 500))
        rng = np.random.default_rng(0)
        for _ in range(2):
            self.predict(rng.normal(0.4, 0.1, (self.t_in, self.k, 3)), rng.normal(0.4, 0.1, (self.t_in, n_obj, 3)))

    @torch.no_grad()
    def predict(self, hand_hist, obj_hist):
        """hand_hist (t_in, K, 3), obj_hist (t_in, M, 3) in metres, oldest first, no NaN.
        Returns (t_out, K, 3) future hand points in metres."""
        h = torch.as_tensor(np.asarray(hand_hist, np.float32), device=self.device)[None]
        o = torch.as_tensor(np.asarray(obj_hist, np.float32), device=self.device)[None]
        if self.mean is not None:
            h, o = (h - self.mean) / self.std, (o - self.mean) / self.std
        y = self.forward(h, o)
        if self.mean is not None:
            y = y * self.std + self.mean
        return y[0].cpu().numpy().astype(np.float64)
