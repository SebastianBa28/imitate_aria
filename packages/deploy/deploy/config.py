"""Loads config/station.yaml (or $IMITATE_DEPLOY_CONFIG). Relative paths resolve against packages/deploy/.

$IMITATE_DEPLOY_OVERRIDES: a yaml (or several, a.yaml:b.yaml) merged on top (nested keys replace only themselves), e.g. config/sim.yaml for the
simulation, so the station's settings are kept in one file.
$IMITATE_POLICY_CHECKPOINT: replaces policy.checkpoint: a path, or a short name for the training run's files in
packages/policy/policies/ ("ep100" -> policy_ep100.pt, or aina_ep100.pt for the AINA model; "best"; "last" -> aina_last.pt, or
last.pt for ours: train.py's end-of-training file)."""
import os
from pathlib import Path

import yaml

DEPLOY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = DEPLOY_ROOT / "config" / "station.yaml"


def load(path=None):
    path = Path(path or os.environ.get("IMITATE_DEPLOY_CONFIG") or DEFAULT_CONFIG)
    with open(path) as f:
        conf = yaml.safe_load(f)
    overrides = os.environ.get("IMITATE_DEPLOY_OVERRIDES")
    for o in (overrides or "").split(os.pathsep):   # several files: a:b, merged in that order
        if o:
            with open(resolve(o)) as f:
                merge(conf, yaml.safe_load(f) or {})
    ck = os.environ.get("IMITATE_POLICY_CHECKPOINT")
    if ck:
        conf["policy"]["checkpoint"] = checkpoint_path(ck, conf)
    return conf


def checkpoint_path(name, conf):
    """A checkpoint path as given, or a short name ("ep100", "best") for packages/policy/policies/<model>_<name>.pt."""
    if "/" in name or name.endswith(".pt"):
        return name
    module = ((conf.get("policy") or {}).get("model") or {}).get("module", "")
    path = f"../policy/policies/{'aina' if 'aina' in module else 'policy'}_{name}.pt"
    if not resolve(path).exists() and resolve(f"../policy/policies/{name}.pt").exists():
        path = f"../policy/policies/{name}.pt"        # train.py's own last.pt (epoch 1950, with the optimizer state)
    return path


def merge(base, over):
    """Merge dict `over` into `base` in place: nested dicts merge, anything else replaces."""
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            merge(base[k], v)
        else:
            base[k] = v
    return base


def resolve(p):
    """Absolute path for a config entry given relative to packages/deploy/."""
    p = Path(p).expanduser()
    return p if p.is_absolute() else DEPLOY_ROOT / p
