"""Loads config/station.yaml (or $IMITATE_DEPLOY_CONFIG). Relative paths resolve against packages/deploy/.

$IMITATE_DEPLOY_OVERRIDES: a yaml (or several, a.yaml:b.yaml) merged on top (nested keys replace only themselves), e.g. config/sim.yaml for the
simulation, so the station's settings are kept in one file."""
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
    return conf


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
