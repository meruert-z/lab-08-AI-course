"""Save a ``Learner`` to a JSON file and load it back, refusing anything damaged.

File layout (format version 1)::

    {"format": "shoplearn-checkpoint", "version": 1,
     "settings": {"fee", "seed", "alpha", "half_life", "epsilon"},
     "days_trained": int, "state": int,
     "q": 11 x 11 list, null where the order does not fit,
     "visits": 11 x 11 list of ints,
     "env": InventoryEnv.get_state(), "agent_rng": the exploration generator's state,
     "sha256": hash of everything above}

Floats are written with ``repr``, which reads back to the very same float, so a save and a load
leave the table identical bit for bit. ``half_life`` is written as the string "inf" when it is
infinite, so the file stays strict JSON.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from shoplearn.lab08_core import InventoryEnv, legal_mask
from shoplearn.trainer import Learner, Settings

FORMAT = "shoplearn-checkpoint"
VERSION = 1


class CheckpointError(Exception):
    """A checkpoint that is missing, damaged or of a version this program does not read."""


def _digest(payload: dict[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def encode_half_life(value: float) -> float | str:
    return "inf" if math.isinf(value) else value


def _decode_half_life(value: Any) -> float:
    if value == "inf":
        return math.inf
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("half_life must be a number or 'inf'")
    return float(value)


def to_dict(learner: Learner) -> dict[str, Any]:
    s = learner.settings
    payload = {
        "format": FORMAT,
        "version": VERSION,
        "settings": {"fee": s.fee, "seed": s.seed, "alpha": s.alpha,
                     "half_life": encode_half_life(s.half_life), "epsilon": s.epsilon},
        "days_trained": learner.days_trained,
        "state": learner.state,
        "q": [[float(x) if fits else None for x, fits in zip(row, mrow)]
              for row, mrow in zip(learner.q, learner.mask)],
        "visits": [[int(x) for x in row] for row in learner.visits],
        "env": learner.env.get_state(),
        "agent_rng": learner.rng_state(),
    }
    payload["sha256"] = _digest(payload)
    return payload


def save(learner: Learner, path: str | os.PathLike[str]) -> None:
    """Write the checkpoint atomically: a crash midway never leaves a half-written file."""
    path = Path(path)
    text = json.dumps(to_dict(learner), allow_nan=False)
    fd, tmp = tempfile.mkstemp(dir=path.parent if str(path.parent) else ".",
                               prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o666 & ~umask)       # mkstemp makes the file private; use normal rights
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _int(value: Any, name: str, low: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise ValueError(f"{name} must be an integer >= {low}")
    return value


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    return float(value)


def from_dict(data: Any) -> Learner:
    """Rebuild a ``Learner``; raise ``CheckpointError`` saying what is wrong."""
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise CheckpointError("not a shoplearn checkpoint")
    if data.get("version") != VERSION:
        raise CheckpointError(f"checkpoint format version {data.get('version')!r} is not supported "
                              f"(this program reads version {VERSION})")
    body = {k: v for k, v in data.items() if k != "sha256"}
    if data.get("sha256") != _digest(body):
        raise CheckpointError("checkpoint is damaged (its checksum does not match)")
    try:
        raw = data["settings"]
        settings = Settings(fee=_int(raw["fee"], "fee"), seed=_int(raw["seed"], "seed"),
                            alpha=_number(raw["alpha"], "alpha"),
                            half_life=_decode_half_life(raw["half_life"]),
                            epsilon=_number(raw["epsilon"], "epsilon"))
        mask = legal_mask(settings.params)
        q = np.full(mask.shape, -np.inf)
        visits = np.zeros(mask.shape)
        if len(data["q"]) != mask.shape[0] or len(data["visits"]) != mask.shape[0]:
            raise ValueError("q and visits must have 11 rows")
        for s, (qrow, vrow) in enumerate(zip(data["q"], data["visits"])):
            if len(qrow) != mask.shape[1] or len(vrow) != mask.shape[1]:
                raise ValueError("q and visits must have 11 columns")
            for a, (qa, va) in enumerate(zip(qrow, vrow)):
                visits[s, a] = _int(va, "visits")
                if mask[s, a]:
                    q[s, a] = _number(qa, "q")
                    if not math.isfinite(q[s, a]):
                        raise ValueError("q must be finite where the order fits")
                elif qa is not None or va != 0:
                    raise ValueError(f"q[{s}][{a}] is an order that does not fit")
        env = InventoryEnv(settings.params)
        env.set_state(data["env"])
        state = _int(data["state"], "state")
        if data["env"]["stock"] != state:
            raise ValueError("state and the shop's stock disagree")
        agent_rng = np.random.default_rng(0)
        agent_rng.bit_generator.state = data["agent_rng"]
        days = _int(data["days_trained"], "days_trained")
    except CheckpointError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError) as exc:
        raise CheckpointError(f"checkpoint is damaged ({exc})") from exc
    return Learner(settings, q, visits, state, env, agent_rng, days)


def load(path: str | os.PathLike[str]) -> Learner:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint {path} does not exist") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc}") from None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise CheckpointError(f"checkpoint {path} is damaged (not complete JSON)") from None
    return from_dict(data)
