"""Command line: ``train``, ``evaluate`` and ``compare``.

Errors the user can cause (a bad argument, a missing or damaged checkpoint, a resume that does
not match) end with a one-line message on standard error and a non-zero exit code, never with a
traceback, and never write ``--out``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Sequence

import numpy as np

from shoplearn import GAMMA
from shoplearn.checkpoint import CheckpointError, encode_half_life, load, save
from shoplearn.lab08_core import ShopParams, compare_strategies, greedy_policy, \
    run_value_iteration, score_policy
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.trainer import Learner, Settings

EXIT_USAGE = 2   # bad or missing argument (argparse uses 2 as well)
EXIT_DATA = 1    # missing / damaged checkpoint, settings that do not match


class UsageError(Exception):
    """Arguments that are each valid but do not fit together (a resume that does not match)."""


# ---- argument types: each one rejects a value outside the allowed range -------------------------

def _integer(text: str, low: int) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
    if value < low:
        raise argparse.ArgumentTypeError(f"must be an integer >= {low}, got {value}")
    return value


def non_negative_int(text: str) -> int:
    return _integer(text, 0)


def positive_int(text: str) -> int:
    return _integer(text, 1)


def _float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("nan is not allowed")
    return value


def alpha_value(text: str) -> float:
    value = _float(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text}")
    return value


def half_life_value(text: str) -> float:
    value = _float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0 (inf allowed), got {text}")
    return value


def epsilon_value(text: str) -> float:
    value = _float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="shoplearn", allow_abbrev=False,
                                     description="Q-learning for the Lab 07 shop, with checkpoints.")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", allow_abbrev=False, help="train, or resume training")
    train.add_argument("--fee", type=non_negative_int, required=True, help="delivery fee, >= 0")
    train.add_argument("--days", type=positive_int, required=True, help="days in this run, >= 1")
    train.add_argument("--seed", type=non_negative_int, required=True, help="seed, >= 0")
    train.add_argument("--out", required=True, help="checkpoint file to write")
    train.add_argument("--resume", help="checkpoint to continue from")
    train.add_argument("--alpha", type=alpha_value, help="first step size, (0, 1], default 0.5")
    train.add_argument("--half-life", type=half_life_value,
                       help="step-size half-life in visits, > 0 or inf, default 50")
    train.add_argument("--epsilon", type=epsilon_value, help="exploration, [0, 1], default 0.2")

    evaluate = sub.add_parser("evaluate", allow_abbrev=False, help="score a checkpoint")
    evaluate.add_argument("file", help="checkpoint file")

    compare = sub.add_parser("compare", allow_abbrev=False, help="run the three Lab 07 routes")
    compare.add_argument("--fee", type=non_negative_int, required=True)
    compare.add_argument("--days", type=positive_int, required=True, help="Q-learning days")
    compare.add_argument("--n-seeds", type=lambda t: _integer(t, 2), required=True,
                         help="seeds 0..K-1, K >= 2")
    return parser


# ---- commands ----------------------------------------------------------------------------------

def _resumed(args: argparse.Namespace) -> Learner:
    """Load the checkpoint and check that every given setting matches it."""
    learner = load(args.resume)
    saved = learner.settings
    given = {"fee": args.fee, "seed": args.seed, "alpha": args.alpha,
             "half-life": args.half_life, "epsilon": args.epsilon}
    stored = {"fee": saved.fee, "seed": saved.seed, "alpha": saved.alpha,
              "half-life": saved.half_life, "epsilon": saved.epsilon}
    for name, value in given.items():
        if value is not None and value != stored[name]:
            raise UsageError(f"--{name} {value} does not match the checkpoint ({stored[name]})")
    return learner


def cmd_train(args: argparse.Namespace) -> int:
    if args.resume:
        learner = _resumed(args)
    else:
        learner = Learner.fresh(Settings(
            fee=args.fee, seed=args.seed,
            alpha=0.5 if args.alpha is None else args.alpha,
            half_life=50.0 if args.half_life is None else args.half_life,
            epsilon=0.2 if args.epsilon is None else args.epsilon))
    learner.train(args.days)
    save(learner, args.out)
    print(f"trained {args.days} days (total {learner.days_trained}), wrote {args.out}",
          file=sys.stderr)
    return 0


def q_sha256(q: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def evaluation(learner: Learner) -> dict:
    s = learner.settings
    params = s.params
    policy = greedy_policy(learner.q, learner.mask)
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    return {
        "days_trained": learner.days_trained, "fee": s.fee, "seed": s.seed,
        "alpha": s.alpha, "half_life": encode_half_life(s.half_life), "epsilon": s.epsilon,
        "score": score, "optimum": optimum, "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "q_sha256": q_sha256(learner.q),
    }


def cmd_evaluate(args: argparse.Namespace) -> int:
    print(json.dumps(evaluation(load(args.file))))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    cmp = compare_strategies(ShopParams(order_fixed_cost=args.fee), GAMMA, backup=bellman_backup,
                             choose_action=epsilon_greedy, update=q_update, q_steps=args.days,
                             seeds=tuple(range(args.n_seeds)))
    print(json.dumps({"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
                      "optimum": cmp.optimum, "routes": cmp.rows()}))
    return 0


COMMANDS = {"train": cmd_train, "evaluate": cmd_evaluate, "compare": cmd_compare}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)   # exits with code 2 and a message on a bad argument
    try:
        return COMMANDS[args.command](args)
    except UsageError as exc:
        print(f"shoplearn: error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except CheckpointError as exc:
        print(f"shoplearn: error: {exc}", file=sys.stderr)
        return EXIT_DATA
    except OSError as exc:
        print(f"shoplearn: error: cannot write {exc.filename or 'the output'}: {exc.strerror}",
              file=sys.stderr)
        return EXIT_DATA
    except KeyboardInterrupt:
        print("shoplearn: interrupted, nothing written", file=sys.stderr)
        return 130
