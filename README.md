# shoplearn — a Q-learner for the shop that remembers

Lab 08, CSS4007 Artificial Intelligence, Narxoz University.

`shoplearn` trains the Q-learner from Lab 07 on the inventory shop, saves what it learned to a
checkpoint file, and can continue in a later session exactly where it stopped. Training 300 days and
then 700 more gives the same table, bit for bit, as training 1,000 days at once, and the earlier days
are not replayed. It can also score a saved policy and run the three routes of Lab 07.

The discount factor is γ = 0.95 everywhere.

## Setup (from a fresh clone)

You need **Python 3.12** and git.

```bash
git clone https://github.com/meruert-z/lab-08-AI-course.git
cd lab-08-AI-course
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the tests

```bash
python -m pytest
```

The same tests run on GitHub Actions on every push (`.github/workflows/tests.yml`).

## Train, resume, evaluate

All commands are run from the repository root.

```bash
# train 3,000 days with delivery fee 100 and seed 0
python -m shoplearn train --fee 100 --days 3000 --seed 0 --out shop.ckpt.json

# later, in a new session: continue for 7,000 more days (total 10,000)
python -m shoplearn train --fee 100 --days 7000 --seed 0 --resume shop.ckpt.json --out shop.ckpt.json

# how good is the saved policy?
python -m shoplearn evaluate shop.ckpt.json
```

`evaluate` prints one JSON object: `days_trained`, `fee`, `seed`, the learner settings, `score`
(the greedy policy's exact discounted return from stock 5), `optimum` (value iteration), `regret`
(`optimum - score`), `policy` (the order for stock 0..10) and `q_sha256` (a fingerprint of the table).

To check the "remembers" claim yourself, train the same 10,000 days in one go into another file
and compare: both `evaluate` outputs are identical, including `q_sha256`.

```bash
python -m shoplearn train --fee 100 --days 10000 --seed 0 --out once.ckpt.json
python -m shoplearn evaluate once.ckpt.json
```

### Options of `train`

| option | meaning | allowed | default |
|---|---|---|---|
| `--fee` | delivery fee per order (tenge) | integer ≥ 0 | required |
| `--days` | days to train in this run | integer ≥ 1 | required |
| `--seed` | seed of the run | integer ≥ 0 | required |
| `--out` | checkpoint to write (may be the `--resume` file) | path | required |
| `--resume` | checkpoint to continue from | path | none |
| `--alpha` | first step size | (0, 1] | 0.5 |
| `--half-life` | visits after which the step size halves | > 0, or `inf` | 50 |
| `--epsilon` | exploration | [0, 1] | 0.2 |

With `--resume`, `--fee` and `--seed` must be given and must match the checkpoint. `--alpha`,
`--half-life` and `--epsilon` may be left out (the saved values are used); if given, they must match.

## Compare the three routes of Lab 07

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

Prints one JSON object with one entry per route (order-up-to sweep, value iteration, Q-learning).
Q-learning gets `--days` days; the seeds are 0 … K−1 (K ≥ 2).

## When something is wrong

A missing, truncated or damaged checkpoint, a checkpoint of another format version, an argument
that is missing or out of range, or a resume whose settings do not match the checkpoint: the program
prints a one-line message on standard error, exits with a non-zero code (2 for arguments, 1 for
checkpoint problems) and does not write `--out`.

## Layout

```
shoplearn/
  __main__.py     python -m shoplearn
  cli.py          the command line (argparse): train, evaluate, compare, error handling
  trainer.py      the Q-learning loop of run_q_learning, split so it can stop and continue
  checkpoint.py   save / load as JSON, with a format version and a checksum
  learners.py     my three Lab 07 functions
  lab08_core.py   the supplied shop and harness, unchanged (moved here from the root)
tests/            pytest: learners, trainer (resume = one go), checkpoint, command line
DESIGN.md         design notes
requirements.txt  pinned dependencies
```

Checkpoints (`*.ckpt.json`) are ignored by git.
