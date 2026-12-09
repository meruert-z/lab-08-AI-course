# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Q table (11 × 11) | Saved (null where the order does not fit) | It is what was learned; it cannot be recomputed without replaying all the days. |
| Visit counts per (stock, order) | Saved | The step size is `alpha / (1 + visits / half_life)`; without the counts the next update would use the wrong step. |
| Current stock (`state`) | Saved | The next day starts from it. |
| Shop state: stock, day in the 100-day episode, demand generator state (`env.get_state()`) | Saved | The next demand and the next episode end depend on it. |
| Exploration generator state | Saved | The next ε-greedy choices depend on it. |
| Days trained in total | Saved | Reported by `evaluate`. |
| Fee, seed, alpha, half-life, epsilon | Saved | Define the run; checked against the arguments on resume. |
| Format version and checksum | Saved | To refuse files of another version or files that were damaged. |
| Shop parameters, transition table, legal-order mask | Recomputed from the fee | They follow from the fee and the fixed shop; saving them adds nothing. |
| Greedy policy, score, optimum, regret, `q_sha256` | Recomputed by `evaluate` | They follow from the Q table and the fee. |

**Why not save only fee, seed and days and replay?** The program is deterministic, so replaying would
give the same table. But replaying costs time that grows with every session: after many sessions each
new run would first redo all earlier days, which is exactly what "remembers" should avoid (the task
forbids it). Replaying also breaks easily: it gives the same table only if the code and the numpy
random streams are exactly the same as in the earlier sessions. After a change to the learner or a
numpy update, a replay would silently produce a different table, while a saved table stays what it was.

## 2. Tools and storage

- **Checkpoint format: JSON**, with a format version, a SHA-256 checksum of the content, and an atomic
  write (write a temporary file, then rename). *Alternative:* pickle or numpy `.npz`. Pickle can run
  code when loaded and depends on Python versions; `.npz` is binary and the shop's random generator
  state is a nested dict that would need JSON anyway. JSON is readable, the generator state already
  round-trips through it, and Python writes floats with `repr`, so the table reads back bit for bit
  (a test checks this). The checksum catches edited or corrupted numbers that are still valid JSON.
- **Command line library: argparse** (standard library). *Alternative:* click or typer. They need an
  extra dependency; argparse already gives required options, typed values with range checks, and a
  short message with exit code 2 on a bad argument, without a traceback.
- **Test tool: pytest.** *Alternative:* unittest. pytest's `tmp_path`, `monkeypatch` and
  `parametrize` make the tests short: one test function checks many ways of splitting training into
  sessions, and `monkeypatch` counts the days played on resume to prove nothing is replayed.
- **Dependency pinning: `requirements.txt` with exact `==` versions** (numpy, pytest and pytest's own
  dependencies), installed with `pip` in a fresh virtual environment. *Alternative:* `uv sync` with
  `uv.lock`. uv is faster and locks automatically, but a stranger must install uv first; pip comes
  with Python and the dependency list is short, so pinning by hand is easy to keep exact.
- **CI: GitHub Actions** with Python 3.12. *Alternative:* running tests only locally, or another CI
  service. The repository is on GitHub, so Actions needs no extra account; it runs the tests and a
  train → resume → evaluate smoke test on every push and pull request.

## 3. Failure behaviour

For all failures below the program prints one line on standard error, shows no traceback, exits
with a non-zero code and does not write `--out`.

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint file missing | "checkpoint … does not exist", exit 1 | `test_checkpoint.py::test_missing_file`, `test_cli.py::test_missing_checkpoint` |
| Truncated or not JSON | "… is damaged (not complete JSON)", exit 1 | `test_truncated_file`, `test_truncated_real_checkpoint`, `test_damaged_checkpoint` |
| Valid JSON but a number changed | "damaged (its checksum does not match)", exit 1 | `test_changed_number_is_caught_by_checksum` |
| Checksum fixed but content impossible (e.g. q on an order that does not fit) | "damaged (…)", exit 1 | `test_wrong_content_with_valid_checksum_is_still_refused` |
| Another format version | "format version … is not supported", exit 1 | `test_unknown_version`, `test_unsupported_version` |
| Missing argument or value out of range | argparse message, exit 2 | `test_cli.py::test_bad_arguments` (13 cases), `test_settings_outside_range_are_rejected` |
| Resume with fee, seed, alpha, half-life or epsilon not matching | "--fee 100 does not match the checkpoint (200)", exit 2; the checkpoint is left untouched | `test_resume_with_other_settings_is_refused`, `test_resume_without_fee_or_seed_is_refused` |
| `--out` in a folder that does not exist | "cannot write …", exit 1 | `test_out_in_missing_folder` |
| Crash or Ctrl-C while saving | Atomic write: the old file stays whole, no half-written file | `test_save_leaves_no_temporary_files` (partly) |

**Not handled:** two programs training into the same `--out` at the same time. Each writes atomically,
so the file is never broken, but the last one to finish silently wins and the other's days are lost.
Handling it would need a lock file (or an OS file lock) taken before loading and released after saving,
with a clear error when the lock is held.

## 4. AI-use declaration

I used Claude (Anthropic) as an assistant in this lab and directed the work myself.

- **What Claude produced:** a first version of the code in `shoplearn/` (`trainer.py`, `checkpoint.py`,
  `cli.py`, `__main__.py`), the tests in `tests/`, the CI workflow, and drafts of `README.md` and this
  file. `learners.py` holds my three Lab 07 functions, which were also written with Claude's help in Lab 07.
- **What I did:** I created the repository from the template, set up Python 3.12 and the virtual
  environment, and added the work step by step in separate commits (with a branch and a pull request
  for the checkpoint part). Before every commit I ran the tests on my computer, and I checked that CI
  passed on GitHub. I ran `train`, `resume` and `evaluate` myself and checked that training in two
  sessions gives the same `q_sha256` as training in one.
- I went through the code and can explain every part of it: why the loop must match `run_q_learning`,
  what the checkpoint stores and why, and how errors are turned into messages instead of tracebacks.
  The submitted work is my responsibility.
