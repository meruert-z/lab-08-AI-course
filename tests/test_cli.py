"""The program as a user runs it: the command line contract."""

import hashlib
import json

import numpy as np
import pytest

from shoplearn import checkpoint

TRAIN = ("train", "--fee", "200", "--seed", "3")


def train(cli, path, days, *extra):
    result = cli(*TRAIN, "--days", days, "--out", path, *extra)
    assert result.returncode == 0, result.stderr
    return result


def evaluate(cli, path):
    result = cli("evaluate", path)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)          # exactly one JSON object, nothing else


def assert_clean_error(result):
    assert result.returncode != 0
    assert result.stderr.strip()
    assert "Traceback" not in result.stderr


def test_train_resume_evaluate_matches_one_go(cli, tmp_path):
    pieces, whole = tmp_path / "pieces.json", tmp_path / "whole.json"
    train(cli, pieces, 120)
    train(cli, pieces, 280, "--resume", pieces)          # --out may be the --resume file
    train(cli, whole, 400)
    a, b = evaluate(cli, pieces), evaluate(cli, whole)
    assert a == b
    assert a["days_trained"] == 400


def test_evaluate_reports_the_contract_keys(cli, tmp_path):
    path = tmp_path / "ck.json"
    train(cli, path, 300)
    out = evaluate(cli, path)
    assert out["fee"] == 200 and out["seed"] == 3 and out["days_trained"] == 300
    assert out["regret"] == pytest.approx(out["optimum"] - out["score"])
    assert len(out["policy"]) == 11 and all(isinstance(a, int) for a in out["policy"])
    q = checkpoint.load(path).q
    assert q.shape == (11, 11) and np.isneginf(q[10, 1])
    expected = hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
    assert out["q_sha256"] == expected


def test_same_command_same_file(cli, tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    train(cli, a, 250, "--epsilon", "0.3")
    train(cli, b, 250, "--epsilon", "0.3")
    assert a.read_bytes() == b.read_bytes()


def test_compare_prints_one_entry_per_route(cli):
    result = cli("compare", "--fee", "200", "--days", "500", "--n-seeds", "2")
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)
    assert (out["fee"], out["days"], out["n_seeds"]) == (200, 500, 2)
    assert [r["route"] for r in out["routes"]] == ["order-up-to sweep", "value iteration",
                                                   "Q-learning"]
    for r in out["routes"]:
        assert {"runs", "regret_mean", "score_sd"} <= r.keys()


@pytest.mark.parametrize("args", [
    ("train", "--days", "10", "--seed", "0", "--out", "X"),                    # no --fee
    ("train", "--fee", "-1", "--days", "10", "--seed", "0", "--out", "X"),
    ("train", "--fee", "0", "--days", "0", "--seed", "0", "--out", "X"),
    ("train", "--fee", "0", "--days", "1.5", "--seed", "0", "--out", "X"),
    ("train", "--fee", "0", "--days", "10", "--seed", "-3", "--out", "X"),
    ("train", "--fee", "0", "--days", "10", "--seed", "0", "--out", "X", "--alpha", "0"),
    ("train", "--fee", "0", "--days", "10", "--seed", "0", "--out", "X", "--alpha", "1.01"),
    ("train", "--fee", "0", "--days", "10", "--seed", "0", "--out", "X", "--half-life", "0"),
    ("train", "--fee", "0", "--days", "10", "--seed", "0", "--out", "X", "--half-life", "nan"),
    ("train", "--fee", "0", "--days", "10", "--seed", "0", "--out", "X", "--epsilon", "2"),
    ("compare", "--fee", "0", "--days", "10", "--n-seeds", "1"),
    ("evaluate",),
    (),
])
def test_bad_arguments(cli, tmp_path, args):
    args = [str(tmp_path / "out.json") if a == "X" else a for a in args]
    assert_clean_error(cli(*args))
    assert not (tmp_path / "out.json").exists()


def test_half_life_inf_is_accepted(cli, tmp_path):
    path = tmp_path / "ck.json"
    train(cli, path, 50, "--half-life", "inf")
    train(cli, path, 50, "--resume", path, "--half-life", "inf")
    assert evaluate(cli, path)["half_life"] == "inf"


@pytest.mark.parametrize("change", [
    ("--fee", "100"), ("--seed", "4"), ("--alpha", "0.4"), ("--half-life", "60"),
    ("--epsilon", "0.1"),
])
def test_resume_with_other_settings_is_refused(cli, tmp_path, change):
    saved, out = tmp_path / "saved.json", tmp_path / "out.json"
    train(cli, saved, 50)
    before = saved.read_bytes()
    args = dict(zip(TRAIN[1::2], TRAIN[2::2]))
    args.update({change[0]: change[1]})
    flat = [x for kv in args.items() for x in kv]
    result = cli("train", *flat, "--days", "10", "--out", out, "--resume", saved)
    assert_clean_error(result)
    assert "does not match" in result.stderr
    assert not out.exists()
    # and resuming into the same file leaves it untouched
    result = cli("train", *flat, "--days", "10", "--out", saved, "--resume", saved)
    assert_clean_error(result)
    assert saved.read_bytes() == before


def test_resume_without_fee_or_seed_is_refused(cli, tmp_path):
    saved = tmp_path / "saved.json"
    train(cli, saved, 50)
    assert_clean_error(cli("train", "--days", "10", "--out", saved, "--resume", saved))


@pytest.mark.parametrize("content", ["", "{", '{"format": "shoplearn-checkpoint"', "[1, 2]",
                                     "not json at all"])
def test_damaged_checkpoint(cli, tmp_path, content):
    bad, out = tmp_path / "bad.json", tmp_path / "out.json"
    bad.write_text(content)
    assert_clean_error(cli("evaluate", bad))
    assert_clean_error(cli(*TRAIN, "--days", "5", "--out", out, "--resume", bad))
    assert not out.exists()


def test_truncated_real_checkpoint(cli, tmp_path):
    path, out = tmp_path / "ck.json", tmp_path / "out.json"
    train(cli, path, 50)
    path.write_bytes(path.read_bytes()[:-20])
    assert_clean_error(cli("evaluate", path))
    assert_clean_error(cli(*TRAIN, "--days", "5", "--out", out, "--resume", path))
    assert not out.exists()


def test_missing_checkpoint(cli, tmp_path):
    result = cli("evaluate", tmp_path / "nothing.json")
    assert_clean_error(result)
    assert "does not exist" in result.stderr


def test_unsupported_version(cli, tmp_path):
    path = tmp_path / "ck.json"
    train(cli, path, 50)
    data = json.loads(path.read_text())
    data["version"] = 2
    path.write_text(json.dumps(data))
    result = cli("evaluate", path)
    assert_clean_error(result)
    assert "version" in result.stderr


def test_out_in_missing_folder(cli, tmp_path):
    result = cli(*TRAIN, "--days", "5", "--out", tmp_path / "no" / "such" / "dir.json")
    assert_clean_error(result)
