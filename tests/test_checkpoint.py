"""Saving and loading: exact round trips, and refusing damaged files."""

import json

import pytest

from shoplearn import checkpoint
from shoplearn.checkpoint import CheckpointError
from shoplearn.trainer import Learner, Settings


@pytest.fixture
def saved(tmp_path):
    learner = Learner.fresh(Settings(fee=100, seed=1, half_life=float("inf")))
    learner.train(150)
    path = tmp_path / "ck.json"
    checkpoint.save(learner, path)
    return learner, path


def test_round_trip_keeps_everything(saved):
    learner, path = saved
    back = checkpoint.load(path)
    assert back.q.tobytes() == learner.q.tobytes()
    assert back.settings == learner.settings
    assert checkpoint.to_dict(back) == checkpoint.to_dict(learner)


def test_file_is_strict_json(saved):
    _, path = saved
    json.loads(path.read_text(), parse_constant=lambda c: pytest.fail(f"non-standard {c}"))


def test_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="does not exist"):
        checkpoint.load(tmp_path / "nothing.json")


@pytest.mark.parametrize("keep", [0, 1, 100, -1])
def test_truncated_file(saved, keep):
    _, path = saved
    text = path.read_text()
    path.write_text(text[:keep] if keep >= 0 else text[:-1])
    with pytest.raises(CheckpointError, match="damaged"):
        checkpoint.load(path)


def edit(path, change):
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


def test_changed_number_is_caught_by_checksum(saved):
    _, path = saved
    edit(path, lambda d: d["q"][0].__setitem__(0, 1.0))
    with pytest.raises(CheckpointError, match="checksum"):
        checkpoint.load(path)


def test_unknown_version(saved):
    _, path = saved
    edit(path, lambda d: d.__setitem__("version", 99))
    with pytest.raises(CheckpointError, match="version 99"):
        checkpoint.load(path)


def test_not_a_checkpoint(tmp_path):
    path = tmp_path / "other.json"
    path.write_text('{"hello": 1}')
    with pytest.raises(CheckpointError, match="not a shoplearn checkpoint"):
        checkpoint.load(path)


def test_wrong_content_with_valid_checksum_is_still_refused(saved):
    """Someone fixes the checksum after editing: the content checks still catch it."""
    _, path = saved

    def break_it(d):
        d["q"][10][5] = 3.0                      # an order that does not fit on the shelf
        d["sha256"] = checkpoint._digest({k: v for k, v in d.items() if k != "sha256"})
    edit(path, break_it)
    with pytest.raises(CheckpointError, match="damaged"):
        checkpoint.load(path)


def test_save_leaves_no_temporary_files(saved):
    _, path = saved
    assert [p.name for p in path.parent.iterdir()] == [path.name]
