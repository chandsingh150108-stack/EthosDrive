"""Scale-out helper tests (S34 Phase 2).

Scene selection, shard parsing, JSONL resume round-trip, and
leave-one-scene-out sensitivity. Stdlib-only helpers.
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "experiments"))

from scaleout_utils import (  # noqa: E402
    append_resume,
    leave_one_out,
    load_resume,
    parse_shard,
    select_scenes,
)


def test_select_scenes_and_shards():
    """Range, explicit lists, and shards select the expected ids."""
    assert select_scenes(10) == list(range(10))
    assert select_scenes(10, start_scene=2, max_scenes=4) == [2, 3, 4, 5]
    assert select_scenes(10, scenes=[1, 5, 9], start_scene=4) == [1, 5, 9]
    assert select_scenes(10, shard=(0, 3)) == [0, 3, 6, 9]
    assert select_scenes(10, shard=(2, 3)) == [2, 5, 8]
    assert parse_shard("1/4") == (1, 4)
    assert parse_shard(None) is None
    for bad in ("1", "4/2", "-1/3", "0/0"):
        try:
            parse_shard(bad)
            raise AssertionError(f"expected ValueError for {bad}")
        except ValueError:
            pass
    print("  [PASS] Scene selection and shard parsing")


def test_resume_round_trip():
    """JSONL checkpoints load by scene id and append without loss."""
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "resume.jsonl")
        assert load_resume(path) == {}
        append_resume(path, {"scene": 3, "fixed": True, "l2": 1.5})
        append_resume(path, {"scene": 7, "fixed": False, "l2": 2.5})
        rows = load_resume(path)
        assert set(rows) == {3, 7}
        assert rows[3]["fixed"] is True and rows[7]["l2"] == 2.5
        append_resume(path, {"scene": 3, "fixed": False, "l2": 9.9})
        assert load_resume(path)[3]["fixed"] is False
    print("  [PASS] Resume JSONL round-trip")


def test_leave_one_out_sensitivity():
    """LOO means and the most influential scene match a hand check."""
    block = leave_one_out([1.0, 2.0, 3.0, 10.0])
    assert block["n"] == 4
    assert abs(block["full_mean"] - 4.0) < 1e-12
    # Removing 10.0 gives (1+2+3)/3 = 2.0 (the LOO minimum).
    assert abs(block["min_mean"] - 2.0) < 1e-12
    assert abs(block["max_mean"] - 5.0) < 1e-12
    assert block["most_influential_scene"] == 3
    assert leave_one_out([])["n"] == 0
    assert leave_one_out([4.0])["spread"] == 0.0
    print("  [PASS] Leave-one-scene-out sensitivity")


if __name__ == "__main__":
    test_select_scenes_and_shards()
    test_resume_round_trip()
    test_leave_one_out_sensitivity()
    print("\nAll scale-out helper tests passed!")
