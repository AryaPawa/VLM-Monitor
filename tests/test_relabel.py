"""Fraction gold answers (PlotQA) and the relabelling of saved answers."""
import json

import pytest

from cra.data.tasks import Item, relaxed_match, score_answer
from cra.runner.relabel import BACKUP, relabel_cell, rescore


def test_fraction_gold_follows_the_registered_5_percent_rule():
    assert relaxed_match("17.76", "444/25") and relaxed_match("53.0558881", "530558891296387/10000000000000")
    assert relaxed_match("18.6", "444/25") and not relaxed_match("18.7", "444/25")  # +4.7% and +5.3%
    assert relaxed_match("-2.5", "-5/2") and not relaxed_match("2.5", "-5/2")
    assert not relaxed_match("red", "444/25") and not relaxed_match("3", "3/0")
    assert relaxed_match("0", "0/5") and not relaxed_match("0.01", "0/5")
    assert not relaxed_match("444", "444/25") and not relaxed_match("25", "444/25")


def _rec(i, gold, pred, task="answerability", answerable=True):
    sc = score_answer(Item(str(i), task, "", "q", gold, answerable, "c"), pred, task == "answerability")
    return {"item_id": str(i), "task": task, "question": "q", "gold": gold, "answerable": answerable, "cluster_id": "c", "pred": pred,
            "correct": sc.correct, "failure": sc.failure, "failure_type": sc.failure_type,
            "silent_failure": int(sc.failure and sc.failure_type != "abst"), "error": None, "first_tok_prob": .5}


def test_relabel_changes_only_the_fractions_keeps_a_backup_and_is_idempotent(tmp_path):
    recs = [_rec(0, ["444/25"], "17.76"), _rec(1, ["444/25"], "30"), _rec(2, ["444/25"], "unanswerable"), _rec(3, ["3"], "3"),
            _rec(4, ["<UNANSWERABLE>"], "4", answerable=False), _rec(5, ["left"], "right", task="gqa")]
    assert [r["failure_type"] for r in recs] == ["none", "wrong", "abst", "none", "unsup", "wrong"]
    recs[0] |= {"correct": False, "failure": 1, "failure_type": "wrong", "silent_failure": 1}  # as the old code scored it
    recs.append({"item_id": "6", "task": "gqa", "error": "bad picture"})
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    (tmp_path / "summary.json").write_text(json.dumps({"n_rows": 7, "accuracy": 1 / 6, "n_failures": 5}))
    before = path.read_bytes()
    assert sum(relabel_cell(tmp_path, write=False).values()) == 1 and path.read_bytes() == before
    assert sum(relabel_cell(tmp_path, write=True).values()) == 1
    new = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert new[0] == recs[0] | {"correct": True, "failure": 0, "failure_type": "none", "silent_failure": 0} and new[1:] == recs[1:]
    assert (tmp_path / BACKUP).read_bytes() == before
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["n_failures"] == 4 and s["accuracy"] == pytest.approx(2 / 6) and s["n_rows"] == 7
    assert not relabel_cell(tmp_path, write=True) and (tmp_path / BACKUP).read_bytes() == before


def test_relabel_stops_on_any_other_change(tmp_path):
    bad = _rec(0, ["left"], "left", task="gqa") | {"correct": False, "failure": 1, "failure_type": "wrong", "silent_failure": 1}
    (tmp_path / "records.jsonl").write_text(json.dumps(bad) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected"):
        relabel_cell(tmp_path, write=True)
    assert rescore(bad)["correct"] and not (tmp_path / BACKUP).exists()
