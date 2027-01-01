"""The control of the fair comparison: an alarm that also sees the question, but still not the hidden state.

The hidden state contains the question. If it beats an alarm that sees only the answer and the confidence, it may simply know which
questions are hard. So the same comparison is made a second time with the question on BOTH sides.

Three differences from the "visible" inputs of G0c (cra.analysis.g0_corrected.features), which was run at one budget at a time:
  * `seq_len` and `n_vis_full` count image tokens, so they change with the budget. An alarm fitted at full budget would meet values
    hundreds of tokens away from all it has seen, and the control would break for a silly reason. Everything about the question and the
    image is therefore read from the FULL-budget record and is the same in every configuration.
  * every frequent word of the question is a column, not only the first one: the control should see the question, not a summary of it;
  * the question columns have a penalty of their own, which can switch them off.
"""
from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np

from cra.analysis.g0_corrected import _numbers, _onehot, recs_task
from cra.exp2.data import Cache


def slopes(I: np.ndarray, X: np.ndarray) -> np.ndarray:
    """One copy of X per column of the indicator I (own slope per task)."""
    return np.hstack([I[:, [j]] * X for j in range(I.shape[1])])


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", text.lower()))


def question_columns(recs: list[dict], min_rows: int) -> np.ndarray:
    """[item, column] from the full-budget records. Never read: the gold answer, `answerable`, meta.state, meta.polarity."""
    task = recs_task(recs)
    I = _onehot(task, 1)
    image = _numbers(recs, "n_vis_full", task)
    size = np.column_stack([_numbers(recs, "seq_len", task) - image, image, [float(len(r["question"])) for r in recs]])
    meta = lambda r, k: str((r.get("meta") or {}).get(k) or "")
    cols = [slopes(I, size)]
    for k in ("config", "object"):  # the data source and the object asked about, as in G0c
        cols.append(_onehot(np.array([f"{t}|{meta(r, k)}" if meta(r, k) else "" for t, r in zip(task, recs, strict=True)]), min_rows))
    cols.append(_onehot(np.array([f"{t}|{(r['question'].lower().split() or [''])[0]}" for t, r in zip(task, recs, strict=True)]), min_rows))
    for t in np.unique(task):
        m = np.flatnonzero(task == t)
        seen = [words(recs[i]["question"]) for i in m]
        for w in sorted(set().union(*seen)):
            has = np.array([w in s for s in seen])
            if has.sum() >= min_rows and (~has).sum() >= min_rows:
                c = np.zeros((len(recs), 1))
                c[m[has]] = 1.0
                cols.append(c)
    X = np.hstack(cols)
    return X[:, X.std(0) > 0]


def answer_lengths(recs: list[dict]) -> np.ndarray:
    """Length of the answer in tokens and characters, own slope per task: visible to anyone who reads the answer."""
    task = recs_task(recs)
    return slopes(_onehot(task, 1), np.column_stack([_numbers(recs, "n_gen_tokens", task), [float(len(r.get("pred") or "")) for r in recs]]))


class QuestionCache(Cache):
    """The cache of Exp 2 and Exp 4 with more columns in X. Questions, images, labels, folds and hidden states are the same."""

    def encode(self, recs: list[list[dict]]) -> np.ndarray:
        X = super().encode(recs)
        Q = question_columns(recs[0], int(self.pre["min_group_rows"]))
        L = np.stack([answer_lengths(row) for row in recs])
        L = L[:, :, L.std((0, 1)) > 0]
        self.n_columns = {"output": X.shape[2], "question": Q.shape[1] + L.shape[2]}
        return np.concatenate([X, L, np.broadcast_to(Q, (len(recs), *Q.shape))], axis=2)

    def set_question_strength(self, share: float) -> None:
        """The question columns get the penalty 1 / (share * C) where the others have 1 / C."""
        self.weight = np.r_[np.ones(self.n_columns["output"]), np.full(self.n_columns["question"], np.sqrt(share))]


def choose_question_strength(D: QuestionCache, choose: Callable[[QuestionCache], dict]) -> dict:
    """Sets how much D trusts the question, by the rule that chooses every other penalty: dev images, mean AUROC over the configurations, no
    hidden state. Without a strength of its own, a question that says nothing adds 260 columns of noise. A dry run with made-up data showed what
    that does: it hid almost half of a true gain of the hidden state. choose(D) = the choice of the alarm without the hidden state."""
    table = {}
    for share in D.pre["question_share_grid"]:
        D.set_question_strength(float(share))
        table[float(share)] = max(choose(D)["dev_auroc"]["C_x"].values())
    best = max(table, key=table.get)
    D.set_question_strength(best)
    return {"question_share": best, "dev_auroc": table}
