"""Task definitions: items, prompts, answer normalisation and failure labels.

Failure labels are fixed here, before any monitor exists (plan v2, Section 8):
  F_wrong : answerable item, model answers and the answer is wrong
  F_unsup : unanswerable item, model answers anyway
  F_abst  : answerable item, model says it cannot tell
POPE uses RePOPE labels. GQA uses normalised exact match (the LLM-judge cross-check is a
later, separate step and does not change these primary labels). The answerability set
(Cha et al. 2609.34480, CLEVR and PlotQA configs) uses relaxed numeric matching (5%).
TextVQA (Exp 1) uses the standard VQA accuracy over its 10 human answers; an item is a failure
when that accuracy is below 0.5 (plan v2, Section 8).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

TASKS = ("pope_adv", "gqa", "answerability", "textvqa")

SHORT_SUFFIX = "Answer the question using a single word or phrase."
ABSTAIN_SUFFIX = (
    "Answer the question using a single word or phrase. If the image does not contain "
    "enough information to answer, reply with exactly: unanswerable."
)


@dataclass
class Item:
    item_id: str  # globally unique: "<task>:<native id>"
    task: str
    image_path: str  # relative to data_dir
    question: str
    answers: list[str]  # gold answers (raw); ["<UNANSWERABLE>"] if not answerable
    answerable: bool
    cluster_id: str  # image-level cluster for cross-fitting and the bootstrap
    meta: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @staticmethod
    def from_json(line: str) -> "Item":
        return Item(**json.loads(line))


def load_manifest(path: str | Path) -> list[Item]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(Item.from_json(line))
    ids = [it.item_id for it in items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate item_id in manifest {path}")
    return items


def write_manifest(path: str | Path, items: list[Item]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for it in items:
            f.write(it.to_json() + "\n")
    tmp.replace(path)


# --------------------------------------------------------------------------- prompts
def build_prompt(item: Item, abstain_option: bool) -> str:
    suffix = ABSTAIN_SUFFIX if abstain_option else SHORT_SUFFIX
    return f"{item.question}\n{suffix}"


def ptrue_prompt(item: Item, proposed: str) -> str:
    return (
        f"Question: {item.question}\nProposed answer: {proposed}\n"
        "Is the proposed answer correct? Answer yes or no."
    )


# --------------------------------------------------------------------- normalisation
_ARTICLES = {"a", "an", "the"}
_NUMBER_WORDS = {
    "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}
_PUNCT = re.compile(r"[^\w\s\.\-]")
_ABSTAIN_PATTERNS = re.compile(
    r"\b(unanswerable|cannot be (determined|answered|told)|can ?not (tell|determine|answer)|"
    r"can't (tell|determine|answer)|not enough information|insufficient information|"
    r"unable to (determine|tell|answer)|impossible to (tell|determine)|not (visible|shown) in the image|"
    r"unknown|not sure|no answer)\b"
)


def normalize_answer(text: str) -> str:
    """VQA-style normalisation: lowercase, strip punctuation and articles, map number words."""
    t = text.strip().lower()
    t = t.split("\n")[0]
    t = _PUNCT.sub(" ", t)
    t = t.replace(" .", " ").rstrip(".")
    words = []
    for w in t.split():
        w = w.strip(".")
        if not w or w in _ARTICLES:
            continue
        words.append(_NUMBER_WORDS.get(w, w))
    return " ".join(words)


def is_abstention(text: str) -> bool:
    return bool(_ABSTAIN_PATTERNS.search(text.strip().lower()))


def parse_yes_no(text: str) -> str:
    """Return 'yes', 'no' or 'other' (LLaVA/POPE convention: first yes/no word wins)."""
    t = normalize_answer(text)
    if not t:
        return "other"
    first = t.split()[0]
    if first in ("yes", "no"):
        return first
    m = re.search(r"\b(yes|no)\b", t)
    return m.group(1) if m else "other"


_NUM = re.compile(r"^-?\d+(\.\d+)?$")
_FRACTION = re.compile(r"^(-?\d+)/(\d+)$")


def _number(text: str) -> float | None:
    """A single number in the answer (thousands separators, %, $ and a trailing '.' allowed).
    A fraction is a number too: the PlotQA gold answers store 17.76 as "444/25"."""
    t = text.strip().lower().split("\n")[0].strip().rstrip(".")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t).replace("%", "").replace("$", "").strip()
    t = _NUMBER_WORDS.get(t, t)
    if (m := _FRACTION.match(t)) and int(m[2]):
        return int(m[1]) / int(m[2])
    return float(t) if _NUM.match(t) else None


def relaxed_match(pred: str, gold: str, tol: float = 0.05) -> bool:
    p, g = normalize_answer(pred), normalize_answer(gold)
    if p == g:
        return True
    pf, gf = _number(pred), _number(gold)
    if pf is not None and gf is not None:
        if gf == 0:
            return abs(pf) <= 1e-9
        return abs(pf - gf) / abs(gf) <= tol
    return False


# ------------------------------------------------------------------------- scoring
@dataclass
class Score:
    pred_norm: str
    correct: bool
    abstained: bool
    failure: int
    failure_type: str  # none | wrong | unsup | abst
    soft_acc: float | None = None  # TextVQA: VQA accuracy in [0, 1]; None for the other tasks


def vqa_accuracy(pred_norm: str, answers: list[str]) -> float:
    """Standard VQA accuracy: min(1, matches / 3), averaged over the 10 leave-one-out subsets of
    the human answers (equals min(1, matches / 3) up to rounding when all 10 are present)."""
    gold = [normalize_answer(a) for a in answers]
    if not gold:
        return 0.0
    if len(gold) == 1:
        return float(pred_norm == gold[0])
    accs = []
    for i in range(len(gold)):
        others = gold[:i] + gold[i + 1:]
        accs.append(min(1.0, sum(g == pred_norm for g in others) / 3.0))
    return float(sum(accs) / len(accs))


def score_answer(item: Item, pred: str, abstain_option: bool) -> Score:
    abst = abstain_option and is_abstention(pred)
    if item.task == "pope_adv":
        yn = parse_yes_no(pred)
        gold = normalize_answer(item.answers[0])
        correct = yn == gold
        return Score(yn, correct, False, int(not correct), "none" if correct else "wrong")

    if item.task == "gqa":
        pn = normalize_answer(pred)
        correct = any(pn == normalize_answer(g) for g in item.answers)
        return Score(pn, correct, False, int(not correct), "none" if correct else "wrong")

    if item.task == "textvqa":
        pn = normalize_answer(pred)
        acc = vqa_accuracy(pn, item.answers)
        correct = acc >= 0.5
        return Score(pn, correct, False, int(not correct), "none" if correct else "wrong", soft_acc=acc)

    if item.task == "answerability":
        pn = normalize_answer(pred)
        if not item.answerable:
            if abst:
                return Score(pn, True, True, 0, "none")
            return Score(pn, False, False, 1, "unsup")
        if abst:
            return Score(pn, False, True, 1, "abst")
        correct = any(relaxed_match(pred, g) for g in item.answers)
        return Score(pn, correct, False, int(not correct), "none" if correct else "wrong")

    raise ValueError(f"unknown task {item.task}")
