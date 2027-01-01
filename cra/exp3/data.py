"""Inputs of Experiment 3: POPE cells of Exp 1, and the chance that random pruning hits the object of a question."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from cra.analysis.g0_corrected import Cell
from cra.exp2.data import BadCell, config_name, merged_dir, read_cell
from cra.models.operators import keep_count
from cra.utils.chunkstore import unpack_ragged
from cra.utils.seeding import item_rng

FULL = ("identity", 1.0)


def configs(pre: dict) -> list[tuple[str, float]]:
    return [(op, float(b)) for b in pre["budgets"] for op in pre["operators"]]


def kept_share(recs: list[dict]) -> np.ndarray:
    """Share of the object's tokens that is kept; NaN for an absent object and for an object without a mask."""
    return np.array([np.nan if r.get("obj_kept_frac") is None else r["obj_kept_frac"] for r in recs], float)


def present(recs: list[dict]) -> np.ndarray:
    return np.array([r["gold"][0] == "yes" for r in recs])


def load(mdir: Path, cfg: tuple[str, float], pre: dict) -> Cell:
    """One cell with its hidden states. `check` has looked at the records before."""
    return Cell(merged_dir(mdir, pre["task"], cfg).parent, pre["n_items"].get(pre["task"]))


def check(mdir: Path, pre: dict) -> list[str]:
    """Every problem of one model, without a hidden state and without a score. The record checks are those of Exp 2: right model, operator and
    budget, same questions as at full budget, not a copied and not a smoke cell."""
    out, full = [], None
    for cfg in [FULL, *configs(pre)]:
        try:
            recs = read_cell(mdir, pre["task"], cfg, pre, full)
            full = recs if full is None else full
        except BadCell as e:
            out.append(str(e))
            continue
        if not (merged_dir(mdir, pre["task"], cfg) / "arrays.npz").exists():
            out.append(f"{mdir.name}/{config_name(cfg)}: no arrays.npz (the hidden states)")
        elif cfg[0] == "random":  # the draws of test 2: each kept share must follow from its mask and its seed
            cov, tol = coverage(mdir, cfg, pre), float(pre["kept_share_tolerance"])
            pairs = [(r["item_id"], s) for r, s in zip(recs.values(), kept_share(list(recs.values())), strict=True) if np.isfinite(s)]
            wrong = [i for i, s in pairs if cov[i].size == 0 or abs(drawn_share(cov[i], i, cfg[1]) - s) > tol]
            if wrong:
                out.append(f"{mdir.name}/{config_name(cfg)}: {len(wrong)} kept shares do not follow from the mask and the seed, e.g. {wrong[0]}")
        k = kept_share(list(recs.values()))
        if np.isfinite(k).sum() < 0.9 * present(list(recs.values())).sum():
            out.append(f"{mdir.name}/{config_name(cfg)}: fewer than 90% of the present objects have a kept share")
    return out


# ------------------------------------------------------------------- the lucky and unlucky draws of random pruning
def coverage(mdir: Path, cfg: tuple[str, float], pre: dict) -> dict[str, np.ndarray]:
    """How much of each image token the object covers, by item id (empty for a question without a mask)."""
    with np.load(merged_dir(mdir, pre["task"], cfg) / "arrays.npz", allow_pickle=False) as z:
        parts = unpack_ragged(z["rg_cov"], z["rg_cov__off"])
        return {str(i): c.astype(np.float64) for i, c in zip(z["item_ids"], parts, strict=True)}


def drawn_share(cov: np.ndarray, item_id: str, budget: float) -> float:
    """The kept share, from the mask and the seed of the draw (the rule of cra.models.operators.op_random)."""
    kept = item_rng("random-drop", item_id).permutation(cov.size)[:keep_count(budget, cov.size)]
    return float(cov[kept].sum() / cov.sum())


def outcome(share: np.ndarray, budget: float, pre: dict) -> np.ndarray:
    """1 unlucky, 0 lucky, -1 in between. Random pruning keeps `budget` of every object on average."""
    eps = 1e-3  # masks are stored in half precision: exactly half of an object must count as half
    return np.where(share <= float(pre["lost_share"]) * budget + eps, 1, np.where(share >= budget - eps, 0, -1))


def chance_unlucky(cov: np.ndarray, budget: float, pre: dict, rng: np.random.Generator) -> float:
    """P(unlucky | unlucky or lucky) for this object under new random draws. It depends only on the size and the shape of the object, and once
    it is known the real outcome is independent of everything that was there before the draw: picture, object, question."""
    c, n, draws = cov[cov > 0] / cov.sum(), cov.size, int(pre["chance_draws"])
    hit = rng.hypergeometric(c.size, n - c.size, keep_count(budget, n), size=draws)  # how many of the object's tokens are kept
    order = np.argsort(rng.random((draws, c.size)), axis=1)                          # which ones
    share = (c[order] * (np.arange(c.size) < hit[:, None])).sum(1)
    o = outcome(share, budget, pre)
    return float(((o == 1).sum() + 0.5) / ((o >= 0).sum() + 1.0))
