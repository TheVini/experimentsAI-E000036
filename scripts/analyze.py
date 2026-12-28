"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}.
Metric: test accuracy (%) after the last epoch, 10 seeds per arm.
Confirmatory (TOST on the difference of means, Welch-Satterthwaite, margin +-1.0 pp, Holm over 2):
  C1: quat_tern - real_half_tern equivalent within +-1.0 pp   (quaternion structure costs nothing at matched parameters, ternary weights)
  C2: quat_tern - real_half equivalent within +-1.0 pp         (quaternion structure plus ternary weights, against the full-precision matched real network)
H1 = C1 and C2 both shown. Exploratory (uncorrected): every other pair, parameters, seconds, divergences."""
import json, math, itertools
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ARMS = ["real_half", "quat", "real_half_tern", "quat_tern"]
MARGIN = 1.0


def load(arm, key="acc"):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[key] for p in sorted((RES / "final").glob(f"{arm}_seed*.json"))], dtype=float)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i]); adj[i] = min(1.0, run)
    return adj


def diff(a, b):
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1) / na, b.var(ddof=1) / nb
    se = math.sqrt(va + vb); df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
    d = a.mean() - b.mean()
    t = stats.t.ppf(0.975, df); t90 = stats.t.ppf(0.95, df)
    p_tost = max(stats.t.sf((d + MARGIN) / se, df), stats.t.cdf((d - MARGIN) / se, df))
    return {"diff": d, "ci95": [d - t * se, d + t * se], "ci90": [d - t90 * se, d + t90 * se], "p_tost": float(p_tost), "se": se, "df": df,
            "d_cohen": d / math.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))}


def main():
    out = {"arms": {}, "confirmatory": {}, "pairs": {}}
    L = ["Test accuracy (%) after the last epoch, 10 seeds per arm", "", "| Arm | Test acc. mean +- std | Params (total / swapped) | Diverged | s / run |", "|---|---|---|---|---|"]
    for a in ARMS:
        x = load(a)
        out["arms"][a] = {"mean": float(x.mean()), "std": float(x.std(ddof=1)), "diverged": int(load(a, "diverged").sum()), "sec": float(load(a, "train_seconds").mean())}
        L.append(f"| {a} | {x.mean():.2f} +- {x.std(ddof=1):.2f} | see §2.2 | {out['arms'][a]['diverged']} | {out['arms'][a]['sec']:.0f} |")
    spec = [("C1", "quat_tern", "real_half_tern"), ("C2", "quat_tern", "real_half")]
    cs = {n: diff(load(a), load(b)) for n, a, b in spec}
    adj = holm(np.array([cs[n]["p_tost"] for n, _, _ in spec]))
    L += ["", f"Confirmatory contrasts: TOST within +-{MARGIN} pp, Holm over 2", "", "| Contrast | Difference [95% CI] (pp) | 90% CI | TOST p | p (Holm) | Equivalent? |", "|---|---|---|---|---|---|"]
    for i, (n, a, b) in enumerate(spec):
        c = cs[n]; c["p_holm"] = float(adj[i]); c["equivalent"] = bool(adj[i] < 0.05)
        out["confirmatory"][n] = {"a": a, "b": b, **c}
        L.append(f"| {n}: {a} - {b} | {c['diff']:+.2f} [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}] | [{c['ci90'][0]:+.2f}, {c['ci90'][1]:+.2f}] | {c['p_tost']:.3g} | {adj[i]:.3g} | {'yes' if adj[i] < 0.05 else 'no'} |")
    h1 = bool(all(adj < 0.05)); out["h1"] = h1
    L += ["", "H1 (C1 and C2 both equivalent): " + ("**supported**" if h1 else "**not supported**"), "", "Exploratory (uncorrected): difference of means [95% CI] in pp, Welch", "", "| Pair | Difference [95% CI] | d |", "|---|---|---|"]
    for a, b in itertools.combinations(ARMS, 2):
        c = diff(load(a), load(b)); out["pairs"][f"{a}-{b}"] = c
        L.append(f"| {a} - {b} | {c['diff']:+.2f} [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}] | {c['d_cohen']:+.2f} |")
    tune = {}
    for p in (RES / "tune").glob("*_trial*.json"):
        j = json.loads(p.read_text(encoding="utf-8")); tune.setdefault(j["arm"], []).append(j["acc"])
    out["tuning"] = {k: {"best_val": max(v), "median_val": float(np.median(v)), "trials": len(v)} for k, v in sorted(tune.items())}
    L += ["", "Tuning (mean validation accuracy of 3 tuning seeds): " + "; ".join(f"{k} best {v['best_val']:.2f}, median {v['median_val']:.2f}" for k, v in out["tuning"].items())]
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
