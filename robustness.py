"""Exploratory refits and score decomposition. Run after run.py."""
import argparse
import json
from pathlib import Path
from run import Collection, CHECKSUM, GRID, Policy, write_rows, np
from retrieval import tokenize
from verify import records

REPS = 10000


def fixed(y):
    return np.round(y.mean(0), 12).argmax()


def study(ds, root):
    x, y = ds.x, ds.train_scores[:, :, 0]
    z, scores, _, _ = ds.score_split(ds.test, True)
    u = scores[:, :, 0]
    qids = sorted(ds.test)
    ix = np.arange(len(z))
    actual = ds.policy.select(z)
    assert fixed(y) == ds.fixed
    base = records(root / "queries.csv")
    assert qids == [r["qid"] for r in base]
    np.testing.assert_allclose(GRID[actual], [float(r["alpha"]) for r in base])
    np.testing.assert_allclose(u[ix, actual], [float(r["Adaptive_ndcg"]) for r in base])
    # Mark train rows solely by query text. Check the same test queries after refitting.
    tokens = {k: set(tokenize(t.lower())) for k, t in ds.queries.items()}
    def distant(q):
        s = tokens[q]
        return all(5 * len(s & tokens[t]) < 4 * max(1, len(s | tokens[t])) for t in qids)
    keep = np.array([distant(q) for q in sorted(ds.train)])
    # Zeroing complete columns gives the same ridge predictions as dropping them.
    def subset(cols):
        mask = np.zeros(x.shape[1])
        mask[cols] = 1.
        return Policy(x*mask, y).select(z*mask)
    strategies = dict(query_only=subset([0,1,2,3]), gaps_only=subset([5,6]),
                      filtered_fixed=np.full(len(z), fixed(y[keep])),
                      filtered_adaptive=Policy(x[keep], y[keep]).select(z))
    outcomes = {k: u[ix, a] for k, a in strategies.items()}
    delta = u[ix, actual] - u[:, ds.fixed]
    can_gain = u.max(1) - u[:, ds.fixed] > 1e-12
    info = dict(filtered_train=int(keep.sum()), filtered_fixed_weight=float(GRID[fixed(y[keep])]),
                ndcg={k:float(t.mean()) for k,t in outcomes.items()},
                filtered_delta=float((outcomes["filtered_adaptive"]-outcomes["filtered_fixed"]).mean()),
                opportunities=int(can_gain.sum()), losses_without_opportunity=int(((delta < -1e-12) & ~can_gain).sum()),
                contributions=[float(delta[part].sum()/len(delta)) for part in (can_gain,~can_gain)])
    rows = []
    for i,q in enumerate(qids):
        row = dict(qid=q, opportunity=int(can_gain[i]))
        for key in strategies:
            row[key+"_alpha"] = round(float(GRID[strategies[key][i]]),1)
            row[key+"_ndcg"] = outcomes[key][i]
        rows.append(row)
    write_rows(root/"controls.csv",rows)
    # Draw training and test queries independently. Within a draw both systems
    # use identical training rows and identical test rows. Keep indexes frozen.
    rng = np.random.default_rng(912)
    draws = np.empty((REPS, 2))
    for i in range(REPS):
        train = rng.integers(len(x), size=len(x))
        test = rng.integers(len(z), size=len(z))
        a = fixed(y[train])
        b = Policy(x[train], y[train]).select(z[test])
        draws[i] = a, (u[test,b] - u[test,a]).mean()
    info.update(repetitions=REPS, seed=912,
                refit_percentiles=np.percentile(draws[:,1],[2.5,50,97.5]).tolist(),
                fixed_counts=np.bincount(draws[:,0].astype(int),minlength=11).tolist())
    write_rows(root/"refits.csv",[dict(fixed_alpha=round(float(GRID[int(a)]),1),
                                       adaptive_minus_fixed=d) for a,d in draws])
    (root/"robustness.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")
    print(ds.name, info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    for name in CHECKSUM:
        study(Collection(args.cache, name), args.output/name)
