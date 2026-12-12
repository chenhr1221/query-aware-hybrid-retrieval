"""Check the effect of zero BM25 scores in full-list reciprocal rank fusion."""
import argparse
import json
from pathlib import Path
from run import CHECKSUM, REVISION, dataset, np, write_rows
from retrieval import BM25, qrels, order, evaluate, rrf, scale
from verify import records


def run(cache, output, name):
    root = output/name
    docs, queries = dataset(name,cache)
    did = list(docs)
    gold = qrels(cache,name,did,"test")
    with np.load(cache/(name+".npz")) as saved:
        assert saved["did"].tolist() == did and saved["qid"].tolist() == list(queries)
        assert str(saved["revision"]) == REVISION
        matrix = saved["queries"] @ saved["documents"].T
    index = BM25(docs.values())
    pos = {q:i for i,q in enumerate(queries)}
    rows = []
    reciprocal = 1 / (61 + np.arange(len(did)))
    previous = {r["qid"]:r["document_ids"] for r in records(root/"rankings.csv") if r["ranking"]=="RRF"}
    for r in records(root/"queries.csv"):
        q = r["qid"]
        b = index.score(queries[q])
        d = scale(matrix[pos[q]].astype(float))
        full = order(rrf(scale(b),d))[:10]
        assert previous[q] == " ".join(did[i] for i in full)
        lexical = order(b)
        lexical = lexical[b[lexical]>0]
        new = np.zeros(len(did))
        new[order(d)] = reciprocal
        new[lexical] += reciprocal[:len(lexical)]
        top = order(new)[:10]
        ndcg,recall,mrr = evaluate(top,gold[q])
        rows.append(dict(qid=q,positive_bm25=len(lexical),zero_in_full=int((b[full]==0).sum()),
                         document_ids=" ".join(did[i] for i in top),ndcg=ndcg,recall=recall,mrr=mrr,
                         adaptive_minus_positive_rrf=float(r["Adaptive_ndcg"])-ndcg))
    write_rows(root/"rrf_positive.csv",rows)
    delta = np.array([r["adaptive_minus_positive_rrf"] for r in rows])
    ids = np.random.default_rng(2026).integers(0,len(rows),(10000,len(rows)))
    result = {k:float(np.mean([r[k] for r in rows])) for k in ("ndcg","recall","mrr")}
    result.update(no_positive=sum(r["positive_bm25"]==0 for r in rows),
                  under_ten=sum(r["positive_bm25"]<10 for r in rows),
                  affected=sum(r["zero_in_full"]>0 for r in rows),
                  difference=float(delta.mean()),
                  interval=np.percentile(delta[ids].mean(1),[2.5,97.5]).tolist())
    (root/"rrf_positive.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(name,result,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--output", type=Path, default=Path("results"))
    args = p.parse_args()
    for collection in CHECKSUM:
        run(args.cache,args.output,collection)
