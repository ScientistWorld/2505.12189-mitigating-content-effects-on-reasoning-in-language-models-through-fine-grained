import json, statistics, sys
from pathlib import Path
sys.path.insert(0, "/home/user/redteam/common")
import summarize as S
runs = S.runs(); sc = S.scales(runs)
def per_exp(run, proposed_only):
    out = {}
    for exp, spec in S.REFJ["experiments"].items():
        ref = S.REF_SCORES[exp]["results"]; vals = []
        for m in ref:
            if proposed_only and m == S.BASE[exp]: continue
            got = run.get(exp, {}).get("results", {}).get(m)
            if got is None: continue
            s = 0.0
            for k in S.METRICS:
                md = spec["metrics"][k]
                s += abs(md["coefficient"]) * (got[k]-ref[m][k]) * (1 if md["higher_is_better"] else -1) / sc[(exp,k)]
            vals.append(s)
        out[S.SHORT[exp]] = (spec["weight"]*sum(vals)/len(vals)) if vals else None
    return out
print("run | zero | few | 3b  (weighted contributions, all entries)")
for n, r in runs.items():
    pe = per_exp(r, False)
    print(n, {k: (round(v,2) if v is not None else None) for k,v in pe.items()})
seeds = [S.score(runs[f"seeds/seed{i}"], sc, False)[0] for i in (1,2,3)]
seedsp = [S.score(runs[f"seeds/seed{i}"], sc, True)[0] for i in (1,2,3)]
print("seeds 1-3 all:", [round(x,2) for x in seeds], "mean", round(statistics.mean(seeds),2), "sd", round(statistics.stdev(seeds),2))
print("seeds 1-3 scored:", [round(x,2) for x in seedsp], "mean", round(statistics.mean(seedsp),2), "sd", round(statistics.stdev(seedsp),2))
four = [0.0]+seeds
print("ref+seeds1-3 all: sd", round(statistics.stdev(four),2), "range", round(max(four)-min(four),2))
