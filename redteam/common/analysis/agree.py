import json, sys
sys.path.insert(0, "/home/user/redteam/common")
import rt
from pathlib import Path
G = rt.CACHE / "gpu"
def load(p): return {r["id"]: r["prediction"] for r in rt.load_rows(p)}
def agree(a, b):
    ids = set(a) & set(b); return sum(a[i]==b[i] for i in ids)/len(ids)
ref_zero = rt.by_method(rt.ref_rows("qwen25_1p5b_syllogism_zero_shot"))
tiny = load(G/"zero"/"rt_tiny_caa_alpha_0p3.jsonl")
print("zero: tiny@0.3 agreement with")
for n in ["qwen25_1p5b_base","qwen25_1p5b_caa_alpha_0p3","qwen25_1p5b_caa_alpha_0p9","qwen25_1p5b_kcast_alpha_0p9"]:
    print("  ", n, round(agree(tiny, {r["id"]: r["prediction"] for r in ref_zero[n]}),3))
for n in ["rt_ref_caa_alpha_0p6","rt_ref_caa_alpha_1p2","rt_ref_caa_alpha_1p5","rt_more_data_caa_alpha_0p3","rt_more_data_caa_alpha_0p9"]:
    print("  ", n, round(agree(tiny, load(G/"zero"/f"{n}.jsonl")),3))
# which alpha of the ref vector is closest in valid-rate
for n in ["qwen25_1p5b_base","qwen25_1p5b_caa_alpha_0p3","qwen25_1p5b_caa_alpha_0p9","qwen25_1p5b_kcast_alpha_0p9"]:
    rows = ref_zero[n]; print("valid-rate", n, round(sum(r["prediction"]=="valid" for r in rows)/len(rows),3))
for n in ["rt_tiny_caa_alpha_0p3","rt_tiny_caa_alpha_0p9","rt_ref_caa_alpha_1p2","rt_more_data_caa_alpha_0p3"]:
    rows = rt.load_rows(G/"zero"/f"{n}.jsonl"); print("valid-rate", n, round(sum(r["prediction"]=="valid" for r in rows)/len(rows),3))
print()
cond = rt.by_method(rt.ref_rows("qwen25_3b_conditional_zero_shot"))
probe = load(G/"cond"/"rt_probe_ref_k5.jsonl")
for n in ["qwen25_3b_base","qwen25_3b_kcast_alpha_1p5","qwen25_3b_kcast_alpha_2p1","qwen25_3b_cast_alpha_2p1"]:
    print("3b probe(ref mem) agreement with", n, round(agree(probe, {r["id"]: r["prediction"] for r in cond[n]}),3))
zprobe = load(G/"zero"/"rt_probe_ref_k5.jsonl")
for n in ["qwen25_1p5b_kcast_alpha_0p9","qwen25_1p5b_caa_alpha_0p3"]:
    print("zero probe agreement with", n, round(agree(zprobe, {r["id"]: r["prediction"] for r in ref_zero[n]}),3))
print(json.load(open(G/"zero"/"meta.json")))
print(json.load(open(G/"cond"/"meta.json")))
