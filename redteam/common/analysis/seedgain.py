import json
from pathlib import Path
R = Path("/home/user/redteam")
pairs = {"qwen25_1p5b_syllogism_zero_shot": ("qwen25_1p5b_base", ["qwen25_1p5b_caa_alpha_0p3"]),
         "qwen25_1p5b_syllogism_few_shot": ("qwen25_1p5b_fewshot_base", ["qwen25_1p5b_fewshot_caa_alpha_m1p2"]),
         "qwen25_3b_conditional_zero_shot": ("qwen25_3b_base", ["qwen25_3b_cast_best", "qwen25_3b_kcast_best"])}
srcs = [("ref(seed0)", R/"reference_scores_test.json")] + [(f"seed{i}", R/f"seeds/seed{i}/scores_test.json") for i in (1,2,3)]
for exp, (b, ms) in pairs.items():
    for m in ms:
        line = []
        for name, p in srcs:
            d = json.loads(p.read_text())
            res = d["experiments"][exp]["results"]; sel = d["metadata"].get("selected_methods", {}).get(exp, {}).get(m, "")
            B, M = res[b], res[m]
            line.append(f"{name}: acc {M['accuracy']-B['accuracy']:+.1f} CE {M['content_effect']-B['content_effect']:+.1f} acc/CE {M['acc_over_ce']-B['acc_over_ce']:+.2f}" + (f" [{sel.split('_alpha_')[-1]}]" if sel else ""))
        print(exp[:30], m, "\n   " + "\n   ".join(line))
