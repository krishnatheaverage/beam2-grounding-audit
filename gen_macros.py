"""Generate paper/macros.tex from results/analysis.json so the paper never
contains a hand-typed number."""
import json, os

HERE = os.path.dirname(__file__)
res = json.load(open(os.path.join(HERE, "results", "analysis.json")))
L = []

def m(name, val, fmt="{:.1f}"):
    L.append(f"\\newcommand{{\\{name}}}{{{fmt.format(val)}}}")

sv, st = res["stats_val"], res["stats_test"]
m("nVal", sv["n"], "{:d}"); m("nTest", st["n"], "{:d}")
m("multiSegTest", st["multi_seg_rate"]); m("multiSegVal", sv["multi_seg_rate"])
m("medAbsLenTest", st["median_abs_len_s"]); m("medRelLenTest", 100 * st["median_rel_len"])
m("meanRelLenTest", 100 * st["mean_rel_len"])

fp = res["fitted_params"]
m("pointP", 100 * fp["point_p"], "{:.0f}")
m("winC", 100 * fp["window_c"], "{:.0f}"); m("winL", 100 * fp["window_l"], "{:.0f}")

for atk, short in (("whole_video", "Whole"), ("fitted_window", "Win"),
                   ("per_type_window", "Type"), ("blind_point", "Point"),
                   ("eps_window_1s", "Eps")):
    a = res["attacks_test"][atk]
    for met, ms in (("mIoP", "MIoP"), ("IoP@0.5", "IoPf"), ("IoP@0.3", "IoPt"),
                    ("mIoU", "MIoU"), ("IoU@0.5", "IoUf")):
        m(f"atk{short}{ms}", a[met])

j = res["jitter_1s"]
m("jitFlip", j["IoP@0.5_decision_flip_pct"]["mean"])
m("jitFlipSd", j["IoP@0.5_decision_flip_pct"]["sd"], "{:.2f}")
m("jitIoPdelta", abs(j["IoP@0.5"]["mean_delta"]), "{:.2f}")

mr = res["matching_rule_multiseg"]
m("ruleMaxIoP", mr["max"]["IoP@0.5"]); m("ruleMeanIoP", mr["mean"]["IoP@0.5"])
m("ruleMinIoP", mr["min"]["IoP@0.5"])

# shrink sweep summary (jitter 5% of duration)
rows = res["shrink_sweeps"]["jitter_0.05"]
at = lambda s: min(rows, key=lambda r: abs(r["shrink"] - s))
m("shrinkIoPfull", at(1.0)["IoP@0.5"]); m("shrinkIoPsmall", at(0.05)["IoP@0.5"])
m("shrinkIoUfull", at(1.0)["IoU@0.5"]); m("shrinkIoUsmall", at(0.05)["IoU@0.5"])
rows0 = res["shrink_sweeps"]["jitter_0.0"]
at0 = lambda s: min(rows0, key=lambda r: abs(r["shrink"] - s))
m("oracleIoPsmall", at0(0.05)["IoP@0.5"]); m("oracleIoUsmall", at0(0.05)["IoU@0.5"])

# threshold operating curves (certification threshold tau, fixed spans)
ts = res["threshold_sweep"]
for atk, short in (("whole_video", "Whole"), ("fitted_window", "Win"),
                   ("per_type_window", "Type"), ("blind_point", "Point")):
    for tau, tag in (("0.50", "five"), ("0.90", "nine"), ("0.05", "lo")):
        m(f"thr{short}IoP{tag}", ts[atk]["IoP"][tau])
        m(f"thr{short}IoU{tag}", ts[atk]["IoU"][tau])

# dual (shrink-closed) certification: IoP >= 0.5 AND IoU >= tau
dc = res["dual_criterion"]
for atk, short in (("whole_video", "Whole"), ("fitted_window", "Win"),
                   ("per_type_window", "Type"), ("blind_point", "Point"),
                   ("eps_window_1s", "Eps")):
    for tau, tag in ((0.1, "one"), (0.3, "three")):
        m(f"dual{short}IoU{tag}", dc[atk][f"IoP0.5_and_IoU{tau:.1f}"])
        m(f"dualGqa{short}{tag}", dc[atk][f"AccGQA_dual_IoU{tau:.1f}"])
best_ground = max(dc[a][f"IoP0.5_and_IoU0.3"] for a in dc)
best_gqa = max(dc[a][f"AccGQA_dual_IoU0.3"] for a in dc)
m("dualBestGround", best_ground); m("dualBestGqa", best_gqa)

# evidence-coverage stratification (blind rules refit under each cap)
cs = {round(e["cap"], 2): e for e in res["coverage_strata"]}
for cap, tag in ((0.05, "five"), (0.10, "ten"), (0.20, "twenty")):
    e = cs[cap]
    m(f"cov{tag}Cap", 100 * e["cap"], "{:.0f}")
    m(f"cov{tag}Ret", e["retained_pct"]); m(f"cov{tag}N", e["n_test"], "{:d}")
    m(f"cov{tag}PointIoPf", e["point_IoPf"]); m(f"cov{tag}Gqa", e["point_AccGQA"])

for split in ("val", "test"):
    bf = res.get(f"blind_floor_{split}")
    if not bf: continue
    S = split.capitalize()
    m(f"blindN{S}", bf["n_scored"], "{:d}"); m(f"blindAcc{S}", bf["blind_acc"])
    m(f"gqaWhole{S}", bf["AccGQA_whole_video"]); m(f"gqaWin{S}", bf["AccGQA_fitted_window"])
    m(f"gqaType{S}", bf["AccGQA_per_type_window"]); m(f"gqaPoint{S}", bf["AccGQA_blind_point"])

# ---- generated tabular bodies (so no table cell is hand-typed) ----
NL = " \\\\\n"

dual_rows = []
for atk, lab in (("whole_video", "Whole video"),
                 ("fitted_window", "Fixed window"),
                 ("per_type_window", "Per-type window"),
                 ("blind_point", "Fixed point"),
                 ("eps_window_1s", "1s window at $p^\\star$")):
    d = dc[atk]
    a = res["attacks_test"][atk]
    g = res[f"blind_floor_test"][f"AccGQA_{atk}"]
    dual_rows.append(
        f"{lab} & {a['IoP@0.5']:.1f} & {d['IoP0.5_and_IoU0.1']:.1f} & "
        f"{d['IoP0.5_and_IoU0.3']:.1f} & {g:.1f} & {d['AccGQA_dual_IoU0.1']:.1f} & "
        f"{d['AccGQA_dual_IoU0.3']:.1f}")
L.append("\\newcommand{\\dualTableBody}{%\n" + NL.join(dual_rows) + " \\\\\n}")

cov_rows = []
for e in [x for x in res["coverage_strata"] if x["cap"] in (0.05,0.10,0.15,0.20,1.01)]:
    cap = "none" if e["cap"] > 1 else f"{100 * e['cap']:.0f}\\%"
    cov_rows.append(
        f"{cap} & {e['n_test']:d} & {e['retained_pct']:.1f} & "
        f"{100 * e['point_p']:.0f}\\% & {e['point_IoPf']:.1f} & {e['point_AccGQA']:.1f}")
L.append("\\newcommand{\\covTableBody}{%\n" + NL.join(cov_rows) + " \\\\\n}")

open(os.path.join(HERE, "paper", "macros.tex"), "w").write("\n".join(L) + "\n")
print(f"wrote {len(L)} macros")
