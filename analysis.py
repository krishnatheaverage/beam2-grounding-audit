"""Annotation-only audit of NExT-GQA grounding metrics (IoP/IoU/Acc@GQA).

Ports the official eval (doc-doc/NExT-GQA code/TempGQA/eval_ground.py) exactly:
  - IoP = intersection / prediction length, IoU standard
  - multi-segment GT: max over segments
  - degenerate point prediction inside GT span => (IoU, IoP) = (0, 1)
  - Acc@GQA = fraction of all located QAs with correct answer AND IoP >= 0.5

Analyses:
  A. GT span statistics (relative length/position, multi-segment rate)
  B. Blind point / fixed-window attack: fit on val, evaluate on test
  C. Shrink sweep on noisy-oracle predictors (metric vs shrink factor)
  D. Annotation-noise floor: +/-1s GT jitter, threshold sweep, matching rule
  E. Blind Acc@GQA floor: join with question-only qwen2.5-7b answers
"""
import csv, json, os, sys
import numpy as np

DATA = os.path.join(os.path.dirname(__file__), "data")
OUT = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)


def load_split(split):
    gt = json.load(open(os.path.join(DATA, f"gsub_{split}.json")))
    rows = list(csv.DictReader(open(os.path.join(DATA, f"{split}.csv"))))
    qa = []
    for r in rows:
        vid, qid = r["video_id"], r["qid"]
        if vid not in gt or qid not in gt[vid]["location"]:
            continue
        qa.append({
            "key": f"{vid}_{qid}", "type": r["type"],
            "duration": float(gt[vid]["duration"]),
            "segs": [(float(a), float(b)) for a, b in gt[vid]["location"][qid]],
        })
    return qa


def tiou_tiop(loc, span):
    """Official get_tIoU port. loc = GT segment, span = prediction."""
    if span[0] == span[1]:
        return (0.0, 1.0) if loc[0] <= span[0] <= loc[1] else (0.0, 0.0)
    inter = min(loc[1], span[1]) - max(loc[0], span[0])
    union = max(loc[1], span[1]) - min(loc[0], span[0])
    iou = inter / union if union > 0 else 0.0
    iop = inter / (span[1] - span[0])
    return max(iou, 0.0), max(iop, 0.0)


def score(qa, preds, rule="max"):
    """preds: dict key -> (s, e). Returns per-question max IoU/IoP arrays."""
    ious, iops = [], []
    for q in qa:
        span = preds[q["key"]]
        vals = [tiou_tiop(loc, span) for loc in q["segs"]]
        if rule == "max":
            ious.append(max(v[0] for v in vals)); iops.append(max(v[1] for v in vals))
        elif rule == "mean":
            ious.append(np.mean([v[0] for v in vals])); iops.append(np.mean([v[1] for v in vals]))
        elif rule == "min":
            ious.append(min(v[0] for v in vals)); iops.append(min(v[1] for v in vals))
    return np.array(ious), np.array(iops)


def metrics(ious, iops):
    return {
        "mIoP": 100 * iops.mean(), "IoP@0.3": 100 * (iops >= 0.3).mean(),
        "IoP@0.5": 100 * (iops >= 0.5).mean(), "mIoU": 100 * ious.mean(),
        "IoU@0.3": 100 * (ious >= 0.3).mean(), "IoU@0.5": 100 * (ious >= 0.5).mean(),
    }


def window_preds(qa, rel_c, rel_l):
    out = {}
    for q in qa:
        d = q["duration"]
        s = max(0.0, (rel_c - rel_l / 2) * d); e = min(d, (rel_c + rel_l / 2) * d)
        out[q["key"]] = (s, e)
    return out


def point_preds(qa, rel_p):
    return {q["key"]: (rel_p * q["duration"],) * 2 for q in qa}


def fit_point(qa, grid=np.arange(0.01, 1.0, 0.01)):
    best, best_p = -1, None
    for p in grid:
        _, iops = score(qa, point_preds(qa, p))
        h = (iops >= 0.5).mean()
        if h > best: best, best_p = h, p
    return best_p, best


def fit_window(qa, objective="IoP@0.5"):
    best, best_cl = -1, None
    for c in np.arange(0.05, 1.0, 0.025):
        for l in list(np.arange(0.02, 0.42, 0.02)) + [0.5, 0.75, 1.0]:
            _, iops = score(qa, window_preds(qa, c, l))
            ious, _ = score(qa, window_preds(qa, c, l)) if objective.startswith("IoU") else (None, None)
            v = (iops >= 0.5).mean() if objective == "IoP@0.5" else iops.mean()
            if v > best: best, best_cl = v, (c, l)
    return best_cl, best


def load_blind(split):
    path = os.path.join(os.path.dirname(__file__), f"qonly_qwen2.5-7b_{split}.jsonl")
    out = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            out[r["key"]] = (r["pred"] == r["gt"])
    return out


def main():
    res = {}
    val, test = load_split("val"), load_split("test")
    print(f"val: {len(val)} located QAs, test: {len(test)}")

    # ---------- A. span statistics ----------
    for name, qa in (("val", val), ("test", test)):
        rel_len = [sum(e - s for s, e in q["segs"]) / q["duration"] for q in qa]
        rel_cen = [((s + e) / 2) / q["duration"] for q in qa for s, e in q["segs"]]
        multi = np.mean([len(q["segs"]) > 1 for q in qa])
        abs_len = [e - s for q in qa for s, e in q["segs"]]
        res[f"stats_{name}"] = {
            "n": len(qa), "multi_seg_rate": 100 * float(multi),
            "median_abs_len_s": float(np.median(abs_len)),
            "median_rel_len": float(np.median(rel_len)),
            "mean_rel_len": float(np.mean(rel_len)),
            "center_quartiles": [float(np.percentile(rel_cen, p)) for p in (25, 50, 75)],
        }
        print(name, res[f"stats_{name}"])

    # ---------- B. blind attacks, fit on val -> eval on test ----------
    p_star, p_val = fit_point(val)
    (c_star, l_star), w_val = fit_window(val)
    print(f"blind point p*={p_star:.2f} (val hit {100*p_val:.1f}%), window c={c_star:.3f} l={l_star:.3f} (val IoP@0.5 {100*w_val:.1f}%)")

    # per-question-type windows
    types = sorted(set(q["type"] for q in val))
    type_windows = {}
    for t in types:
        sub = [q for q in val if q["type"] == t]
        (c, l), v = fit_window(sub)
        type_windows[t] = (c, l)
    def type_window_preds(qa):
        out = {}
        for q in qa:
            c, l = type_windows.get(q["type"], (c_star, l_star))
            d = q["duration"]
            out[q["key"]] = (max(0.0, (c - l / 2) * d), min(d, (c + l / 2) * d))
        return out

    attacks = {
        "whole_video": {q["key"]: (0.0, q["duration"]) for q in test},
        "fitted_window": window_preds(test, c_star, l_star),
        "per_type_window": type_window_preds(test),
        "blind_point": point_preds(test, p_star),
        "eps_window_1s": {q["key"]: (max(0, p_star * q["duration"] - 0.5), min(q["duration"], p_star * q["duration"] + 0.5)) for q in test},
    }
    res["attacks_test"] = {}
    for name, preds in attacks.items():
        m = metrics(*score(test, preds))
        res["attacks_test"][name] = m
        print(f"{name:18s}", {k: round(v, 1) for k, v in m.items()})

    # ---------- C. shrink sweep on noisy oracles ----------
    # noisy oracle: center = GT center + N(0, (j*duration)^2), width = k * GT len; shrink by s
    sweeps = {}
    for j in (0.0, 0.05, 0.1, 0.2):
        rows = []
        for s in np.arange(0.05, 2.01, 0.05):
            preds = {}
            for q in test:
                s0, e0 = q["segs"][0]
                gt_c, gt_l = (s0 + e0) / 2, max(e0 - s0, 0.2)
                c = gt_c + rng.normal(0, j * q["duration"])
                w = gt_l * s
                d = q["duration"]
                preds[q["key"]] = (max(0.0, c - w / 2), min(d, c + w / 2))
            m = metrics(*score(test, preds))
            rows.append({"shrink": float(s), **{k: float(v) for k, v in m.items()}})
        sweeps[f"jitter_{j}"] = rows
    res["shrink_sweeps"] = sweeps
    for j, rows in sweeps.items():
        peak = max(rows, key=lambda r: r["IoP@0.5"])
        full = min(rows, key=lambda r: abs(r["shrink"] - 1.0))
        print(f"{j}: IoP@0.5 at s=1: {full['IoP@0.5']:.1f}, peak {peak['IoP@0.5']:.1f} at s={peak['shrink']:.2f}; IoU@0.5 at s=1 {full['IoU@0.5']:.1f} -> at peak-s {[r for r in rows if r['shrink']==peak['shrink']][0]['IoU@0.5']:.1f}")

    # ---------- D. annotation-noise floor ----------
    # +/-1s uniform jitter on GT boundaries; how much do a fixed predictor's metrics move?
    base_preds = attacks["fitted_window"]
    deltas = {"mIoP": [], "IoP@0.5": [], "mIoU": [], "IoU@0.5": []}
    flip = []
    ious0, iops0 = score(test, base_preds)
    dec0 = iops0 >= 0.5
    for trial in range(20):
        jqa = []
        for q in test:
            segs = []
            for s, e in q["segs"]:
                ds, de = rng.uniform(-1, 1), rng.uniform(-1, 1)
                ns, ne = max(0, s + ds), min(q["duration"], e + de)
                if ne <= ns: ns, ne = s, e
                segs.append((ns, ne))
            jqa.append({**q, "segs": segs})
        ious, iops = score(jqa, base_preds)
        m0, m1 = metrics(ious0, iops0), metrics(ious, iops)
        for k in deltas: deltas[k].append(m1[k] - m0[k])
        flip.append(100 * float((dec0 != (iops >= 0.5)).mean()))
    res["jitter_1s"] = {k: {"mean_delta": float(np.mean(v)), "sd": float(np.std(v))} for k, v in deltas.items()}
    res["jitter_1s"]["IoP@0.5_decision_flip_pct"] = {"mean": float(np.mean(flip)), "sd": float(np.std(flip))}
    print("jitter:", res["jitter_1s"])

    # matching-rule sensitivity (multi-segment only)
    multi_test = [q for q in test if len(q["segs"]) > 1]
    res["matching_rule_multiseg"] = {}
    for rule in ("max", "mean", "min"):
        m = metrics(*score(multi_test, base_preds, rule=rule))
        res["matching_rule_multiseg"][rule] = m
        print(f"rule={rule}", {k: round(v, 1) for k, v in m.items()})

    # threshold sweep for the attacks (certification threshold tau, fixed spans)
    res["threshold_sweep"] = {}
    for name in ("fitted_window", "per_type_window", "blind_point", "whole_video"):
        ious, iops = score(test, attacks[name])
        res["threshold_sweep"][name] = {
            "IoP": {f"{t:.2f}": 100 * float((iops >= t).mean()) for t in np.arange(0.05, 1.0, 0.05)},
            "IoU": {f"{t:.2f}": 100 * float((ious >= t).mean()) for t in np.arange(0.05, 1.0, 0.05)},
        }

    # ---------- E. blind Acc@GQA floor ----------
    for split, qa in (("val", val), ("test", test)):
        blind = load_blind(split)
        done = [q for q in qa if q["key"] in blind]
        if not done:
            continue
        acc = np.array([blind[q["key"]] for q in done])
        row = {"n_scored": len(done), "blind_acc": 100 * float(acc.mean())}
        atk = {
            "whole_video": {q["key"]: (0.0, q["duration"]) for q in done},
            "fitted_window": window_preds(done, c_star, l_star),
            "per_type_window": type_window_preds(done),
            "blind_point": point_preds(done, p_star),
            "eps_window_1s": {q["key"]: (max(0, p_star * q["duration"] - 0.5),
                                          min(q["duration"], p_star * q["duration"] + 0.5)) for q in done},
        }
        for name, preds in atk.items():
            ious, iops = score(done, preds)
            row[f"AccGQA_{name}"] = 100 * float((acc & (iops >= 0.5)).mean())
        res[f"blind_floor_{split}"] = row
        print(f"blind floor {split}:", {k: round(v, 1) if isinstance(v, float) else v for k, v in row.items()})

    # ---------- F. dual (shrink-closed) certification ----------
    # Certify iff IoP >= 0.5 AND IoU >= tau. Measures what a coverage-sensitive
    # second coordinate buys against the same blind grounders.
    blind_test = load_blind("test")
    done_test = [q for q in test if q["key"] in blind_test]
    acc_test = np.array([blind_test[q["key"]] for q in done_test]) if done_test else None
    res["dual_criterion"] = {}
    for name, preds in attacks.items():
        ious, iops = score(test, preds)
        row = {}
        for tau in (0.1, 0.2, 0.3, 0.5):
            row[f"IoP0.5_and_IoU{tau:.1f}"] = 100 * float(((iops >= 0.5) & (ious >= tau)).mean())
        if done_test:
            iousD, iopsD = score(done_test, {q["key"]: preds[q["key"]] for q in done_test})
            for tau in (0.1, 0.2, 0.3, 0.5):
                row[f"AccGQA_dual_IoU{tau:.1f}"] = 100 * float(
                    (acc_test & (iopsD >= 0.5) & (iousD >= tau)).mean())
        res["dual_criterion"][name] = row
        print(f"dual {name:18s}", {k: round(v, 1) for k, v in row.items()})

    # ---------- G. evidence-coverage stratification ----------
    # If a benchmark kept only questions whose evidence covers at most `cap` of
    # the video, how high is the blind floor? Blind rules are REFIT on the val
    # subset under the same cap, then evaluated on the test subset.
    def coverage(q):
        return sum(e - s for s, e in q["segs"]) / q["duration"]

    res["coverage_strata"] = []
    for cap in (0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.01):
        vsub = [q for q in val if coverage(q) <= cap]
        tsub = [q for q in test if coverage(q) <= cap]
        if len(vsub) < 100 or len(tsub) < 100:
            continue
        p_c, _ = fit_point(vsub)
        (cc, lc), _ = fit_window(vsub)
        _, iops_pt = score(tsub, point_preds(tsub, p_c))
        _, iops_win = score(tsub, window_preds(tsub, cc, lc))
        entry = {
            "cap": float(cap), "n_test": len(tsub),
            "retained_pct": 100 * len(tsub) / len(test),
            "point_p": float(p_c), "win_c": float(cc), "win_l": float(lc),
            "point_IoPf": 100 * float((iops_pt >= 0.5).mean()),
            "window_IoPf": 100 * float((iops_win >= 0.5).mean()),
        }
        dsub = [q for q in tsub if q["key"] in blind_test]
        if dsub:
            a = np.array([blind_test[q["key"]] for q in dsub])
            _, ip = score(dsub, point_preds(dsub, p_c))
            _, iw = score(dsub, window_preds(dsub, cc, lc))
            entry["blind_acc"] = 100 * float(a.mean())
            entry["point_AccGQA"] = 100 * float((a & (ip >= 0.5)).mean())
            entry["window_AccGQA"] = 100 * float((a & (iw >= 0.5)).mean())
        res["coverage_strata"].append(entry)
        print("coverage cap", {k: round(v, 2) if isinstance(v, float) else v for k, v in entry.items()})

    res["fitted_params"] = {"point_p": float(p_star), "window_c": float(c_star), "window_l": float(l_star),
                            "type_windows": {t: [float(a), float(b)] for t, (a, b) in type_windows.items()}}
    json.dump(res, open(os.path.join(OUT, "analysis.json"), "w"), indent=1)
    print("saved", os.path.join(OUT, "analysis.json"))


if __name__ == "__main__":
    main()
