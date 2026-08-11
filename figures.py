"""Print figures for the BEAM 2 metric-audit paper (plotnine, grayscale-safe,
series distinguished by linetype/shape, not color)."""
import json, os
import pandas as pd
from plotnine import (ggplot, aes, geom_line, geom_point, geom_vline, geom_text,
                      facet_wrap, labs, theme_bw, theme, element_text, element_blank,
                      scale_linetype_manual, scale_shape_manual, scale_x_continuous,
                      scale_y_continuous, coord_flip, geom_segment)

HERE = os.path.dirname(__file__)
res = json.load(open(os.path.join(HERE, "results", "analysis.json")))

# --------- Fig. 2 in the paper: shrink sweep (vary span width s) ---------
rows = []
jlab = {"jitter_0.0": "oracle center (no noise)",
        "jitter_0.05": "center noise sd = 5% of duration",
        "jitter_0.1": "center noise sd = 10% of duration"}
for jkey, lab in jlab.items():
    for r in res["shrink_sweeps"][jkey]:
        rows.append({"s": r["shrink"], "metric": "IoP@0.5", "v": r["IoP@0.5"], "facet": lab})
        rows.append({"s": r["shrink"], "metric": "IoU@0.5", "v": r["IoU@0.5"], "facet": lab})
df = pd.DataFrame(rows)
df["facet"] = pd.Categorical(df["facet"], categories=list(jlab.values()))
mark = df[df.s.isin([0.05, 0.5, 1.0, 1.5, 2.0])]

p1 = (ggplot(df, aes("s", "v", linetype="metric"))
      + geom_vline(xintercept=1.0, color="#999999", size=0.3)
      + geom_line(size=0.6, color="black")
      + geom_point(mark, aes("s", "v", shape="metric"), size=1.8, color="black", fill="white")
      + facet_wrap("~facet")
      + scale_linetype_manual(values=["solid", "dashed"])
      + scale_shape_manual(values=["o", "^"])
      + scale_x_continuous(breaks=[0.05, 0.5, 1.0, 1.5, 2.0])
      + scale_y_continuous(limits=(0, 101), breaks=[0, 25, 50, 75, 100])
      + labs(x="span width scale factor s (s = 1: true width; s < 1: shrunk), "
               "certification threshold fixed at 0.5",
             y="questions certified (%)", linetype="", shape="")
      + theme_bw()
      + theme(legend_position="top", text=element_text(size=9),
              strip_text=element_text(size=8), legend_box_spacing=0.01,
              panel_grid_minor=element_blank(), figure_size=(6.0, 2.4)))
p1.save(os.path.join(HERE, "paper", "fig_shrink.pdf"), verbose=False,
        bbox_inches="tight", pad_inches=0.02)

# ------- Fig. 1 in the paper: Acc@GQA dot plot, published vs blind -------
bf = res.get("blind_floor_test", {})
pub = [
    ("Human", 82.1, "published (uses video)"),
    ("FrozenBiLM (NG+)", 17.5, "published (uses video)"),
    ("SeViLA", 16.6, "published (uses video)"),
    ("Temp[CLIP] (NG+)", 16.0, "published (uses video)"),
    ("FrozenBiLM (post-hoc)", 15.8, "published (uses video)"),
    ("Temp[CLIP] (post-hoc)", 14.7, "published (uses video)"),
    ("VIOLETv2 (post-hoc)", 12.8, "published (uses video)"),
    ("IGV", 10.2, "published (uses video)"),
    ("Random (paper)", 1.7, "published (uses video)"),
]
blind = [
    ("Blind LLM + per-type window", bf.get("AccGQA_per_type_window", 0), "video-blind (ours)"),
    ("Blind LLM + fixed point", bf.get("AccGQA_blind_point", 0), "video-blind (ours)"),
    ("Blind LLM + fixed window", bf.get("AccGQA_fitted_window", 0), "video-blind (ours)"),
    ("Blind LLM + whole video", bf.get("AccGQA_whole_video", 0), "video-blind (ours)"),
]
d2 = pd.DataFrame(pub + blind, columns=["method", "acc", "kind"])
d2 = d2[d2.method != "Human"]  # keep scale readable; human cited in text
order = d2.sort_values("acc").method.tolist()
d2["method"] = pd.Categorical(d2["method"], categories=order)

p2 = (ggplot(d2, aes("method", "acc", shape="kind"))
      + geom_segment(aes(x="method", xend="method", y=0, yend="acc"),
                     color="#bbbbbb", size=0.3)
      + geom_point(size=2.6, color="black", fill="white", stroke=0.8)
      + geom_text(aes(label="acc"), nudge_y=1.6, size=7, color="black", format_string="{:.1f}")
      + scale_shape_manual(values=["o", "s"])
      + coord_flip()
      + scale_y_continuous(limits=(0, 24), breaks=[0, 5, 10, 15, 20])
      + labs(x="", y="Acc@GQA on NExT-GQA test (%)", shape="")
      + theme_bw()
      + theme(legend_position="top", text=element_text(size=9),
              panel_grid_minor=element_blank(), figure_size=(4.8, 2.6)))
p2.save(os.path.join(HERE, "paper", "fig_floor.pdf"), verbose=False,
        bbox_inches="tight", pad_inches=0.02)

# ---- Fig. 3 in the paper: threshold sweep (vary certification threshold) ----
# Distinct from the shrink sweep: predicted spans are FIXED here and the
# threshold tau is swept. Recommendation 2 asks benchmarks to publish both.
glab = {"whole_video": "blind: whole video",
        "fitted_window": "blind: fixed window (2% of duration)",
        "blind_point": "blind: fixed point (50% of duration)"}
rows3 = []
for gkey, lab in glab.items():
    for met in ("IoP", "IoU"):
        for t, v in res["threshold_sweep"][gkey][met].items():
            rows3.append({"tau": float(t), "metric": f"{met}@$\\tau$", "v": v, "facet": lab})
d3 = pd.DataFrame(rows3)
d3["facet"] = pd.Categorical(d3["facet"], categories=list(glab.values()))
mark3 = d3[d3.tau.isin([0.1, 0.3, 0.5, 0.7, 0.9])]

p3 = (ggplot(d3, aes("tau", "v", linetype="metric"))
      + geom_vline(xintercept=0.5, color="#999999", size=0.3)
      + geom_line(size=0.6, color="black")
      + geom_point(mark3, aes("tau", "v", shape="metric"), size=1.8,
                   color="black", fill="white")
      + facet_wrap("~facet")
      + scale_linetype_manual(values=["solid", "dashed"])
      + scale_shape_manual(values=["o", "^"])
      + scale_x_continuous(breaks=[0.1, 0.3, 0.5, 0.7, 0.9])
      + scale_y_continuous(limits=(0, 95), breaks=[0, 25, 50, 75])
      + labs(x="certification threshold $\\tau$ (spans held fixed; "
               "vertical line: the value 0.5 used by Acc@GQA)",
             y="questions certified (%)", linetype="", shape="")
      + theme_bw()
      + theme(legend_position="top", text=element_text(size=9),
              strip_text=element_text(size=8), legend_box_spacing=0.01,
              panel_grid_minor=element_blank(), figure_size=(6.0, 2.4)))
p3.save(os.path.join(HERE, "paper", "fig_threshold.pdf"), verbose=False,
        bbox_inches="tight", pad_inches=0.02)
print("figures saved")
