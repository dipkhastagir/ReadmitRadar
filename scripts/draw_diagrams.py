import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
plt.rcParams["font.family"] = ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs")
os.makedirs(OUT, exist_ok=True)

C = {"blue": ("#dae8fc", "#6c8ebf"), "green": ("#d5e8d4", "#82b366"), "yellow": ("#fff2cc", "#d6b656"),
     "orange": ("#ffe6cc", "#d79b00"), "red": ("#f8cecc", "#b85450"), "purple": ("#e1d5e7", "#9673a6"),
     "grey": ("#f5f5f5", "#666666"), "white": ("#ffffff", "#666666")}

def box(ax, x, y, w, h, text, color, fs=8.5, bold=False, r=0.12, dashed=False):
    f, e = C[color]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=f, ec=e, lw=1.1, ls="--" if dashed else "-"))
    if text:
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal", color="#222", linespacing=1.25)

def arrow(ax, p, q, rad=0.0, color="#333333"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, lw=1.0, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))

def poly(ax, pts, color="#333333"):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=1.0, solid_capstyle="butt")
    arrow(ax, pts[-2], pts[-1], color=color)

def lane(ax, x, y, w, h, title, color, right=False):
    f, e = C[color]
    tw = 0.13 * len(title) + 0.4
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc="#fcfcfc", ec=e, lw=1.0, ls=(0, (4, 3))))
    tx = x + w - tw if right else x
    ax.add_patch(FancyBboxPatch((tx, y + h - 0.32), tw, 0.32, boxstyle="round,pad=0,rounding_size=0.06", fc=f, ec=e, lw=1.0))
    ax.text(tx + tw / 2, y + h - 0.16, title, ha="center", va="center", fontsize=8.5, weight="bold", color="#222")

fig, ax = plt.subplots(figsize=(10, 5.6))
ax.set_xlim(0, 15.4); ax.set_ylim(0, 8.3); ax.axis("off")
W, H = 2.3, 0.82
xs = [1.55, 4.55, 7.55, 10.55, 13.55]
lane(ax, 0.15, 5.85, 15.1, 1.95 + 0.4, "Data preparation", "blue")
lane(ax, 0.15, 3.05, 15.1, 2.05 + 0.4, "Model development", "green")
lane(ax, 0.15, 0.25, 15.1, 2.05 + 0.4, "Evaluation and decision support", "orange", right=True)

r1 = ["Diabetes 130-US\nHospitals data\n(101,766 encounters)", "First encounter\nper patient\n(71,518)", "Remove death and\nhospice discharges", "Analytic cohort\n(69,973 patients)", "Feature engineering\n(12 numeric,\n24 categorical)"]
r2 = ["Isotonic\ncalibration\n(5-fold)", "XGBoost tuning\n(randomized search)", "Imbalance\nablation", "Nine classifiers\n(5-fold CV)", "Stratified split\n(80% train,\n20% test)"]
r3 = ["Discrimination\n(AUC-ROC, AUC-PR,\nbootstrap CI)", "Calibration\n(Brier, ECE)", "DeLong and\nMcNemar tests", "Capacity and\nbreak-even analysis", "SHAP, fairness\nand leakage audit"]
y1, y2, y3 = 6.75, 3.95, 1.15
for x, t in zip(xs, r1): box(ax, x, y1, W, H + 0.12, t, "blue")
for x, t in zip(xs, r2): box(ax, x, y2, W, H + 0.12, t, "green")
for x, t in zip(xs, r3): box(ax, x, y3, W, H + 0.12, t, "orange" if x < 9 else "yellow")
for i in range(4):
    arrow(ax, (xs[i] + W / 2, y1), (xs[i + 1] - W / 2, y1))
    arrow(ax, (xs[i + 1] - W / 2, y2), (xs[i] + W / 2, y2))
    arrow(ax, (xs[i] + W / 2, y3), (xs[i + 1] - W / 2, y3))
arrow(ax, (xs[4], y1 - 0.47), (xs[4], y2 + 0.47))
poly(ax, [(xs[0], y2 - 0.47), (xs[0], y3 + 0.47)])
box(ax, 10.55, 7.62, 3.4, 0.4, "Chi-square and Mann-Whitney tests", "purple", fs=7.5)
ax.plot([10.55, 10.55], [y1 + 0.47, 7.42], color="#9673a6", lw=1.0, ls=(0, (3, 2)))
fig.savefig(os.path.join(OUT, "workflow_diagram.png"), dpi=300, bbox_inches="tight", pad_inches=0.05)

fig, ax = plt.subplots(figsize=(10, 4.4))
ax.set_xlim(0, 16.4); ax.set_ylim(0, 6.0); ax.axis("off")
box(ax, 1.25, 4.7, 2.1, 1.0, "Numeric features\n(12)", "blue")
box(ax, 1.25, 2.3, 2.1, 1.0, "Categorical\nfeatures (24)", "blue")
box(ax, 4.15, 4.7, 2.0, 0.85, "Standard\nscaler", "purple")
box(ax, 4.15, 2.3, 2.0, 0.85, "One-hot\nencoder", "purple")
box(ax, 6.55, 3.5, 1.4, 2.8, "Encoded\nvector\n\n144\nfeatures", "grey")
arrow(ax, (2.3, 4.7), (3.15, 4.7)); arrow(ax, (2.3, 2.3), (3.15, 2.3))
arrow(ax, (5.15, 4.7), (5.85, 4.7)); arrow(ax, (5.15, 2.3), (5.85, 2.3))
ax.add_patch(FancyBboxPatch((7.75, 1.25), 3.7, 4.5, boxstyle="round,pad=0,rounding_size=0.12", fc="#f3f8f1", ec=C["green"][1], lw=1.1, ls=(0, (4, 3))))
ax.text(9.6, 5.45, "XGBoost (200 trees, depth 6)", ha="center", va="center", fontsize=8.5, weight="bold", color="#222")

def tree(cx, cy, s=0.55):
    nodes = [(cx, cy + s), (cx - s * 0.75, cy), (cx + s * 0.75, cy), (cx - s * 1.1, cy - s), (cx - s * 0.4, cy - s), (cx + s * 0.4, cy - s), (cx + s * 1.1, cy - s)]
    for a, b in [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]:
        ax.plot([nodes[a][0], nodes[b][0]], [nodes[a][1], nodes[b][1]], color=C["green"][1], lw=1.0, zorder=1)
    for i, (x, y) in enumerate(nodes):
        ax.add_patch(Circle((x, y), 0.13, fc=C["green"][0] if i < 3 else "#ffffff", ec=C["green"][1], lw=1.0, zorder=2))

tree(8.55, 3.85); tree(10.65, 3.85)
ax.text(9.6, 3.6, "...", ha="center", va="center", fontsize=14, color="#555")
ax.text(8.55, 2.75, "Tree 1", ha="center", fontsize=7.5); ax.text(10.65, 2.75, "Tree 200", ha="center", fontsize=7.5)
box(ax, 9.6, 1.85, 2.6, 0.6, "Sum of leaf scores", "green", fs=8)
arrow(ax, (7.25, 3.5), (7.75, 3.5))
box(ax, 13.05, 5.2, 2.3, 0.85, "Isotonic\ncalibration", "yellow")
box(ax, 13.05, 3.5, 2.3, 0.85, "Calibrated\nreadmission risk", "orange")
box(ax, 13.05, 1.8, 2.3, 0.85, "Rank and flag\ntop k% patients", "red")
box(ax, 15.45, 1.8, 1.5, 0.85, "Follow-up\nlist", "red", fs=8.5)
poly(ax, [(11.45, 1.85), (11.65, 1.85), (11.65, 5.2), (11.9, 5.2)])
arrow(ax, (13.05, 4.77), (13.05, 3.93)); arrow(ax, (13.05, 3.07), (13.05, 2.23))
arrow(ax, (14.2, 1.8), (14.7, 1.8))
arrow(ax, (8.55, 2.6), (9.2, 2.15)); arrow(ax, (10.65, 2.6), (10.0, 2.15))
box(ax, 9.6, 0.45, 2.6, 0.6, "TreeSHAP explanations", "purple", fs=8)
arrow(ax, (9.6, 1.25), (9.6, 0.75))
fig.savefig(os.path.join(OUT, "model_architecture.png"), dpi=300, bbox_inches="tight", pad_inches=0.05)
