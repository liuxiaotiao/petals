import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]

import sys
PLAN = sys.argv[1] if len(sys.argv) > 1 else "plan_glm47flash_16k_cap10.json"
TITLE = sys.argv[2] if len(sys.argv) > 2 else "GLM-4.7-Flash 每节点 10 层（16-bit，KV cache 16k）：GPU 连线"
OUT = sys.argv[3] if len(sys.argv) > 3 else "fig/glm47flash_cap10_links.png"
TOPO = sys.argv[4] if len(sys.argv) > 4 else "topo_fabric_mbps1.json"
plan = json.load(open(PLAN))
topo = json.load(open(TOPO))
gpu = {n["id"]: n["role"] for n in topo["nodes"]}
COL = {"A30": "#3b6fb6", "RTX6000": "#e08a2c", "T4": "#6f9a6a"}
CH = {"A": "#c0392b", "B": "#7d3c98"}

pos = {}
# groups: nodes less than 0.5 ms apart; laid out G1 top-left, G2 top-right, G3 bottom-right, G4 bottom-left
dly, bwd = {}, {}
for e in topo["edges"]:
    for a_, b_ in ((e["u"], e["v"]), (e["v"], e["u"])):
        dly[a_, b_], bwd[a_, b_] = e["propagation_delay"], e["bandwidth"]
ids, seen, glist = sorted(gpu), set(), []
for i in ids:
    if i in seen: continue
    m = [j for j in ids if j == i or (j not in seen and dly.get((i, j), 99) < 0.5)]
    seen.update(m); glist.append(m)
assert len(glist) == 4, glist
slots = [(0.6, 6.0, 7.2), (9.6, 6.0, 6.0), (9.6, 0.6, 6.0), (0.6, 0.6, 7.2)]
groups = {}
for k, (m, (x, y, w)) in enumerate(zip(glist, slots)):
    w2 = min(w, 1.45 * len(m) + 0.3)
    groups[f"G{k + 1}"] = (m, (x + (w - w2) / 2, y, w2, 3.2))
fig, ax = plt.subplots(figsize=(16.5, 10.5))
ax.set_xlim(-0.2, 16.4); ax.set_ylim(-1.3, 10.6); ax.set_aspect("equal"); ax.axis("off")
centers = {}
for g, (members, (x, y, w, h)) in groups.items():
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.3",
                                fc="#f4f6f8", ec="#9aa4ae", lw=1.4, zorder=1))
    ax.text(x + 0.18, y + h - 0.32, f"{g}（组内约 0.04 ms）", fontsize=11, color="#56606a", va="center")
    centers[g] = (x + w / 2, y + h / 2)
    step = w / len(members)
    for i, n in enumerate(members):
        pos[n] = (x + step * (i + 0.5), y + h / 2 - 0.15)

# group-to-group links: one-way delay and bandwidth range from the topology file
def lab(ga, gb):
    ds = [dly[a_, b_] for a_ in groups[ga][0] for b_ in groups[gb][0]]
    bs = [bwd[a_, b_] / 1000 for a_ in groups[ga][0] for b_ in groups[gb][0]]
    lo, hi = round(min(bs)), round(max(bs))
    return f"{sum(ds) / len(ds):.1f} ms\n" + (f"{lo} Gbps" if lo == hi else f"{lo}–{hi} Gbps")
links = [(a_, b_, lab(a_, b_)) for a_, b_ in
         (("G1", "G2"), ("G1", "G3"), ("G2", "G3"), ("G1", "G4"), ("G2", "G4"), ("G3", "G4"))]
for a, b, lab in links:
    (x1, y1), (x2, y2) = centers[a], centers[b]
    ax.plot([x1, x2], [y1, y2], color="#c9d0d6", lw=7, zorder=0, solid_capstyle="round")
    f = {("G1", "G3"): 0.68, ("G2", "G4"): 0.68}.get((a, b), 0.5)
    mx, my = x1 + (x2 - x1) * f, y1 + (y2 - y1) * f
    ax.text(mx, my, lab, ha="center", va="center", fontsize=10, color="#3d4650",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#c9d0d6"), zorder=3.5)

# which node serves what
role = {}
for tag, c in plan["chains"].items():
    for i, s in enumerate(c["servers"]):
        role[s["node"]] = (tag, s["layers"], i == 0)

for tag, c in plan["chains"].items():
    nodes = [s["node"] for s in c["servers"]]
    for a, b in zip(nodes, nodes[1:]):
        rad = 0.35 if pos[a][1] == pos[b][1] else 0.12
        ax.add_patch(FancyArrowPatch(pos[a], pos[b], connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                                     mutation_scale=18, lw=2.6, color=CH[tag], shrinkA=24, shrinkB=24, zorder=3))

for n, (x, y) in pos.items():
    used = n in role
    ax.add_patch(Circle((x, y), 0.48, fc=COL[gpu[n]] if used else "white", ec=COL[gpu[n]], lw=2.5,
                        ls="-" if used else "--", zorder=4))
    ax.text(x, y + 0.08, n, ha="center", va="center", fontsize=12, weight="bold",
            color="white" if used else COL[gpu[n]], zorder=5)
    ax.text(x, y - 0.2, gpu[n], ha="center", va="center", fontsize=7.5,
            color="white" if used else COL[gpu[n]], zorder=5)
    if used:
        tag, layers, client = role[n]
        ax.text(x, y - 0.8, f"链{tag} 层 {layers}", ha="center", va="center", fontsize=10, color=CH[tag], weight="bold", zorder=6,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=CH[tag], lw=0.8))
        if client:
            ax.text(x, y + 0.72, "client", ha="center", fontsize=9.5, color="white", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.2", fc=CH[tag], ec="none"))
    else:
        ax.text(x, y - 0.78, "空闲", ha="center", fontsize=10, color="#8a939b", zorder=5)

ax.text(0.0, 10.35, TITLE, fontsize=16, weight="bold")
ax.text(0.0, 9.85, f"按拓扑文件 {TOPO} 的节点编号；灰色粗线为组间链路（单向时延 · 带宽范围）", fontsize=10.5, color="#56606a")
legend = [("A30", COL["A30"]), ("RTX6000", COL["RTX6000"]), ("T4", COL["T4"])]
for i, (lab, c) in enumerate(legend):
    ax.add_patch(Circle((0.3 + i * 1.9, -0.55), 0.17, fc=c, ec=c)); ax.text(0.55 + i * 1.9, -0.55, lab, va="center", fontsize=10.5)
ax.annotate("", (7.3, -0.55), (6.4, -0.55), arrowprops=dict(arrowstyle="-|>", color=CH["A"], lw=2.4))
ax.text(7.45, -0.55, f"链A {plan['chains']['A']['tpot_ms']} ms/token", va="center", fontsize=10.5, color=CH["A"])
if "B" in plan["chains"]:
    ax.annotate("", (11.0, -0.55), (10.1, -0.55), arrowprops=dict(arrowstyle="-|>", color=CH["B"], lw=2.4))
    ax.text(11.15, -0.55, f"链B {plan['chains']['B']['tpot_ms']} ms/token", va="center", fontsize=10.5, color=CH["B"])
ax.text(0.0, -1.15, "箭头是层的先后顺序。Petals 里每一跳实际都是 client → 该节点 → client，数据不在服务器之间直接传。",
        fontsize=10, color="#56606a")
fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
