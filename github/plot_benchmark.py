"""Rebuild the five README figures from saved measurements, without training."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from network_environment import NetworkLoadBalancingEnv


INK, MUTED, GRID = "#132F49", "#4D667D", "#DFE8EF"
BLUE, TEAL, ORANGE = "#2667AE", "#007E76", "#BE561D"
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC",
                        "PingFang SC", "SimHei", "DejaVu Sans"],
    "text.color": INK, "xtick.color": MUTED, "ytick.color": INK,
    "axes.unicode_minus": False, "font.size": 12,
    "axes.spines.left": False, "axes.spines.right": False,
    "axes.spines.top": False, "axes.spines.bottom": False,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True,
})


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def heading(fig, title, note):
    fig.text(.035, .945, title, fontsize=19, weight="bold", va="center")
    fig.text(.035, .874, note, fontsize=12, color=MUTED, va="center")


def save(fig, path):
    fig.savefig(path, facecolor="white", dpi=170)
    plt.close(fig)


def policy_rows(ax, rows):
    ax.set_ylim(len(rows) - .45, -.55)
    ax.set_yticks(range(len(rows)), [r["policy"] for r in rows])
    ax.tick_params(axis="both", pad=9)
    ax.grid(axis="x", color=GRID)
    for label in ax.get_yticklabels():
        if label.get_text() == "DQN":
            label.set_color(TEAL)
            label.set_weight("bold")


def comparison(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.35), sharey=True)
    fig.subplots_adjust(left=.208, right=.97, top=.74, bottom=.095, wspace=.14)
    heading(fig, "路由策略对比", "按平均时延从低到高排列，误差线表示种子间样本标准差。两项指标均为越低越好。")
    metrics = [("avg_latency_ms", "平均端到端时延（ms）", 1, ""),
               ("deadline_miss_rate", "截止时间违约率（%）", 100, "%")]
    colors = [TEAL if r["policy"] == "DQN" else "#8DAAC5" for r in rows]
    for ax, (key, title, scale, unit) in zip(axes, metrics):
        policy_rows(ax, rows)
        values = np.array([float(r[key + "_mean"]) for r in rows]) * scale
        errors = np.array([float(r[key + "_std"]) for r in rows]) * scale
        ax.barh(range(len(rows)), values, height=.54, color=colors,
                xerr=errors, error_kw=dict(ecolor=INK, capsize=3, elinewidth=1.2))
        end = max(max(values + errors), .01)
        ax.set_xlim(0, end * 1.27)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.set_title(title, fontsize=13, loc="left", pad=11, color=INK)
        for i, value in enumerate(values):
            ax.text(value + errors[i] + end * .025, i, f"{value:.2f}{unit}",
                    va="center", color=TEAL if colors[i] == TEAL else INK, fontsize=11)
    save(fig, out / "comparison.png")


def traffic_classes(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.35), sharey=True)
    fig.subplots_adjust(left=.208, right=.97, top=.74, bottom=.095, wspace=.14)
    heading(fig, "不同流量规模下的传输时延", "每条线连接同一策略的平均时延与第 95 百分位时延。左右两图的横轴量程不同。")
    for ax, key, title in zip(axes, ("mice", "elephant"), ("老鼠流", "大象流")):
        policy_rows(ax, rows)
        y = np.arange(len(rows))
        avg = [float(r[key + "_avg_latency_ms_mean"]) for r in rows]
        tail = [float(r[key + "_latency_p95_ms_mean"]) for r in rows]
        ax.hlines(y, avg, tail, color="#BED1DF", lw=3)
        ax.scatter(avg, y, s=56, c=TEAL, label="均值", zorder=3)
        ax.scatter(tail, y, s=44, marker="D", c=ORANGE, label="P95", zorder=3)
        ax.set_xlim(left=0)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_title(title + "（ms）", loc="left", fontsize=13, pad=11, color=INK)
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1.015), ncol=2, fontsize=11,
                  frameon=False, handletextpad=.1, borderaxespad=0, columnspacing=.7)
    save(fig, out / "traffic_class_comparison.png")


def actions(rows, out):
    fig, ax = plt.subplots(figsize=(12, 5.85))
    fig.subplots_adjust(left=.208, right=.958, top=.755, bottom=.105)
    heading(fig, "候选路径的选择频率", "每行合计 100%。动作编号只表示当前流的候选路径索引，不对应固定的物理链路。")
    policy_rows(ax, rows)
    left = np.zeros(len(rows))
    colors = [INK, TEAL, "#749CC9", "#F2B769"]
    for action, color in enumerate(colors):
        values = np.array([float(r[f"action_{action}_ratio_mean"]) for r in rows])
        ax.barh(range(len(rows)), values, left=left, height=.64,
                color=color, label=f"动作 {action}")
        for i, value in enumerate(values):
            if value >= .075:
                ax.text(left[i] + value / 2, i, f"{value:.1%}", va="center",
                        ha="center", fontsize=10.5, color="white" if action < 2 else INK)
        left += values
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), frameon=False, ncol=4, fontsize=11)
    save(fig, out / "action_distribution.png")


def training(history, out):
    # Average over seeds at the same episode index before temporal smoothing.
    by_episode = {}
    for row in history:
        by_episode.setdefault(int(float(row["episode"])), []).append(row)
    x = sorted(by_episode)
    window = min(30, max(1, len(x) // 12))
    fig, axes = plt.subplots(3, 1, figsize=(12, 7.7), sharex=True)
    fig.subplots_adjust(left=.112, right=.963, top=.79, bottom=.095, hspace=.45)
    heading(fig, "DQN 训练过程", f"浅色为各随机种子在同一回合的均值，深色为最近 {window} 回合的移动平均。")
    for ax, (key, name, color) in zip(axes, [
        ("reward", "每步平均奖励", TEAL), ("loss", "Huber 损失", BLUE),
        ("deadline_miss_rate", "截止时间违约率", ORANGE),
    ]):
        y = [np.mean([float(r[key]) for r in by_episode[i]]) for i in x]
        smooth = np.convolve(y, np.ones(window) / window, "valid")
        ax.plot(x, y, color=color, alpha=.24, lw=1)
        ax.plot(x[window - 1:], smooth, color=color, lw=2.2)
        ax.set_title(name, loc="left", fontsize=12, pad=7, color=INK)
        ax.grid(axis="y", color=GRID)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        if key == "deadline_miss_rate":
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlim(0, x[-1])
    axes[-1].set_xlabel("训练回合", labelpad=6, color=MUTED)
    save(fig, out / "training_curve.png")


def topology(config, out):
    """Lay out the simulator's nodes by layer rather than by overlapping x/y."""
    env = NetworkLoadBalancingEnv(config)
    fat = env.topology_name == "fat_tree"
    groups = [("gateway", "网关", "G"), ("core", "核心层", "C"),
              ("aggregation", "汇聚层", "A"), ("edge", "接入层", "E"),
              ("host", "主机", "H")] if fat else [
        ("gateway", "网关", "G"), ("spine", "Spine", "S"),
        ("leaf", "Leaf", "L"), ("host", "主机", "H")]
    fig, ax = plt.subplots(figsize=(12, 6.45))
    fig.subplots_adjust(left=.02, right=.985, bottom=.03, top=.81)
    ax.set(xlim=(-.13, 1.01), ylim=(-.55, len(groups) - .43))
    ax.axis("off")
    name = f"Fat-Tree   /   k = {config.get('k', 4)}" if fat else "Leaf-Spine"
    heading(fig, f"{name}     ·     {len(env.nodes)} 个节点，{len(env.links)} 条链路",
            "灰线为仿真链路，绿色为首尾两台主机之间的一条候选路径。图中编号仅用于示意。")
    flow = env.enqueue_flow(env.host_nodes[0], env.host_nodes[-1], 1)
    route = env.action_candidate_paths(flow)[0]
    pos = {}
    for y, (role, title, prefix) in enumerate(reversed(groups)):
        ids = [node for node, obj in env.nodes.items() if obj.role == role]
        ax.text(-.01, y, f"{title}  × {len(ids)}", va="center", ha="right", fontsize=11)
        for i, node in enumerate(ids):
            x = (i + .5) / len(ids)
            pos[node] = (x, y)
            width = min(.078, .85 / len(ids))
            color = TEAL if node in route else (INK if role != "host" else "#526F8D")
            ax.add_patch(FancyBboxPatch((x - width / 2, y - .175), width, .35,
                         boxstyle="round,pad=0,rounding_size=0.005", facecolor=color,
                         edgecolor="none", zorder=4))
            ax.text(x, y, prefix + str(i + 1), ha="center", va="center",
                    fontsize=10.5, color="white", zorder=5)
    if fat:
        k = len({env.nodes[n].pod for n in env.edge_nodes})
        for i in range(k):
            ax.add_patch(Rectangle((i / k + .005, -.48), 1 / k - .01, 2.8,
                         facecolor="#F1F6FA", edgecolor="none", zorder=0))
            ax.text((i + .5) / k, -.36, f"Pod {i}", color=MUTED, ha="center", fontsize=10)
    for link in env.links.values():
        ax.plot(*zip(pos[link.u], pos[link.v]), color="#B5C8D7", lw=1.25, zorder=1)
    ax.plot(*zip(*(pos[n] for n in route)), color=TEAL, lw=3.0, zorder=3)
    save(fig, out / "topology.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("benchmark"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    src = args.results_dir
    out = args.output_dir or src / "figures"
    meta = json.loads((src / "run_metadata.json").read_text(encoding="utf-8"))
    rows = sorted(read_csv(src / "summary.csv"), key=lambda r: float(r["avg_latency_ms_mean"]))
    history = read_csv(src / "training_history.csv")
    if meta["config"].get("num_candidate_paths", 4) != 4:
        parser.error("These comparison figures require four candidate path slots.")
    out.mkdir(exist_ok=True, parents=True)
    comparison(rows, out)
    traffic_classes(rows, out)
    actions(rows, out)
    training(history, out)
    topology(meta["config"], out)
    print(f"Figures: {out.resolve()}")


if __name__ == "__main__":
    main()
