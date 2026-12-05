"""Plot empirical outcomes, frozen predictions, and paired old/new critic supervision."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt, ticker
from matplotlib.lines import Line2D
import numpy as np


def draw(data, output):
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    else:
        plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    styles = {
        "new": dict(color="#007c70", lw=2.15),
        "old": dict(color="#c16828", lw=1.65, ls="--"),
        "prediction": dict(color="#596ab0", lw=1.6, ls=":"),
    }
    ink = "#263344"
    fig, axes = plt.subplots(
        4, 2, figsize=(11.4, 10.2), gridspec_kw={"width_ratios": [1.65, 1]}
    )
    fig.subplots_adjust(
        left=0.078, right=0.973, top=0.815, bottom=0.077, hspace=0.61, wspace=0.20
    )
    fig.text(
        0.078,
        0.96,
        "换成分布自举后，碎心峰还剩多少？",
        fontsize=21,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.078,
        0.924,
        "R450 纯 PPO  ·  同一批 1,024 条续打  ·  每个起点 256 条  ·  战斗 λ = 0.95，上层价值 λ = 0.985",
        fontsize=10,
        color=ink,
    )
    handles = [Line2D([0], [0], marker="o", lw=0, color=ink, label="实际回报")]
    for key, name in (
        ("old", "旧标签（标量自举）"),
        ("new", "新标签（分布自举）"),
        ("prediction", "起点价值头预测"),
    ):
        handles.append(Line2D([0], [0], label=name, **styles[key]))
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.07, 0.915),
        ncols=4,
        frameon=False,
        fontsize=9.5,
    )
    fig.text(
        0.078,
        0.848,
        "全回报范围  /  每档概率，共用纵轴",
        fontsize=11,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.635,
        0.848,
        "碎心附近  /  仅放大标签与预测，各行纵轴不同",
        fontsize=10,
        weight="bold",
        color=ink,
    )
    for i, (case, (left, right)) in enumerate(
        zip(data["results"].values(), axes, strict=True)
    ):
        x = np.array(case["centers"])
        near = case["near_win"]
        ref = case["win_target"]
        for ax in (left, right):
            ax.axvspan(ref - 0.1, ref + 0.1, color="#e2f3ed", zorder=0)
            ax.grid(axis="y", color="#d9e0e3", lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color("#c3ccd3")
            ax.tick_params(labelsize=8, length=2.5, color="#93a1ac")
            for key in ("old", "prediction", "new"):
                ax.plot(x, case[key], **styles[key])
        y = np.array(case["actual"])
        nz = y > 0
        left.vlines(x[nz], 0, y[nz], color=ink, lw=1.25)
        left.scatter(x[nz], y[nz], color=ink, s=18, zorder=5)
        left.set(
            xlim=(case["edges"][0], case["edges"][-1]),
            ylim=(0, 0.88),
            xticks=[0, 0.25, 0.5, 0.75, 1, 1.5, 2],
            yticks=[0, 0.2, 0.4, 0.6, 0.8],
        )
        left.yaxis.set_major_formatter(ticker.PercentFormatter(1, decimals=0))
        left.set_title(
            f"{chr(65 + i)}   F{case['floor']}  ·  生命 {case['hp']}/{case['max_hp']}  ·  碎心 {round(256 * near['actual'])}/256",
            fontsize=10,
            weight="bold",
            color=ink,
            loc="left",
            pad=4,
        )
        left.text(
            0.98,
            0.87,
            f"实际 {near['actual']:.2%}",
            transform=left.transAxes,
            ha="right",
            color=ink,
            fontsize=9,
        )
        right.set(xlim=(0.82, 1.18), xticks=[0.85, 0.90, 0.95, 1, 1.05, 1.10, 1.15])
        right.set_ylim(
            0,
            1.18
            * max(
                np.max(np.array(case[key])[(x >= 0.81) & (x <= 1.2)]) for key in styles
            ),
        )
        right.yaxis.set_major_locator(ticker.MaxNLocator(4))
        right.yaxis.set_major_formatter(ticker.PercentFormatter(1, decimals=1))
        right.set_title(
            f"碎心区间的新标签概率   {near['new']:.2%}",
            fontsize=10,
            color=styles["new"]["color"],
            loc="left",
            pad=4,
        )
        if i == 3:
            for ax in (left, right):
                ax.set_xlabel("从起点到终局的剩余回报", fontsize=9)
    fig.text(
        0.078,
        0.018,
        "浅绿带为实际碎心回报 ±0.1。曲线和黑点均按原价值头的 64 档绘制。区间概率为带内各档之和。",
        fontsize=9,
        color=ink,
    )
    fig.savefig(output, dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    draw(json.loads(args.data.read_bytes()), args.output)
