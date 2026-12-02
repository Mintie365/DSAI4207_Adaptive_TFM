"""Render the verified CLINC150 Stage 2 results as figures and a Chinese report."""
from pathlib import Path
import os

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / "cache/matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate import BASELINES, BANKING, NEW, OLD, STRATEGIES, sha
from src.utils import read_json, write_json

METHODS = ("fixed_similar", "fixed_diverse", "fixed_balanced", *OLD, *NEW, "oracle")
NAMES = dict(zip(METHODS, ("Similar", "Diverse", "Balanced", "LR + Likelihood",
                           "TabPFN-v2 + Likelihood", "LR + Ground Truth",
                           "TabPFN-v2 + Ground Truth", "Oracle")))
SPLITS = {"meta_training": "Meta-training", "meta_training_oof": "Meta-training OOF",
          "validation": "Validation", "test": "Test"}
COLORS = ("#778198", "#419b89", "#33567e", "#b07d21", "#dfad45", "#934f63", "#cc627e", "#222b3f")
ACCENT = ("#33567e", "#bf627e")


def pct(x):
    return "—" if pd.isna(x) else f"{100*x:.2f}%"


def pp(x):
    return "—" if pd.isna(x) else f"{100*x:+.3f}"


def dec(x, digits=3):
    return "—" if pd.isna(x) else f"{x:.{digits}f}"


def sci(x):
    return "—" if pd.isna(x) else f"{x:.3g}"


def pval(x):
    return "—" if pd.isna(x) else f"{x:.4g}"


def ci(low, high):
    return f"[{pp(low)}, {pp(high)}]"


def md_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
                      *("| " + " | ".join(str(x) for x in row) + " |" for row in rows)])


def save(fig, filename):
    fig.savefig(HERE / "figures" / filename, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def axes_row(n, figsize):
    fig, axes = plt.subplots(1, n, figsize=figsize, layout="constrained")
    for ax in np.atleast_1d(axes):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", linewidth=.5, alpha=.25)
        ax.set_axisbelow(True)
    return fig, np.atleast_1d(axes)


def figures(pairs, patterns, likelihood, oof, reliability, selectors):
    (HERE / "figures").mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, (ax,) = axes_row(1, (8.4, 3.9))
    classes = ["000", "001", "010", "011", "100", "101", "110", "111"]
    width = .25
    for j, split in enumerate(("meta_training", "validation", "test")):
        b = patterns.xs(split).loc[classes]
        ax.bar(np.arange(8) + (j - 1) * width, 100 * b.proportion, width, color=COLORS[j], label=SPLITS[split])
    ax.set_xticks(np.arange(8), classes)
    ax.set(ylabel="Queries (%)", title="Greedy correctness patterns in Similar / Diverse / Balanced order")
    ax.legend(frameon=False)
    save(fig, "correctness_patterns.png")

    fig, (ax, bx) = axes_row(2, (9.8, 3.65))
    gap = "top_two_log_likelihood_margin"
    for class_n, color in enumerate(COLORS[:4]):
        values = np.sort(likelihood.loc[likelihood.n_correct.eq(class_n), gap])
        ax.step(np.maximum(values, 1e-8), (np.arange(len(values)) + 1) / len(values), where="post",
                label=f"{class_n} correct · {len(values):,}", color=color)
    ax.set(xscale="log", xlabel="Top-two log-likelihood gap (zeros plotted at $10^{-8}$)", ylabel="Empirical CDF")
    ax.legend(frameon=False)
    name = "best_correct_minus_best_incorrect_log_likelihood"
    for count, color in [(1, ACCENT[0]), (2, ACCENT[1])]:
        values = np.sort(likelihood.loc[likelihood.n_correct.eq(count), name])
        bx.step(values, (np.arange(len(values)) + 1) / len(values), where="post",
                label=f"{count} correct", color=color)
    bx.axvline(0, color="#777777", linestyle=":", linewidth=1)
    bx.set(xlabel="Best correct score − best incorrect score", ylabel="Empirical CDF")
    bx.legend(frameon=False)
    save(fig, "likelihood_margins.png")

    fig, axes = axes_row(2, (8.8, 3.6))
    for i, (method, ax) in enumerate(zip(NEW, axes)):
        for j, (fold, label) in enumerate((("pooled", "All queries"), ("informative", "Informative only"))):
            v = oof.loc[(method, fold)].loc[list(STRATEGIES)]
            ax.bar(np.arange(3) + (j - .5) * .31, v.roc_auc, .31, color=ACCENT[j], label=label)
        ax.axhline(.5, color="#777777", linestyle=":", linewidth=1)
        ax.set(xticks=np.arange(3), xticklabels=[s.title() for s in STRATEGIES], ylim=(0, 1),
               ylabel="ROC-AUC", title=NAMES[method])
        if i == 0:
            ax.legend(frameon=False, loc="lower left")
    save(fig, "oof_roc_auc.png")

    fig, axes = axes_row(2, (8.8, 3.65))
    for ax, method in zip(axes, NEW):
        for strategy, color in zip(STRATEGIES, COLORS[:3]):
            bins = reliability.loc[reliability.method.eq(method) & reliability.strategy.eq(strategy) &
                                   reliability.fold.eq("pooled") & reliability.n.gt(0)]
            ax.plot(bins.mean_probability, bins.observed_frequency, marker="o", markersize=3,
                    color=color, label=strategy.title())
        ax.plot([0, 1], [0, 1], ":", linewidth=1, color="#777777")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Estimated probability", ylabel="Observed accuracy",
               title=NAMES[method])
    axes[0].legend(frameon=False, loc="lower right")
    save(fig, "oof_calibration.png")

    fig, axes = axes_row(2, (10, 3.9))
    offsets = [-.13, .13]
    for ax, base in zip(axes, BASELINES):
        for j, split in enumerate(("validation", "test")):
            rows = pairs.loc[(split, f"fixed_{base}"), :].loc[list((*OLD, *NEW))]
            center = 100 * rows.accuracy_difference.to_numpy()
            spread = np.array([center - 100 * rows.accuracy_ci_low, 100 * rows.accuracy_ci_high - center])
            ax.errorbar(center, np.arange(len(rows)) + offsets[j], xerr=np.maximum(0, spread),
                        fmt="o", markersize=4, capsize=3, color=ACCENT[j], label=SPLITS[split])
        ax.axvline(0, color="#777777", linestyle=":", linewidth=1)
        ax.set(yticks=np.arange(4), yticklabels=[NAMES[m] for m in (*OLD, *NEW)],
               xlabel="Accuracy difference (percentage points)", title=f"Versus fixed {base.title()}")
        ax.invert_yaxis()
    axes[0].legend(frameon=False, loc="best")
    save(fig, "paired_adaptive_gains.png")

    fig, axes = axes_row(2, (8.8, 3.6))
    for method, ax in zip(NEW, axes):
        for split, color in zip(("meta_training_oof", "validation", "test"), COLORS):
            selected = selectors.loc[selectors.split.eq(split) & selectors.method.eq(method), "strategy_probability_margin"]
            v = np.sort(selected)
            ax.step(100 * v, (np.arange(len(v)) + 1) / len(v), where="post", color=color, label=SPLITS[split])
        ax.set(xlabel="Top-two correctness probability gap (pp)", ylabel="Empirical CDF", title=NAMES[method])
    axes[0].legend(frameon=False)
    save(fig, "strategy_probability_margins.png")


def main():
    verification_path = HERE / "verification.json"
    verify = read_json(verification_path)
    assert verify["numerical_evaluation_complete"]
    alignment = read_json(HERE / "likelihood_correctness_alignment.json")
    sealed = read_json(HERE / "selector_predictions_seal.json")
    assert sha(HERE / "selector_predictions.csv") == sealed["sha256"]
    metrics = {s: pd.read_csv(HERE / f"{s}_metrics.csv").set_index("method") for s in ("validation", "test")}
    pairs = pd.read_csv(HERE / "paired_comparisons.csv").set_index(["split", "reference", "method"]).sort_index(level=[0, 1], sort_remaining=False)
    patterns = pd.read_csv(HERE / "correctness_patterns.csv", dtype={"pattern": str}).set_index(["split", "pattern"])
    likelihood = pd.read_csv(HERE / "likelihood_margins_by_query.csv")
    oof = pd.read_csv(HERE / "oof_metrics.csv").set_index(["method", "fold", "strategy"]).sort_index()
    reliability = pd.read_csv(HERE / "oof_calibration_bins.csv")
    margin = pd.read_csv(HERE / "likelihood_margin_analysis.csv").set_index(["group", "margin"])
    margins = pd.read_csv(HERE / "strategy_probability_margins.csv", keep_default_na=False)
    selectors = pd.read_csv(HERE / "selector_predictions.csv")
    figures(pairs, patterns, likelihood, oof, reliability, selectors)

    info = alignment["informative"]
    summaries = []
    for s in ("validation", "test"):
        for method in NEW:
            row = metrics[s].loc[method]
            pair = pairs.loc[(s, "fixed_balanced", method)]
            summaries.append(f"{SPLITS[s]} 的 {NAMES[method]} 准确率为 {pct(row.accuracy)}，"
                             f"相对 Balanced {pp(row.adaptive_gain_vs_balanced)} 个百分点"
                             f"（95% CI {ci(pair.accuracy_ci_low, pair.accuracy_ci_high)}，Holm p={pval(pair.holm_p)}）。")

    sections = [
        "# CLINC150 8-shot 正确性监督实验",
        ("## 主要结果\n\n"
         f"Meta-training 中，**{info['count']:,}/{alignment['n']:,}（{pct(info['proportion'])}）**条查询的三种策略正确性不同。"
         f"原始似然标签在这些查询上选对 **{info['likelihood_correct']:,}/{info['count']:,}（{pct(info['likelihood_alignment'])}）**，"
         f"全部查询上的准确率为 {pct(alignment['overall']['likelihood_alignment'])}，Oracle 为 {pct(alignment['oracle_accuracy'])}。\n\n"
         + " ".join(summaries)),
        ("## 实验设置\n\n"
         "本实验检验 Banking77 的发现能否推广到 CLINC150，并比较用金标意图的平均 token 对数似然选择策略和用贪心分类的实际正误监督策略。"
         "延用 150 个域内意图，排除 OOS，保留 10,000 条演示、5,000 条 Meta-training、3,000 条官方 Validation 和 4,500 条官方 Test。"
         "使用 all-MiniLM-L6-v2、余弦 Top-32、8-shot、Similar / Diverse / Balanced（MMR λ=0.5）以及原有的四项元特征。"
         "演示顺序、CLINC150 提示模板、Qwen2.5-1.5B-Instruct 与分词器版本均沿用原协议。\n\n"
         f"Meta-training 的 15,000 条逻辑记录来自 14,931 个独立 Qwen 贪心生成，69 组相同提示复用输出。逐条核对历史似然记录中的提示哈希、演示 ID 与 token 数。"
         f"Validation/Test 分别复用 {verify['validation_qwen_predictions_reused']:,} 和 {verify['test_qwen_predictions_reused']:,} 条贪心输出，似然分数沿用原缓存。"
         "无效输出计错。\n\n"
         "对每种策略分别拟合二分类器。LR 按训练折标准化，C=1。TabPFN-v2 使用原检查点、四个集成成员和 CLINC150 的训练上下文，预测时每批最多 1,000 条。"
         "按 S/D/B 正误模式进行种子 42 的五折分层 OOF，取三个正确概率的最大值，精确并列时按 Similar → Balanced → Diverse。"
         "Validation/Test 的概率用全体 Meta-training 拟合，所有选择及概率在解析评测金标并用于评分前封存。"
         "Balanced 由原 Validation 准确率选出，Similar 为次要基线。Test 曾在原实验中查阅，此处作为补充分析。"),
        "## 策略互补性与似然监督",
    ]
    pat_rows = []
    for pattern in [f"{i:03b}" for i in range(8)]:
        row = [pattern]
        for s in ("meta_training", "validation", "test"):
            p = patterns.loc[(s, pattern), :]
            row.append(f"{int(p['count']):,}（{pct(p.proportion)}）")
        p = patterns.loc[("meta_training", pattern), :]
        row.append(f"{int(p.likelihood_selected_correct_count)}/{int(p['count'])}（{pct(p.likelihood_selected_correct_rate)}）")
        pat_rows.append(row)
    sections.append(md_table(["S/D/B 正误", "Meta-training", "Validation", "Test", "Meta-training 似然选择正确"],
                             pat_rows))
    counts = []
    for s in ("meta_training", "validation", "test"):
        t = patterns.loc[s]
        nonconstant = int(t.loc[["001", "010", "011", "100", "101", "110"], "count"].sum())
        total = int(t["count"].sum())
        counts.append(f"{SPLITS[s]} {nonconstant:,}/{total:,}（{pct(nonconstant/total)}）")
    informative_refs = "，".join(f"{s.title()} {pct(v)}" if s != "uniform_random_expected" else f"均匀随机期望 {pct(v)}"
                                 for s, v in alignment["informative_baselines"].items())
    sections.append(
        "正误模式 000 代表全错，111 代表全对，另外六种模式能通过选择改变正确性。"
        f"这类查询的比例为 {'、'.join(counts)}。"
        f"Meta-training 中，仅一种策略正确时，似然标签选对 {alignment['exactly_one_correct']['likelihood_correct']}/"
        f"{alignment['exactly_one_correct']['count']}（{pct(alignment['exactly_one_correct']['likelihood_alignment'])}）。"
        f"有两种正确时为 {alignment['two_correct']['likelihood_correct']}/{alignment['two_correct']['count']}"
        f"（{pct(alignment['two_correct']['likelihood_alignment'])}）。"
        f"在这批查询上固定或随机选择的参考值为 {informative_refs}。")
    rows = []
    for group, label in [("all_fail", "全错"), ("exactly_one_correct", "一种正确"), ("two_correct", "两种正确"),
                         ("all_succeed", "全对"), ("informative", "有信息"), ("overall", "全部")]:
        r = margin.loc[(group, "top_two_log_likelihood")]
        rows.append([label, int(r.n), sci(r.q25), sci(r["median"]), sci(r.q75),
                     pct(r["proportion_le_1e-06"]), pct(r["proportion_le_0.01"])])
    sections.append(md_table(["组别", "n", "似然间隔 Q25", "中位数", "Q75", "≤ 1e-6", "≤ 0.01"], rows))
    signed = margin.loc[("informative", "best_correct_minus_best_incorrect")]
    small = alignment["all_success_share_within_top_two_margin"]["0.01"]
    sections.append(
        "似然间隔为最高与次高的金标平均 token 对数似然之差。另一个带符号间隔取正确策略中最高值，减去错误策略中最高值。"
        f"在有信息查询上，后者中位数为 {sci(signed['median'])}，"
        f"负值 {alignment['negative_signed_margin_informative']} 条、零值 {alignment['zero_signed_margin_informative']} 条、"
        f"正值 {alignment['positive_signed_margin_informative']} 条。"
        f"第一种间隔 ≤0.01 的 {small['n']:,} 条中，全对占 {small['all_success_n']:,}（{pct(small['all_success_share'])}）。"
        f"原始似然规则有 {alignment['effective_likelihood_tie_count']} 个 1e-6 容差内的并列，使用历史的 S → B → D 规则。")

    sections.append("## 五折 OOF 判别与校准")
    rows = []
    for method in NEW:
        for strategy in STRATEGIES:
            pooled, info_row = (oof.loc[(method, q, strategy)] for q in ("pooled", "informative"))
            rows.append([NAMES[method], strategy, f"{dec(pooled.roc_auc)} / {dec(info_row.roc_auc)}",
                         f"{dec(pooled.pr_auc_average_precision)} / {dec(info_row.pr_auc_average_precision)}",
                         f"{dec(pooled.prevalence)} / {dec(info_row.prevalence)}",
                         f"{dec(pooled.brier_score)} / {dec(info_row.brier_score)}",
                         f"{dec(pooled.log_loss)} / {dec(info_row.log_loss)}",
                         f"{dec(pooled.ece_10_bins)} / {dec(info_row.ece_10_bins)}"])
    sections.append("每个单元格依次给出总体与有信息查询的 OOF 值。PR-AUC 采用 Average Precision，阳性比例为随机排序的参考。ECE 使用十个等宽箱。")
    sections.append(md_table(["方法", "策略", "ROC-AUC", "PR-AUC", "阳性比例", "Brier", "Log-loss", "ECE"], rows))
    rows = []
    for method in NEW:
        for subset, label in (("pooled", "全部"), ("informative", "有信息")):
            r = oof.loc[(method, subset, "adaptive")]
            rows.append([NAMES[method], label, f"{int(r.correct_count)}/{int(r.n)}", pct(r.accuracy),
                         " / ".join(str(int(r[f"selected_{s}"])) for s in STRATEGIES),
                         pp(r.adaptive_gain_vs_balanced), pp(r.adaptive_gain_vs_similar), pct(r.oracle_gap)])
    sections.append(md_table(["方法", "查询组", "正确数", "准确率", "选择数 S / D / B",
                              "对 Balanced 净增益 (pp)", "对 Similar 净增益 (pp)", "距 Oracle"], rows))
    sections.append(
        "总体 AUC 包含容易同时成功和困难到同时失败的查询。有信息子集的 AUC 检验同一批 OOF 概率能否区分各策略的成功和失败，"
        "直接路由改善则由上表的实际净增益检验。校准箱和折内阳性率基准在结果文件中可复算。")

    sections.append("## Validation 与官方 Test 的下游结果")
    rows = []
    for split, t in metrics.items():
        for method in METHODS:
            r = t.loc[method]
            rows.append([SPLITS[split], NAMES[method], f"{int(r.correct_count):,}/{int(r.n):,}",
                         pct(r.accuracy), dec(r.macro_f1, 5), pct(r.invalid_rate),
                         " / ".join(f"{int(r[f'selected_{s}']):,}" for s in STRATEGIES),
                         pct(r.oracle_gap)])
    sections.append(md_table(["划分", "方法", "正确数", "准确率", "Macro-F1", "无效率", "选择数 S / D / B", "距 Oracle"], rows))
    rows = []
    for split, t in metrics.items():
        for m in (*OLD, *NEW):
            r = t.loc[m]
            switches = []
            for base in BASELINES:
                switches.extend([" / ".join(str(int(r[f"{field}_vs_{base}"])) for field in
                                             ("beneficial", "harmful", "neutral_switches")),
                                 pp(r[f"adaptive_gain_vs_{base}"])])
            rows.append([SPLITS[split], NAMES[m], *switches])
    sections.append("只在选择不同于固定基线时计为切换。由错变对、由对变错及正确性相同分别记为有益、有害和中性。净增益等于有益数减有害数，再除以划分总数。")
    sections.append(md_table(["划分", "方法", "Balanced 有益 / 有害 / 中性", "净增益 (pp)",
                              "Similar 有益 / 有害 / 中性", "净增益 (pp)"], rows))

    sections.append("## 概率间隔与成对统计")
    rows = []
    margin_keys = margins.set_index(["split", "method", "reference", "group"])
    for split in ("meta_training_oof", "validation", "test"):
        for m in NEW:
            r = margin_keys.loc[(split, m, "", "all")]
            info_r = margin_keys.loc[(split, m, "", "informative")]
            rows.append([SPLITS[split], NAMES[m], dec(100*float(r["median"])),
                         dec(100*float(info_r["median"])), pct(float(r["proportion_le_0.01"])),
                         pct(float(info_r["proportion_le_0.01"]))])
    sections.append("正确性概率间隔为最大及次大估计值之差。概率间隔以百分点表示，路由规则预先固定为 argmax。")
    sections.append(md_table(["划分", "方法", "总体中位数 (pp)", "有信息中位数 (pp)", "总体 ≤1 pp", "有信息 ≤1 pp"], rows))
    for split in ("validation", "test"):
        lines = []
        for m in NEW:
            for baseline in BASELINES:
                b = margin_keys.loc[(split, m, baseline, "beneficial"), "median"]
                h = margin_keys.loc[(split, m, baseline, "harmful"), "median"]
                if b != "" and h != "":
                    lines.append(f"{NAMES[m]} 相对 {baseline.title()} 为 {100*float(b):.2f}/{100*float(h):.2f} pp")
        if lines:
            sections.append(f"{SPLITS[split]} 有益与有害切换的概率间隔中位数如下。 " + "。".join(lines) + "。")
    sections.append("按查询成对 bootstrap 5,000 次，给出准确率和 Macro-F1 差值的 95% 百分位区间。每个划分将 12 个预设准确率比较纳入同一 Holm 校正，原始 p 值来自双侧精确 McNemar 检验。")
    rows = []
    for (split, ref, method), r in pairs.reindex(["validation", "test"], level="split").iterrows():
        rows.append([SPLITS[split], NAMES[method], NAMES[ref], f"{int(r.wins)}/{int(r.losses)}",
                     pp(r.accuracy_difference), ci(r.accuracy_ci_low, r.accuracy_ci_high),
                     pp(r.macro_f1_difference), ci(r.macro_f1_ci_low, r.macro_f1_ci_high),
                     pval(r.mcnemar_p), pval(r.holm_p)])
    sections.append(md_table(["划分", "方法", "参照", "胜 / 负", "准确率差 (pp)", "95% CI (pp)",
                              "Macro-F1 差 (×100)", "95% CI (×100)", "原始 p", "Holm p"], rows))

    banking = read_json(HERE.parents[1] / "results/banking77/gt/likelihood_correctness_alignment.json")
    old_oof = pd.read_csv(HERE.parents[1] / "results/banking77/gt/oof_metrics.csv")
    banking_info = banking["informative"]
    perf = oof.reset_index()
    oof_range = lambda data, subset: (data.loc[data.fold.eq(subset), "roc_auc"].min(),
                                      data.loc[data.fold.eq(subset), "roc_auc"].max())
    total_range, info_range = oof_range(perf, "pooled"), oof_range(perf, "informative")
    old_total_range, old_info_range = oof_range(old_oof, "pooled"), oof_range(old_oof, "informative")
    interval = lambda pair: f"{pair[0]:.3f}–{pair[1]:.3f}"
    sections.append("## 结论与 Banking77 对照")
    conclusions = [
        (f"**似然能否作为正误代理。** CLINC150 有信息查询的似然选对率为 {pct(info['likelihood_alignment'])}，"
         f"总体为 {pct(alignment['overall']['likelihood_alignment'])}，两者差 {pp(info['likelihood_alignment'] - alignment['overall']['likelihood_alignment'])} pp。"
         f"Banking77 对应有信息查询比例为 {pct(banking_info['proportion'])}，其中选对 {banking_info['likelihood_correct']}/{banking_info['count']}。"
         "这是使用金标对历史似然标签做事后评估的结果。"),
        (f"**特征有多少路由信号。** CLINC150 六个模型／策略组合的总体 OOF ROC-AUC 为 {interval(total_range)}，"
         f"有信息子集为 {interval(info_range)}。Banking77 对应范围为 {interval(old_total_range)} 和 {interval(old_info_range)}。"
         "总体判别、信息子集判别、和最大概率路由的净增益衡量不同环节。"),
    ]
    for split in ("validation", "test"):
        lr, tab = (pairs.loc[(split, old, new)] for old, new in zip(OLD, NEW))
        same = pairs.loc[(split, NEW[0], NEW[1])]
        t = metrics[split].loc[NEW[1]]
        old_t = metrics[split].loc[OLD[1]]
        ngt = sum(t[f"selected_{s}"] > 0 for s in STRATEGIES)
        nold = sum(old_t[f"selected_{s}"] > 0 for s in STRATEGIES)
        conclusions.append(
            f"**{SPLITS[split]} 下游比较。** 改用正确性监督后，LR 与 TabPFN-v2 的准确率分别变化 "
            f"{pp(lr.accuracy_difference)} 和 {pp(tab.accuracy_difference)} pp"
            f"（校正 p={pval(lr.holm_p)} 和 {pval(tab.holm_p)}）。"
            f"在正确性监督下，TabPFN-v2 相对 LR {pp(same.accuracy_difference)} pp（校正 p={pval(same.holm_p)}）。"
            f"TabPFN-v2 在正确性／似然监督下使用 {ngt}/{nold} 种策略。")
    val, test = (metrics[s].loc["fixed_balanced"] for s in ("validation", "test"))
    hn_val, hn_test = int(val.recoverable_errors_vs_balanced), int(test.recoverable_errors_vs_balanced)
    strong = [r.holm_p < .05 and r.accuracy_difference > 0
              for (_, ref, method), r in pairs.iterrows() if ref == "fixed_balanced" and method in NEW]
    subset_loss = info_range[1] < total_range[0]
    best_strong = sum(strong)
    limitation = (
        "似然标签在有信息子集上对齐度较高，而正确性模型在同一子集中的判别力明显低于总体。"
        "这些结果更符合四项特征的逐查询路由信号受限，以及策略互补覆盖有限。"
        if info["likelihood_alignment"] >= .9 and subset_loss else
        "应同时考察似然标签对齐和特征判别力随子集变化的幅度，并结合实际净增益判断哪一环节的限制更突出。")
    conclusions.append(
        f"**相对主基线的证据。** 两种正确性模型乘以两个划分的四个比较中，"
        f"Holm 校正后有 {best_strong} 个正向准确率差达到 0.05。"
        f"Balanced 的 Oracle 可挽回 {hn_val} 个 Validation 错误和 {hn_test} 个 Test 错误"
        f"（{pct(val.oracle_gap)}、{pct(test.oracle_gap)}）。{limitation}"
        "本实验未独立操控特征或候选策略，无法单独估计每一环节的因果贡献。")
    sections.append("\n".join("- " + s for s in conclusions))

    sections.append("## 复核与文件\n\n"
                    f"复核了 {verify['source_sha256_files_unchanged']} 个原始输入文件哈希、12 个历史方法／划分结果、"
                    "全部 Meta-training 提示以及封存前后的选择文件 SHA-256。"
                    "两个新模型族各保留 5,000 条 OOF、3,000 条 Validation 和 4,500 条 Test 记录。"
                    "结论只适用于固定的 150 个域内意图、三种演示策略与这套四特征协议。\n\n"
                    "- [正确性与似然对齐](likelihood_correctness_alignment.json) · [模式](correctness_patterns.csv) · [似然间隔](likelihood_margin_analysis.csv)\n"
                    "- [OOF 指标](oof_metrics.csv) · [校准箱](oof_calibration_bins.csv) · [概率间隔](strategy_probability_margins.csv)\n"
                    "- [Validation](validation_metrics.csv) · [Test](test_metrics.csv) · [成对比较](paired_comparisons.csv)\n"
                    "- [逐查询选择](selector_predictions.csv) · [封存记录](selector_predictions_seal.json) · [配置](experiment_config.json) · [复核](verification.json)\n"
                    "- [正确性分布](figures/correctness_patterns.png) · [似然间隔图](figures/likelihood_margins.png) · [OOF AUC](figures/oof_roc_auc.png) · [校准图](figures/oof_calibration.png) · [成对净增益图](figures/paired_adaptive_gains.png) · [策略概率间隔图](figures/strategy_probability_margins.png)")
    content = "\n\n".join(sections) + "\n"
    target = HERE / "summary.md"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(target)
    verify.update({"complete": True, "summary_sha256": sha(target),
                   "figure_sha256": {f.name: sha(f) for f in sorted((HERE / "figures").glob("*.png"))}})
    write_json(verification_path, verify)
    print("Chinese Stage 2 summary and six figures written.", flush=True)


if __name__ == "__main__":
    main()
