"""Write the Chinese experimental report and reproducible figures."""
import numpy as np
import pandas as pd

METHODS = {
    "fixed_similar": "固定 Similar", "fixed_diverse": "固定 Diverse", "fixed_balanced": "固定 Balanced",
    "lr_likelihood": "LR + 似然", "tabpfn_likelihood": "TabPFN + 似然",
    "lr_ground_truth": "LR + 正误", "tabpfn_ground_truth": "TabPFN + 正误", "oracle": "事后 Oracle",
}
STRATEGIES = ("similar", "diverse", "balanced")
GROUND_TRUTH = ("lr_ground_truth", "tabpfn_ground_truth")


def pct(value):
    return "—" if value is None or pd.isna(value) else f"{value:.3%}"


def pp(value, signed=True):
    return f"{value * 100:+.3f}" if signed else f"{value * 100:.3f}"


def fig_outputs(root, alignment, reliability, oof, validation, test):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    palette = ("#176B87", "#AF5231")
    plt.rcParams.update({"axes.spines.right": False, "axes.spines.top": False, "figure.dpi": 150})

    patterns = alignment["patterns"]
    fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    ax.bar([p["pattern"] for p in patterns], [p["count"] for p in patterns],
           color=["#788896" if p["pattern"] in ("000", "111") else palette[0] for p in patterns])
    ax.set(yscale="symlog", xlabel="Correctness pattern (Similar / Diverse / Balanced)", ylabel="Meta-training queries (symlog)")
    ax.bar_label(ax.containers[0], labels=[p["count"] for p in patterns], padding=4)
    ax.margins(y=.2)
    fig.savefig(figures / "correctness_patterns.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.7), sharex=True, sharey=True, layout="constrained")
    for ax, strategy in zip(axes, STRATEGIES):
        ax.plot([0, 1], [0, 1], color="#89939B", linestyle=":", linewidth=1)
        for method, color in zip(GROUND_TRUTH, palette):
            rows = reliability[(reliability.method == method) & (reliability.strategy == strategy) & reliability.n.gt(0)]
            ax.plot(rows.mean_probability, rows.observed_frequency, color=color, alpha=.65, linewidth=1)
            ax.scatter(rows.mean_probability, rows.observed_frequency, s=12 + rows.n * .10,
                       color=color, alpha=.70, label="LR" if method.startswith("lr") else "TabPFN-v2")
        ax.set(title=strategy.capitalize(), xlim=(0, 1.02), ylim=(0, 1.03), xlabel="Mean OOF probability")
    axes[0].set_ylabel("Observed frequency")
    axes[0].legend(loc="upper left", frameon=False)
    fig.suptitle("Correctness reliability by strategy (marker size scales with bin count)")
    fig.savefig(figures / "oof_calibration.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, layout="constrained")
    for ax, frame, title in zip(axes, (validation, test), ("Validation", "Official Test (supplementary)")):
        labels = [m.replace("fixed_", "").replace("_likelihood", " + likelihood")
                  .replace("_ground_truth", " + ground truth").replace("tabpfn", "TabPFN")
                  .replace("lr +", "LR +") for m in frame.method]
        ax.scatter(100 * frame.accuracy, labels,
                   color=[palette[0] if "ground_truth" in m else "#788896" for m in frame.method])
        ax.axvline(100 * frame.iloc[0].accuracy, linestyle=":", color="#788896")
        ax.set(title=title, xlabel="Accuracy (%)")
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    fig.savefig(figures / "evaluation_accuracy.png")
    plt.close(fig)


def evaluation_rows(frame):
    lines = [
        "| 方法 | Accuracy | 正确数 | Macro-F1 | 无效输出率 | 选择 S/D/B | 有益/有害/中性切换 | 相对 Similar 增益（百分点） | Oracle 差距（百分点） |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in frame.itertuples():
        counts = f"{row.selected_similar}/{row.selected_diverse}/{row.selected_balanced}"
        switches = f"{row.beneficial_vs_similar}/{row.harmful_vs_similar}/{row.neutral_switches_vs_similar}"
        lines.append(f"| {METHODS[row.method]} | {pct(row.accuracy)} | {row.correct_count}/{row.n} | {row.macro_f1:.5f} | "
                     f"{pct(row.invalid_rate)} | {counts} | {switches} | {pp(row.adaptive_gain_vs_similar)} | {pp(row.oracle_gap, False)} |")
    return lines


def paired_rows(pairs):
    lines = [
        "| 数据集 | 方法 | 比较对象 | 赢/输 | Accuracy 差（百分点）及 95% CI | Macro-F1 差及 95% CI | McNemar p | Holm p |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in pairs.itertuples():
        split = "验证集" if r.split == "validation" else "官方测试集"
        acc = f"{pp(r.accuracy_difference)} [{pp(r.accuracy_ci_low)}, {pp(r.accuracy_ci_high)}]"
        f1 = f"{r.macro_f1_difference:+.5f} [{r.macro_f1_ci_low:+.5f}, {r.macro_f1_ci_high:+.5f}]"
        lines.append(f"| {split} | {METHODS[r.method]} | {METHODS[r.reference]} | {r.wins}/{r.losses} | {acc} | {f1} | "
                     f"{r.mcnemar_p:.5g} | {r.holm_p:.5g} |")
    return lines


def contrast_summary(pairs, method, reference):
    snippets = []
    for split, label in [("validation", "验证集"), ("test", "既往测试集")]:
        row = pairs[(pairs.split == split) & (pairs.method == method) & (pairs.reference == reference)].iloc[0]
        evidence = "差异达到校正后的 0.05 显著性水平" if row.holm_p < 0.05 else "差异未达到校正后的 0.05 显著性水平"
        snippets.append(f"{label} {pp(row.accuracy_difference)} 个百分点（Holm p = {row.holm_p:.4g}，{evidence}）")
    return "，".join(snippets)


def generate_report(root, a, reliability, oof, val, test, pairs, best):
    fig_outputs(root, a, reliability, oof, val, test)
    reliability.to_csv(root / "figures/calibration_bins.csv", index=False)
    info = a["informative"]
    overall = a["overall"]
    one = a["exactly_one_correct"]
    baselines = a["informative_baselines"]
    gap = info["likelihood_alignment"] - overall["likelihood_alignment"]
    val_index = val.set_index("method")
    test_index = test.set_index("method")
    both = [val_index, test_index]
    original_collapsed = all(sum(table.loc["tabpfn_likelihood", f"selected_{s}"] > 0 for s in STRATEGIES) == 1 for table in both)
    new_used = [sum(table.loc["tabpfn_ground_truth", f"selected_{s}"] > 0 for s in STRATEGIES) for table in both]
    pooled = oof[oof.fold.eq("pooled")]
    adaptive = pooled[pooled.strategy.eq("adaptive")].set_index("method")
    prob = pooled[pooled.strategy.isin(STRATEGIES)]
    informative_oof = oof[oof.fold.eq("informative") & oof.strategy.eq("adaptive")].set_index("method")
    auc = prob.roc_auc
    informative_auc = oof[oof.fold.eq("informative") & oof.strategy.isin(STRATEGIES)].roc_auc
    oracle_headroom = val_index.at["oracle", "accuracy"] - val_index.at[best, "accuracy"]
    nominal_f1 = pairs.loc[(pairs.split == "validation") & (pairs.method == "tabpfn_ground_truth") & (pairs.reference == "lr_ground_truth")].iloc[0]
    f1_observation = (
        "验证集上 TabPFN 相对 LR 的 Macro-F1 差的名义区间完全低于零。"
        "该区间未经多重比较调整，McNemar 检验对应的是准确率。"
        if nominal_f1.macro_f1_ci_high < 0 else ""
    )
    alignment_matches_oracle = overall["likelihood_alignment"] == a["correctness_oracle_accuracy"]
    best_new_oof = adaptive.accuracy.max()
    oof_fixed = max(adaptive.iloc[0][f"fixed_{s}_accuracy"] for s in STRATEGIES)
    best_info_baseline = max(baselines[s] for s in STRATEGIES)
    guide = [
        "# Banking77 8-shot 自适应示例选择实验",
        "",
        "## 研究问题与实验设计",
        "",
        "原实验用正确意图的教师强制平均 token 对数似然为三种示例选择策略生成标签。"
        "本实验检验该标签是否能选中实际贪心分类成功的策略，并比较直接预测各策略答对概率后能否提高下游准确率。",
        "",
        "沿用原始 7,000 / 2,000 / 1,003 / 3,080 划分、all-MiniLM-L6-v2、余弦 Top-32、8-shot、"
        "Similar / Diverse / Balanced（MMR λ = 0.5）、Qwen2.5-1.5B-Instruct，以及全部四项原始邻域特征。"
        "在元训练集得到 6,000 条策略输出，共 5,982 次不同提示的贪心生成。验证集与测试集直接使用已核验的历史输出。无效意图输出计为错误。",
        "",
        "每条查询保留三个独立的二元正误结果。LR 和 TabPFN-v2 分别为每种策略拟合一个二元分类器，"
        "选择预测正确概率最高者。平局按 Similar、Balanced、Diverse 的顺序处理。LR 使用训练折内标准化与预设 C = 1。"
        "TabPFN-v2 使用原预训练检查点、4 个估计器，并以当前训练折的二元标签建立上下文。基础模型权重保持冻结。"
        "五折按三位正误模式分层，种子为 42。校准仅作诊断，直接用原始概率。两种方法在完整元训练集拟合后，先冻结验证及测试策略选择，再进行评分。",
        "",
        "**官方测试集已在此前实验中被查看，本次测试结果是补充分析。** 测试标签只用于历史输出的事后评分。"
        f"固定策略比较对象由验证集准确率确定，为 **{METHODS[best]}**。验证集的最佳固定策略与 Similar 重合时，共用同一配对比较。",
        "",
        "## 似然标签与实际正误的一致性",
        "",
        "三位模式依次对应 Similar、Diverse、Balanced。",
        "",
        "| 正误模式 | 查询数 | 比例 | 似然策略选对数 | 组内选对率 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for p in a["patterns"]:
        guide.append(f"| `{p['pattern']}` | {p['count']} | {pct(p['proportion'])} | "
                     f"{p['likelihood_selected_correct_count']} | {pct(p['likelihood_selected_correct_rate'])} |")
    guide.extend([
        "",
        f"三种策略均正确 **{a['all_succeed']['count']}** 条（{pct(a['all_succeed']['proportion'])}），"
        f"均失败 **{a['all_fail']['count']}** 条（{pct(a['all_fail']['proportion'])}）。"
        f"策略正误存在差异的查询有 **{info['count']}** 条（{pct(info['proportion'])}）。",
        "",
        f"直接应用原似然标签，元训练准确率为 **{pct(overall['likelihood_alignment'])}**"
        f"（{overall['likelihood_correct']}/{overall['count']}），事后正误 Oracle 为 **{pct(a['correctness_oracle_accuracy'])}**。"
        f"在有区分度的查询上，似然标签选对 **{info['likelihood_correct']}/{info['count']}** 条（**{pct(info['likelihood_alignment'])}**），"
        f"相对总体为 **{pp(gap)} 个百分点**。仅有一个正确策略时，选对 **{one['likelihood_correct']}/{one['count']}** 条（{pct(one['likelihood_alignment'])}）。",
        "",
        "| 有区分度查询上的选择规则 | 选对率 |",
        "| --- | ---: |",
        f"| 似然标签 | {pct(info['likelihood_alignment'])} |",
        *[f"| 固定 {s.capitalize()} | {pct(baselines[s])} |" for s in STRATEGIES],
        f"| 均匀随机，按三种策略平均得到的期望值 | {pct(baselines['uniform_random_expected'])} |",
        "",
        "## 五折交叉验证与概率校准",
        "",
        "下表使用合并的折外预测。PR-AUC 用平均精确率（AP）计算，其常数预测基线为正例率。"
        "ECE 使用等宽十分箱。可靠性图标注各箱样本量所对应的点大小。",
        "",
        "| 方法 | 策略 | 正例率 | ROC-AUC | PR-AUC（AP） | Brier | Log-loss | ECE |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in prob.itertuples():
        guide.append(f"| {METHODS[row.method]} | {row.strategy.capitalize()} | {pct(row.prevalence)} | "
                     f"{row.roc_auc:.5f} | {row.pr_auc_average_precision:.5f} | {row.brier_score:.5f} | "
                     f"{row.log_loss:.5f} | {row.ece_10_bins:.5f} |")
    guide += ["", "| 方法 | 折外准确率 | 相对固定 S/D/B 增益（百分点） | 选择 S/D/B | 有益/有害/中性切换（相对 Similar） |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for method, row in adaptive.iterrows():
        gains = " / ".join(pp(row[f"net_gain_vs_{s}"]) for s in STRATEGIES)
        counts = "/".join(str(int(row[f"selected_{s}"])) for s in STRATEGIES)
        guide.append(f"| {METHODS[method]} | {pct(row.accuracy)} | {gains} | {counts} | "
                     f"{int(row.beneficial)}/{int(row.harmful)}/{int(row.neutral_switches)} |")
    guide += [
        "", "![五折折外可靠性](figures/oof_calibration.png)", "",
        "## 验证集结果", "", *evaluation_rows(val), "",
        "## 官方测试集补充结果", "", *evaluation_rows(test), "",
        "切换统计以策略选择变化为准。中性切换包含两者同为正确或同为错误。"
        "Macro-F1 覆盖全部 77 个意图，无效输出计入相应真实意图的假阴性。"
        "Oracle 若存在多个正确策略，则使用原始优先顺序。三者均错误时使用 Similar 作为见证输出。",
        "", "![两组评估数据的准确率](figures/evaluation_accuracy.png)", "",
        "## 配对统计比较", "",
        "每个数据集以查询为单位进行 5,000 次配对 bootstrap。准确率差和 Macro-F1 差使用 95% 百分位区间。"
        "McNemar 检验使用双侧精确二项检验，同一数据集的不同对比使用 Holm 校正。"
        "区间为各对比的名义区间，显著性判断参考 Holm 校正后的 p 值。",
        "", *paired_rows(pairs), "",
        "## 结论", "",
        f"1. **似然标签的有效性。** 总体选对率为 {pct(overall['likelihood_alignment'])}。"
        f"在策略有区分度的查询上，相对最强固定参照的差值为 {pp(info['likelihood_alignment'] - best_info_baseline)} 个百分点，"
        f"相对均匀随机期望为 {pp(info['likelihood_alignment'] - baselines['uniform_random_expected'])} 个百分点。",
        f"2. **有区分度的查询。** 组内选对率为 {pct(info['likelihood_alignment'])}，仅一个正确策略时为 {pct(one['likelihood_alignment'])}。"
        f"有区分度组相对总体的差值为 {pp(gap)} 个百分点。"
        f"总体包括 {pct(a['all_succeed']['proportion'])} 的全成功查询和 "
        f"{pct(a['all_fail']['proportion'])} 的全失败查询。"
        + ("似然标签在这批元训练查询上达到了正误 Oracle，全部失误均来自三种策略都失败的查询。" if alignment_matches_oracle else ""),
        f"3. **正确性监督的下游表现。** LR 相对同架构似然方法，{contrast_summary(pairs, 'lr_ground_truth', 'lr_likelihood')}。"
        f"TabPFN 相对同架构似然方法，{contrast_summary(pairs, 'tabpfn_ground_truth', 'tabpfn_likelihood')}。",
        f"4. **同监督下的模型比较。** 正误监督下 TabPFN 相对 LR，{contrast_summary(pairs, 'tabpfn_ground_truth', 'lr_ground_truth')}。"
        + f1_observation,
        f"5. **策略集中程度。** 原 TabPFN 在两个评估集{'均只选一种策略' if original_collapsed else '至少有一组使用多种策略'}。"
        f"正误监督 TabPFN 在验证集使用 {new_used[0]} 种策略，在测试集使用 {new_used[1]} 种策略。"
        "选择分布可见结果表。",
        f"6. **限制来源。** 验证集 Oracle 相对最佳固定策略仍有 {pp(oracle_headroom, False)} 个百分点的空间。"
        f"元训练有区分度的查询占 {pct(info['proportion'])}，说明互补性集中于部分查询。"
        f"二元正误模型的折外 ROC-AUC 范围为 {auc.min():.3f}–{auc.max():.3f}，"
        f"有区分度查询上的 ROC-AUC 范围为 {informative_auc.min():.3f}–{informative_auc.max():.3f}。"
        f"这组查询中，LR 和 TabPFN 的折外选对率分别为 {pct(informative_oof.at['lr_ground_truth', 'accuracy'])} 和 "
        f"{pct(informative_oof.at['tabpfn_ground_truth', 'accuracy'])}。"
        f"最佳折外自适应方法相对元训练最强固定策略的增益为 {pp(best_new_oof - oof_fixed)} 个百分点。"
        + ("结果更支持四项特征对策略相对优劣的区分能力有限。似然监督在元训练中的选对率已经达到上限，"
           "而有区分度组内的折外 AUC 接近随机排序。互补性确实存在，但少量分歧限制了总体增益。"
           if alignment_matches_oracle and informative_auc.max() < .60 else
           "似然标签的选对率、折外排序能力和 Oracle 空间分别反映监督质量、特征区分能力和互补性。")
        + "本设计固定特征和候选策略，无法单独估计各因素的因果影响。", "",
        "完整逐折指标、策略评分、配对比较和运行校验见同目录 CSV 与 JSON。", "",
        "## 复现", "",
        "在项目根目录依次运行以下命令。使用具备 MPS 的本机终端。生成脚本会校验并复用当前实验目录的原始提示缓存。", "",
        "```sh",
        "PYTHONPATH=. .venv/bin/python -B experiments/banking77_8shot_ground_truth/evaluate.py --snapshot",
        "PYTHONPATH=. .venv/bin/python -B experiments/banking77_8shot_ground_truth/generate.py",
        "PYTHONPATH=. .venv/bin/python -B experiments/banking77_8shot_ground_truth/evaluate.py",
        "```", "",
    ]
    (root / "summary.md").write_text("\n".join(guide), encoding="utf-8")
