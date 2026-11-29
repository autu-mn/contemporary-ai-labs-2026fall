"""Generate the figures and structured result summaries used by the report."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import structure_experiments as rev

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


OLD = ROOT / "outputs"
NEW = OLD
REPORT = ROOT / "report"
FIG = REPORT / "figures"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
CLASS_ZH = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]
STRUCTURE = ["S0", "A1", "A2", "S1"]
DISPLAY = {
    "E0": "E0 原始 CNN",
    "E1": "E1 +基础增强",
    "E2": "E2 +余弦调度",
    "E3": "E3 ResNet-18",
    "R0": "R0 通用扰动增强",
    "R1": "R1 针对性扰动增强",
    "S0": "CNN",
    "A1": "残差 CNN",
    "A2": "SE-CNN",
    "S1": "ResNet-18",
}


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def figure(name: str):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close()


def history(path: Path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def old_condition(exp: str, seed: int, name: str = "clean"):
    value = read(OLD / f"{exp}_{seed}" / "evaluation.json")["conditions"][name]
    return value.get("raw", value)


def new_condition(exp: str, seed: int, name: str = "clean"):
    value = read(NEW / f"{exp}_{seed}" / "evaluation.json")["conditions"][name]
    return value.get("raw", value)


def old_val(exp: str, seed: int):
    return read(OLD / f"{exp}_{seed}" / "complete.json")["best_accuracy"]


def new_val(exp: str, seed: int):
    return read(NEW / f"{exp}_{seed}" / "complete.json")["best_accuracy"]


def plot_base_curves():
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for exp in ["E0", "E1", "E2"]:
        rows = history(OLD / f"{exp}_42" / "history.csv")
        epoch = [int(r["epoch"]) for r in rows]
        axes[0, 0].plot(epoch, [float(r["train_loss"]) for r in rows], label=exp)
        axes[0, 1].plot(epoch, [float(r["val_loss"]) for r in rows], label=exp)
        axes[1, 0].plot(epoch, [100 * float(r["train_accuracy"]) for r in rows], label=exp)
        axes[1, 1].plot(epoch, [100 * float(r["val_accuracy"]) for r in rows], label=exp)
    for ax, title, ylabel in zip(
        axes.ravel(),
        ["训练损失", "验证损失", "训练准确率", "验证准确率"],
        ["交叉熵", "交叉熵", "准确率（%）", "准确率（%）"],
    ):
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.2)
    axes[0, 0].legend(ncol=2)
    figure("01_base_curves")


def plot_base_accuracy():
    names = ["E0", "E1", "E2"]
    val = [100 * old_val(name, 42) for name in names]
    test = [100 * old_condition(name, 42)["accuracy"] for name in names]
    x = np.arange(len(names))
    plt.figure(figsize=(8, 4.5))
    plt.bar(x - .18, val, .36, label="验证集")
    plt.bar(x + .18, test, .36, label="测试集")
    for i, value in enumerate(test):
        plt.text(i + .18, value + .25, f"{value:.2f}", ha="center", fontsize=9)
    plt.xticks(x, names)
    plt.ylim(75, 94)
    plt.ylabel("准确率（%）")
    plt.title("基础实验的逐步改进")
    plt.grid(axis="y", alpha=.2)
    plt.legend()
    figure("02_base_accuracy")


def plot_structure_curves():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for exp in STRUCTURE:
        rows = history(NEW / f"{exp}_42" / "history.csv")
        epoch = [int(r["epoch"]) for r in rows]
        axes[0].plot(epoch, [float(r["val_loss"]) for r in rows], label=DISPLAY[exp])
        axes[1].plot(epoch, [100 * float(r["val_accuracy"]) for r in rows], label=DISPLAY[exp])
    axes[0].set_title("验证损失")
    axes[0].set_ylabel("交叉熵")
    axes[1].set_title("验证准确率")
    axes[1].set_ylabel("准确率（%）")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=.2)
    axes[1].legend(fontsize=8)
    figure("05_structure_curves")


def structure_summary():
    values = {}
    for exp in STRUCTURE:
        test = [100 * new_condition(exp, seed)["accuracy"] for seed in rev.SEEDS]
        val = [100 * new_val(exp, seed) for seed in rev.SEEDS]
        complete = read(NEW / f"{exp}_42" / "complete.json")
        values[exp] = {
            "test": test,
            "val": val,
            "mean": float(np.mean(test)),
            "std": float(np.std(test, ddof=1)),
            "parameters": complete["parameters"],
        }
    return values


def plot_structure_results(values):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    x = np.arange(len(STRUCTURE))
    means = [values[e]["mean"] for e in STRUCTURE]
    errors = [values[e]["std"] for e in STRUCTURE]
    axes[0].bar(x, means, yerr=errors, capsize=4)
    axes[0].set_xticks(x, [DISPLAY[e] for e in STRUCTURE], rotation=15)
    axes[0].set_ylim(min(means) - 1.5, max(means) + 1.5)
    axes[0].set_ylabel("测试准确率（%）")
    axes[0].set_title("三个种子的均值与样本标准差")
    for i, value in enumerate(means):
        axes[0].text(i, value + .18, f"{value:.2f}", ha="center", fontsize=9)
    params = [values[e]["parameters"] / 1e6 for e in STRUCTURE]
    axes[1].bar(x, params)
    axes[1].set_xticks(x, [DISPLAY[e] for e in STRUCTURE], rotation=15)
    axes[1].set_ylabel("参数量（百万）")
    axes[1].set_title("模型参数量")
    for i, value in enumerate(params):
        axes[1].text(i, value + .08, f"{value:.3f}M", ha="center", fontsize=9)
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
    figure("06_structure_results")


def confusion_and_per_class(exp: str = "E2", seed: int = 42):
    """Plot the required confusion analysis for the final self-built CNN."""
    result = old_condition(exp, seed)
    matrix = np.asarray(result["confusion"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    image = axes[0].imshow(matrix, cmap="Blues")
    axes[0].set_xticks(range(10), CLASSES, rotation=45, ha="right")
    axes[0].set_yticks(range(10), CLASSES)
    axes[0].set_xlabel("预测类别")
    axes[0].set_ylabel("真实类别")
    axes[0].set_title(f"{exp} 自建 CNN 混淆矩阵")
    fig.colorbar(image, ax=axes[0], fraction=.046)
    per_class = 100 * np.asarray(result["per_class"])
    axes[1].barh(CLASSES, per_class)
    axes[1].set_xlim(75, 100)
    axes[1].set_xlabel("准确率（%）")
    axes[1].set_title("每类准确率")
    for i, value in enumerate(per_class):
        axes[1].text(value + .15, i, f"{value:.1f}", va="center", fontsize=8)
    axes[1].grid(axis="x", alpha=.2)
    figure("03_e2_confusion")


def plot_misclassified_samples(exp: str = "E2", seed: int = 42):
    """Show concrete errors from the final self-built CNN."""
    data = np.load(OLD / f"{exp}_{seed}" / "clean_predictions.npz")
    predictions = data["logits"].argmax(1)
    labels = data["labels"]
    try:
        dataset = rev.CIFARData("test", "S0")
    except RuntimeError:
        # Figure generation only needs the public test images. Training remains
        # tied to the frozen remote checkpoints and predictions.
        from torchvision import datasets
        datasets.CIFAR10(ROOT / "data", train=False, download=True)
        dataset = rev.CIFARData("test", "S0")
    pairs = [(3, 5), (5, 3), (9, 1), (8, 0)]
    chosen = []
    for true, predicted in pairs:
        ids = np.where((labels == true) & (predictions == predicted))[0][:2]
        if len(ids) < 2:
            raise RuntimeError(f"Not enough misclassified samples for {true}->{predicted}")
        chosen.append(ids)
    fig, axes = plt.subplots(2, len(pairs), figsize=(10, 5.2))
    for column, ((true, predicted), ids) in enumerate(zip(pairs, chosen)):
        for row, index in enumerate(ids):
            x, _ = dataset[int(index)]
            original = (x * .5 + .5).permute(1, 2, 0).numpy().clip(0, 1)
            axes[row, column].imshow(original)
            axes[row, column].set_title(
                f"真实：{CLASSES[true]}\n预测：{CLASSES[predicted]}", fontsize=10
            )
            axes[row, column].axis("off")
    fig.suptitle("E2 自建 CNN 的代表性误分类样本", fontsize=14)
    figure("04_e2_misclassified")


def robustness_summary():
    rows = {}
    for exp in ["E3", "R0", "R1"]:
        clean, robust = [], []
        for seed in rev.SEEDS:
            clean.append(100 * old_condition(exp, seed)["accuracy"] if not (exp == "R0" and seed != 42) else 100 * new_condition(exp, seed)["accuracy"])
            source = (
                lambda name: new_condition(exp, seed, name)
                if exp == "R0" and seed != 42
                else old_condition(exp, seed, name)
            )
            robust.append(float(np.mean([100 * source(f"{kind}_{level}")["accuracy"] for kind in rev.KINDS for level in [1, 2, 3]])))
        rows[exp] = {"clean": clean, "robust": robust}
    return rows


def plot_robustness(rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for exp in ["E3", "R0", "R1"]:
        values = []
        for level in [1, 2, 3]:
            values.append(np.mean([100 * old_condition(exp, 42, f"{kind}_{level}")["accuracy"] for kind in rev.KINDS]))
        axes[0].plot([1, 2, 3], values, marker="o", label=exp)
    axes[0].set_xticks([1, 2, 3])
    axes[0].set_xlabel("扰动强度")
    axes[0].set_ylabel("四类扰动平均准确率（%）")
    axes[0].set_title("种子 42 的强度曲线")
    axes[0].legend()
    x = np.arange(3)
    clean_mean = [np.mean(rows[e]["clean"]) for e in ["E3", "R0", "R1"]]
    robust_mean = [np.mean(rows[e]["robust"]) for e in ["E3", "R0", "R1"]]
    axes[1].bar(x - .18, clean_mean, .36, label="干净测试")
    axes[1].bar(x + .18, robust_mean, .36, label="12 项扰动平均")
    axes[1].set_xticks(x, ["E3", "R0", "R1"])
    axes[1].set_ylim(65, 97)
    axes[1].set_ylabel("准确率（%）")
    axes[1].set_title("三个种子的平均表现")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    figure("07_robustness")


def load_new_predictions(exp, seed=42):
    data = np.load(NEW / f"{exp}_{seed}" / "clean_predictions.npz")
    return torch.from_numpy(data["logits"]), torch.from_numpy(data["labels"])


def shared_samples():
    predictions, labels = {}, None
    for exp in STRUCTURE:
        logits, current_labels = load_new_predictions(exp)
        predictions[exp] = logits.argmax(1)
        labels = current_labels if labels is None else labels
        assert torch.equal(labels, current_labels)
    base = predictions["S0"]
    improved = (predictions["A1"] == labels) | (predictions["A2"] == labels)
    corrected = torch.where((base != labels) & improved)[0].tolist()
    degraded = torch.where((base == labels) & ((predictions["A1"] != labels) | (predictions["A2"] != labels)))[0].tolist()
    all_wrong = torch.where(torch.stack([predictions[e] != labels for e in STRUCTURE]).all(0))[0].tolist()
    all_right = torch.where(torch.stack([predictions[e] == labels for e in STRUCTURE]).all(0))[0].tolist()

    def prefer_cat_dog(ids):
        return sorted(ids, key=lambda i: (int(labels[i]) not in [3, 5], i))

    groups = {
        "结构改进纠正": prefer_cat_dog(corrected),
        "结构改进退化": prefer_cat_dog(degraded),
        "共同错误": prefer_cat_dog(all_wrong),
        "共同正确": prefer_cat_dog(all_right),
    }
    chosen, kinds = [], []
    for kind, ids in groups.items():
        take = 2 if kind in ["结构改进纠正", "共同错误"] else 1
        for index in ids[:take]:
            if index not in chosen:
                chosen.append(index)
                kinds.append(kind)
    save = {
        "indices": chosen,
        "groups": kinds,
        "counts": {name: len(ids) for name, ids in groups.items()},
        "predictions": {
            str(index): {exp: int(predictions[exp][index]) for exp in STRUCTURE} for index in chosen
        },
        "labels": {str(index): int(labels[index]) for index in chosen},
    }
    (REPORT / "shared_samples.json").write_text(json.dumps(save, ensure_ascii=False, indent=2), encoding="utf-8")
    return save, predictions, labels


def gradcam(net, x, target):
    activations, gradients = [], []
    forward = net.gradcam_layer.register_forward_hook(lambda _m, _i, output: activations.append(output))
    backward = net.gradcam_layer.register_full_backward_hook(lambda _m, _gi, output: gradients.append(output[0]))
    try:
        net.zero_grad(set_to_none=True)
        logits = net(x)
        logits[0, target].backward()
        weights = gradients[0].mean((2, 3), keepdim=True)
        cam = F.relu((weights * activations[0]).sum(1, keepdim=True))
        cam = F.interpolate(cam, (32, 32), mode="bilinear", align_corners=False)[0, 0]
        cam -= cam.min()
        cam /= cam.max().clamp_min(1e-12)
        return cam.detach().cpu().numpy()
    finally:
        forward.remove()
        backward.remove()


def plot_shared_gradcam(sample_info, predictions, labels, selected_rows, name, title):
    indices = [sample_info["indices"][row] for row in selected_rows]
    dataset = rev.CIFARData("test", "S0")
    nets = {exp: rev.load_model(exp, 42).eval() for exp in STRUCTURE}
    fig, axes = plt.subplots(len(indices), 1 + len(STRUCTURE), figsize=(12.5, 2.4 * len(indices)), squeeze=False)
    for row, (source_row, index) in enumerate(zip(selected_rows, indices)):
        x, _ = dataset[index]
        original = (x * .5 + .5).permute(1, 2, 0).numpy().clip(0, 1)
        axes[row, 0].imshow(original)
        axes[row, 0].set_title(f"#{index} {sample_info['groups'][source_row]}\n真实：{CLASSES[labels[index]]}", fontsize=9)
        axes[row, 0].axis("off")
        for column, exp in enumerate(STRUCTURE, 1):
            axes[row, column].imshow(original)
            heat = gradcam(nets[exp], x.unsqueeze(0).to(rev.DEVICE), int(labels[index]))
            axes[row, column].imshow(heat, cmap="jet", alpha=.45, vmin=0, vmax=1)
            mark = "OK" if predictions[exp][index] == labels[index] else "ERR"
            axes[row, column].set_title(f"{DISPLAY[exp]} {mark}\n预测：{CLASSES[predictions[exp][index]]}", fontsize=9)
            axes[row, column].axis("off")
    fig.suptitle(title, fontsize=14)
    figure(name)


def plot_error_transitions(predictions, labels):
    base = predictions["S0"]
    fixed, broken = [], []
    for exp in STRUCTURE:
        fixed.append(int(((base != labels) & (predictions[exp] == labels)).sum()))
        broken.append(int(((base == labels) & (predictions[exp] != labels)).sum()))
    result = {exp: {"fixed": fixed[i], "broken": broken[i]} for i, exp in enumerate(STRUCTURE)}
    plot_error_transition_counts(result)
    return result


def plot_error_transition_counts(transitions):
    fixed = [transitions[exp]["fixed"] for exp in STRUCTURE]
    broken = [transitions[exp]["broken"] for exp in STRUCTURE]
    x = np.arange(len(STRUCTURE))
    plt.figure(figsize=(8, 4.3))
    plt.bar(x - .18, fixed, .36, label="纠正 CNN 错误")
    plt.bar(x + .18, broken, .36, label="新增错误")
    plt.xticks(x, [DISPLAY[e] for e in STRUCTURE], rotation=12)
    plt.ylabel("测试样本数")
    plt.title("相对统一 CNN 基线的预测变化")
    plt.grid(axis="y", alpha=.2)
    plt.legend()
    figure("10_error_transitions")


def main():
    if not (NEW / "frozen_structure.json").exists():
        raise RuntimeError("Architecture suite is not frozen")
    expected = [(name, seed) for name in STRUCTURE for seed in rev.SEEDS]
    for name, seed in expected:
        if not (NEW / f"{name}_{seed}" / "evaluation.json").exists():
            raise RuntimeError(f"Missing evaluation: {name}_{seed}")
    REPORT.mkdir(parents=True, exist_ok=True)
    plot_base_curves()
    plot_base_accuracy()
    plot_structure_curves()
    structure = structure_summary()
    plot_structure_results(structure)
    best = max(STRUCTURE, key=lambda name: structure[name]["mean"])
    confusion_and_per_class("E2")
    plot_misclassified_samples("E2")
    robustness = robustness_summary()
    plot_robustness(robustness)
    prediction_files = [NEW / f"{name}_42" / "clean_predictions.npz" for name in STRUCTURE]
    if all(path.exists() for path in prediction_files):
        samples, predictions, labels = shared_samples()
        plot_shared_gradcam(
            samples, predictions, labels, [0, 1, 2],
            "08_gradcam_changes", "结构变化后被纠正或退化的样本",
        )
        plot_shared_gradcam(
            samples, predictions, labels, [3, 4, 5],
            "09_gradcam_common", "四种模型的共同错误与共同正确样本",
        )
        transitions = plot_error_transitions(predictions, labels)
    else:
        previous = read(REPORT / "summary.json")
        samples = previous["shared_samples"]
        transitions = previous["transitions"]
        labels = torch.full((10000,), -1, dtype=torch.long)
        predictions = {exp: torch.full((10000,), -1, dtype=torch.long) for exp in STRUCTURE}
        for key, label in samples["labels"].items():
            index = int(key)
            labels[index] = int(label)
            for exp, predicted in samples["predictions"][key].items():
                predictions[exp][index] = int(predicted)
        plot_shared_gradcam(
            samples, predictions, labels, [0, 1, 2],
            "08_gradcam_changes", "结构变化后被纠正或退化的样本",
        )
        plot_shared_gradcam(
            samples, predictions, labels, [3, 4, 5],
            "09_gradcam_common", "四种模型的共同错误与共同正确样本",
        )
        plot_error_transition_counts(transitions)
    summary = {
        "best_structure": best,
        "structure": structure,
        "robustness": robustness,
        "shared_samples": samples,
        "transitions": transitions,
    }
    (REPORT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = []
    for name, values in structure.items():
        for seed, accuracy, validation in zip(rev.SEEDS, values["test"], values["val"]):
            rows.append({"protocol": "structure_45000_5000", "experiment": name, "seed": seed, "validation_accuracy_percent": validation, "test_accuracy_percent": accuracy, "parameters": values["parameters"]})
    with (REPORT / "structure_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    current_figures = {
        "01_base_curves", "02_base_accuracy", "03_e2_confusion", "04_e2_misclassified",
        "05_structure_curves", "06_structure_results", "07_robustness",
        "08_gradcam_changes", "09_gradcam_common", "10_error_transitions",
    }
    for path in FIG.glob("*.png"):
        if path.stem not in current_figures:
            path.unlink()
    print(REPORT, flush=True)


if __name__ == "__main__":
    main()


