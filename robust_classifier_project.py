#!/usr/bin/env python3
"""Adversarial robustness project: multiclass classifier + transfer FGSM attack + adversarial-training defense."""

import json
import os
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# Writable paths for headless plotting inside sandbox.
os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplconfig").resolve()))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(".cache").resolve()))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def squishy_softmax(yummy_logits: np.ndarray) -> np.ndarray:
    cool_shift = yummy_logits - np.max(yummy_logits, axis=1, keepdims=True)
    tiny_boom = np.exp(cool_shift)
    return tiny_boom / np.sum(tiny_boom, axis=1, keepdims=True)


def poke_loss_gradient(
    wobbly_model: LogisticRegression, snack_x: np.ndarray, true_label_boi: np.ndarray
) -> np.ndarray:
    jazzy_weights = wobbly_model.coef_
    jazzy_bias = wobbly_model.intercept_

    spicy_logits = snack_x @ jazzy_weights.T + jazzy_bias
    prob_party = squishy_softmax(spicy_logits)

    classy_count = jazzy_weights.shape[0]
    one_hot_rocket = np.eye(classy_count)[true_label_boi]

    wiggle = prob_party - one_hot_rocket
    grad_burrito = wiggle @ jazzy_weights
    return grad_burrito


def make_fgsm_owies(
    attack_brain: LogisticRegression,
    clean_snacks: np.ndarray,
    y_snacks: np.ndarray,
    boom_eps: float,
    min_clip: float = 0.0,
    max_clip: float = 1.0,
) -> np.ndarray:
    grumpy_grad = poke_loss_gradient(attack_brain, clean_snacks, y_snacks)
    evil_sprinkles = boom_eps * np.sign(grumpy_grad)
    attacked_snacks = np.clip(clean_snacks + evil_sprinkles, min_clip, max_clip)
    return attacked_snacks


def train_boring_brain(x_train_blob: np.ndarray, y_train_blob: np.ndarray) -> LogisticRegression:
    sleepy_brain = LogisticRegression(max_iter=1500, solver="lbfgs", random_state=42, n_jobs=1)
    sleepy_brain.fit(x_train_blob, y_train_blob)
    return sleepy_brain


def make_defense_brain(
    clean_x_train: np.ndarray, clean_y_train: np.ndarray, defense_eps: float
) -> LogisticRegression:
    starter_brain = train_boring_brain(clean_x_train, clean_y_train)
    chaos_clone_x = make_fgsm_owies(starter_brain, clean_x_train, clean_y_train, defense_eps)

    mega_x = np.vstack([clean_x_train, chaos_clone_x])
    mega_y = np.concatenate([clean_y_train, clean_y_train])

    defended_brain = train_boring_brain(mega_x, mega_y)
    return defended_brain


def evaluate_under_transfer_attack(
    victim_brain: LogisticRegression,
    attacker_brain: LogisticRegression,
    clean_x_test: np.ndarray,
    y_test_blob: np.ndarray,
    eps_list_zoo: list[float],
) -> dict:
    clean_pred = victim_brain.predict(clean_x_test)
    clean_acc = accuracy_score(y_test_blob, clean_pred)

    eps_to_acc = {}
    for tiny_eps in eps_list_zoo:
        bad_x = make_fgsm_owies(attacker_brain, clean_x_test, y_test_blob, tiny_eps)
        bad_pred = victim_brain.predict(bad_x)
        eps_to_acc[str(tiny_eps)] = float(accuracy_score(y_test_blob, bad_pred))

    return {
        "clean_accuracy": float(clean_acc),
        "transfer_attack_accuracy": eps_to_acc,
        "classification_report_clean": classification_report(
            y_test_blob, clean_pred, output_dict=True
        ),
        "confusion_matrix_clean": confusion_matrix(y_test_blob, clean_pred).tolist(),
    }


def evaluate_under_whitebox_attack(
    victim_brain: LogisticRegression,
    clean_x_test: np.ndarray,
    y_test_blob: np.ndarray,
    eps_list_zoo: list[float],
) -> dict:
    eps_to_acc = {}
    for tiny_eps in eps_list_zoo:
        bad_x = make_fgsm_owies(victim_brain, clean_x_test, y_test_blob, tiny_eps)
        bad_pred = victim_brain.predict(bad_x)
        eps_to_acc[str(tiny_eps)] = float(accuracy_score(y_test_blob, bad_pred))
    return eps_to_acc


def draw_pretty_plots(
    eps_list_zoo: list[float],
    base_stats: dict,
    shield_stats: dict,
    base_whitebox: dict,
    shield_whitebox: dict,
    output_folder: Path,
) -> None:
    output_folder.mkdir(parents=True, exist_ok=True)

    x_eps = np.array(eps_list_zoo)

    base_transfer = np.array([base_stats["transfer_attack_accuracy"][str(e)] for e in eps_list_zoo])
    shield_transfer = np.array([shield_stats["transfer_attack_accuracy"][str(e)] for e in eps_list_zoo])

    base_wb = np.array([base_whitebox[str(e)] for e in eps_list_zoo])
    shield_wb = np.array([shield_whitebox[str(e)] for e in eps_list_zoo])

    plt.figure(figsize=(8, 5))
    plt.plot(x_eps, base_transfer, marker="o", linewidth=2, label="Baseline (transfer attack)")
    plt.plot(x_eps, shield_transfer, marker="s", linewidth=2, label="Defense (transfer attack)")
    plt.xlabel("FGSM epsilon")
    plt.ylabel("Accuracy")
    plt.title("Primary Robustness Curve (Black-box Transfer FGSM)")
    plt.grid(alpha=0.3)
    plt.ylim(0.0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_folder / "transfer_robustness_curve.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(x_eps, base_wb, marker="o", linestyle="--", linewidth=2, label="Baseline (white-box)")
    plt.plot(x_eps, shield_wb, marker="s", linestyle="--", linewidth=2, label="Defense (white-box)")
    plt.xlabel("FGSM epsilon")
    plt.ylabel("Accuracy")
    plt.title("Secondary Check (White-box FGSM)")
    plt.grid(alpha=0.3)
    plt.ylim(0.0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_folder / "whitebox_robustness_curve.png", dpi=180)
    plt.close()

    labels = ["Clean", "Transfer eps=0.2"]
    base_bar = [base_stats["clean_accuracy"], base_stats["transfer_attack_accuracy"]["0.2"]]
    shield_bar = [shield_stats["clean_accuracy"], shield_stats["transfer_attack_accuracy"]["0.2"]]

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, base_bar, width, label="Baseline")
    plt.bar(x + width / 2, shield_bar, width, label="Defense")
    plt.xticks(x, labels)
    plt.ylabel("Accuracy")
    plt.title("Accuracy Comparison (Chosen Attack Scenario)")
    plt.ylim(0.0, 1.05)
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_folder / "chosen_attack_bar.png", dpi=180)
    plt.close()


def main() -> None:
    np.random.seed(42)

    goofy_data = load_digits()
    x_blob = goofy_data.data.astype(np.float32) / 16.0
    y_blob = goofy_data.target.astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        x_blob,
        y_blob,
        test_size=0.30,
        random_state=42,
        stratify=y_blob,
    )

    epsilon_party = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

    baseline_brain = train_boring_brain(x_train, y_train)
    defended_brain = make_defense_brain(x_train, y_train, defense_eps=0.10)

    # Chosen attacker: black-box FGSM crafted on baseline and transferred to victims.
    baseline_transfer_stats = evaluate_under_transfer_attack(
        baseline_brain, baseline_brain, x_test, y_test, epsilon_party
    )
    defense_transfer_stats = evaluate_under_transfer_attack(
        defended_brain, baseline_brain, x_test, y_test, epsilon_party
    )

    baseline_whitebox_stats = evaluate_under_whitebox_attack(
        baseline_brain, x_test, y_test, epsilon_party
    )
    defense_whitebox_stats = evaluate_under_whitebox_attack(
        defended_brain, x_test, y_test, epsilon_party
    )

    out_dir = Path("outputs")
    draw_pretty_plots(
        epsilon_party,
        baseline_transfer_stats,
        defense_transfer_stats,
        baseline_whitebox_stats,
        defense_whitebox_stats,
        out_dir,
    )

    everything_bagel = {
        "dataset": "sklearn digits",
        "model": "multiclass logistic regression",
        "chosen_attack": "FGSM transfer attack (black-box): crafted on baseline, tested on both models",
        "defense": "adversarial training with FGSM-augmented data",
        "defense_training_epsilon": 0.10,
        "epsilons": epsilon_party,
        "baseline_transfer_eval": baseline_transfer_stats,
        "defense_transfer_eval": defense_transfer_stats,
        "baseline_whitebox_eval": baseline_whitebox_stats,
        "defense_whitebox_eval": defense_whitebox_stats,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(everything_bagel, f, indent=2)

    print("=== Clean Accuracy ===")
    print(f"Baseline: {baseline_transfer_stats['clean_accuracy']:.4f}")
    print(f"Defense : {defense_transfer_stats['clean_accuracy']:.4f}")

    print("\n=== Chosen Attack: Transfer FGSM (crafted on baseline) ===")
    for e in epsilon_party:
        print(
            f"eps={e:.2f} | Baseline={baseline_transfer_stats['transfer_attack_accuracy'][str(e)]:.4f} | "
            f"Defense={defense_transfer_stats['transfer_attack_accuracy'][str(e)]:.4f}"
        )

    print("\n=== Secondary Check: White-box FGSM ===")
    for e in epsilon_party:
        print(
            f"eps={e:.2f} | Baseline={baseline_whitebox_stats[str(e)]:.4f} | "
            f"Defense={defense_whitebox_stats[str(e)]:.4f}"
        )

    print("\nSaved files:")
    print("- outputs/experiment_results.json")
    print("- outputs/transfer_robustness_curve.png")
    print("- outputs/whitebox_robustness_curve.png")
    print("- outputs/chosen_attack_bar.png")


if __name__ == "__main__":
    main()
