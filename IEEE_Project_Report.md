# Robust Multiclass Classification Under Adversarial Attack: FGSM Transfer Attack and Adversarial Training Defense

## Abstract
Adversarial perturbations can significantly degrade machine learning classifier performance even when perturbations are small. This project designs a normal multiclass classifier for handwritten digit recognition and evaluates its robustness under a gradient-based adversarial attack. A multiclass Logistic Regression model is trained on the scikit-learn Digits dataset. The chosen attack strategy is Fast Gradient Sign Method (FGSM) in a transfer (black-box) setting, where adversarial examples are crafted using a surrogate baseline model and then evaluated on both baseline and defended models. The defense strategy is adversarial training by augmenting the training set with FGSM-generated samples. Results show that the defense substantially improves robustness under the chosen transfer attack across all tested perturbation magnitudes, at a modest cost in clean-data accuracy. Additional white-box evaluation is included to show defense limits.

## Keywords
Adversarial Machine Learning, Multiclass Classification, FGSM, Transfer Attack, Adversarial Training, Robustness Evaluation

## Main Body

### A. Significance of the Topic
Modern classifiers often achieve high clean-data accuracy but can be fragile under adversarial perturbations. Robustness is critical in security-sensitive applications (authentication, healthcare, autonomous systems) where malicious inputs can cause unsafe decisions. Therefore, evaluating both attack strength and defensive effectiveness is an essential step in trustworthy ML system design.

### B. Problem to be Solved
The project addresses three linked tasks:
1. Build a normal multiclass classifier with strong standard performance.
2. Choose an attack method and quantify robustness degradation.
3. Choose a defense strategy and evaluate whether robustness improves.

Concretely, we must compare baseline and defended models on both clean and adversarial examples, and interpret the tradeoff between standard accuracy and adversarial robustness.

### C. Project Solution

#### 1) Dataset and Model
- Dataset: `sklearn.datasets.load_digits` (10-class handwritten digits, 64 features).
- Preprocessing: feature scaling to `[0, 1]` by dividing by `16.0`.
- Split: 70% train, 30% test, stratified.
- Classifier: multiclass Logistic Regression (softmax / multinomial behavior with `lbfgs`).

#### 2) Attack Strategy (Chosen)
- Attack: FGSM (Fast Gradient Sign Method).
- Scenario: **black-box transfer attack**.
- Procedure: adversarial examples are generated from the baseline model gradients and then transferred to target models (baseline and defended).

FGSM update:
\[
\mathbf{x}_{adv} = \mathrm{clip}(\mathbf{x} + \epsilon\,\mathrm{sign}(\nabla_{\mathbf{x}}\mathcal{L}(\theta,\mathbf{x},y)))
\]

#### 3) Defense Strategy
- Defense: adversarial training via data augmentation.
- Method: generate FGSM adversarial examples on the training set (`epsilon=0.10`), then retrain on combined clean + adversarial training data.

#### 4) Evaluation Setup
- Primary robustness test: transfer FGSM accuracy for `epsilon \in {0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30}`.
- Secondary test: white-box FGSM on each model itself (to show defense limitations).
- Metrics: accuracy on clean and adversarial test sets.

### D. Evaluation of Experimental Results

#### 1) Clean Accuracy
- Baseline: **0.9667**
- Defense model: **0.9444**

The defense reduces clean accuracy slightly (about 2.22 percentage points), which is a common robustness tradeoff.

#### 2) Primary Result: Transfer FGSM Robustness (Chosen Attack)
| Epsilon | Baseline Accuracy | Defense Accuracy |
|---|---:|---:|
| 0.00 | 0.9667 | 0.9444 |
| 0.05 | 0.8574 | 0.9222 |
| 0.10 | 0.6426 | 0.8759 |
| 0.15 | 0.3722 | 0.8185 |
| 0.20 | 0.1056 | 0.7204 |
| 0.25 | 0.0130 | 0.5648 |
| 0.30 | 0.0000 | 0.4185 |

Observation: the defense is significantly more robust under the selected transfer attack at all nonzero epsilon values. At `epsilon=0.20`, defended accuracy is `0.7204` versus baseline `0.1056`.

#### 3) Secondary Result: White-box FGSM Check
Under white-box FGSM, the defended model still degrades quickly at higher epsilon. This indicates that while adversarial training improves transfer robustness, strong white-box robustness remains challenging.

#### 4) Plots
Generated figures:
- `outputs/transfer_robustness_curve.png`
- `outputs/whitebox_robustness_curve.png`
- `outputs/chosen_attack_bar.png`

## Conclusion
This project successfully implemented a multiclass classifier, an FGSM attack strategy, and a defense strategy using adversarial training. The defense is effective for the chosen black-box transfer attack and greatly improves adversarial accuracy, while slightly decreasing clean accuracy. Additional white-box testing shows remaining vulnerabilities, highlighting that defense effectiveness depends on threat model assumptions. Future work can include stronger defenses (multi-step adversarial training, certified methods) and more advanced attacks (PGD, CW).

## References
[1] I. J. Goodfellow, J. Shlens, and C. Szegedy, “Explaining and Harnessing Adversarial Examples,” *arXiv preprint arXiv:1412.6572*, 2014.

[2] N. Papernot et al., “Practical Black-Box Attacks against Machine Learning,” *ASIA CCS*, 2017.

[3] F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[4] scikit-learn developers, “The Digits Dataset,” [Online]. Available: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html

## Implementation Code
The full implementation code is provided in:
- `robust_classifier_project.py`

```python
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
```
