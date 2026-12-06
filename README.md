# 🧠 Multi-Pass Inner Dialogue & Dynamic Edge Routing in PyTorch

**Author:** Arsenii Shabrov  
**Framework:** PyTorch, Scikit-Learn, NumPy  

---

## 📌 Overview & Core Concepts

Standard feed-forward networks (`MLP`, `MoE`) process inputs in a single static pass over fixed synaptic pathways. In this repository, we implement and benchmark **six dynamic multi-pass and conditional-routing architectures** inspired by cognitive inner dialogue and biological structural coupling:

1. **Multi-Pass Inner Dialogue MoE (`Mean Broadcast` & `Ring Whisper 1←2←3←1`):** Three sub-networks first evaluate the raw input $X$, exchange their initial hypotheses (via consensus averaging or cyclic ring whispering), and run a second reflective pass before a meta-analyzer issues the final decision.
2. **Two-Step Phase-Separated Activation (`[-1..0 | 0..1]`):** Separates external perception (`[0, +1]`) from internal reflection (`[-1, 0]`), allowing units to distinguish primary sensory inputs from recurrent internal feedback.
3. **Decile Interval-Gated Edges (`1/10` Range Filters):** Equips connections with Gaussian bandpass filters tuned to specific deciles of the signal, dynamically activating different sub-graphs between Pass 1 and Pass 2.
4. **Low-Rank Route Determiners (`Send / Receive Gates`):** Uses compact routing heads to dynamically open and close sender/receiver pathways across dialogue passes without exploding parameter counts.
5. **Contrastive Error-Corrector + 44-Expert Diagnostic Atlas MoE:** Combines a positive predictor, a negative error-vector corrector, a dual-opinion critic, and 41 frozen sub-networks trained on systematic decile perturbations.

---

## 📊 10-Dataset × 5-Seed Stress Benchmark (400 Total Runs)

All architectures were evaluated across **10 diverse tasks** (`5` random seeds: `42, 100, 777, 2024, 9999`), spanning nonlinear geometry, label noise traps, chaotic time-series forecasting (`+5 steps`), out-of-distribution magnitude shifts (`×2.5`), `30%` sensor dropout, and continual learning.

| Architecture | Overall Mean (10 Tasks) | Future Chaos (`+5 Steps`) | OOD Scale Shift (`×2.5`) | Digits `8×8` (10-Class) | Breast Cancer (Medical) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dial + Interval-1/10 Edges** | **`83.97%`** | `57.01%` | `89.60%` | `96.31%` | `97.48%` |
| **Standard MLP (Baseline)** | `83.41%` | `56.92%` | `92.60%` | `96.89%` | `97.90%` |
| **Dialogue: Ring Whisper (`1←2←3←1`)** | `83.11%` | `57.19%` | **`93.20%`** | `96.67%` | `97.76%` |
| **Dialogue: Mean Broadcast** | `82.89%` | `57.19%` | `92.80%` | **`97.16%`** | `97.76%` |
| **Dial + Low-Rank Determiner** | `82.16%` | `57.19%` | `91.10%` | `96.62%` | **`98.32%`** |
| **Standard MoE (Baseline)** | `81.78%` | `55.20%` | `91.50%` | `96.84%` | `97.90%` |
| **Contrastive + 44-Atlas MoE** | `81.06%` | `56.65%` | `85.80%` | `96.18%` | **`98.32%`** |
| **Two-Step Act `[-1..0\|0..1]` + Ring** | `77.58%` | **`60.90%`** | `81.70%` | `96.18%` | `97.48%` |

---

## 🔍 Honest Ablation Findings

* **Where Multi-Pass Dialogue Shines:** On dynamic **chaotic time-series forecasting (`+5 steps`)**, `Two-Step Act + Ring Whisper` reaches **`60.90%`** vs. `56.92%` for `Standard MLP` (`+3.98%`). On **out-of-distribution scale generalization (`×2.5`)**, `Dialogue: Ring Whisper` leads with **`93.20%`** vs. `92.60%` (`MLP`) and `91.50%` (`MoE`).
* **Control Ablation on Raw Binary Parity:** An isolated 5-seed control test on unscaled binary `10-bit Parity XOR` demonstrated that `StandardScaler` preprocessing and initialization variance accounted for the earlier spike (`76.80%`), whereas unscaled binary accuracy remains near chance (`53.60%–56.40%`). Reporting this ablation ensures strict scientific transparency.

---

## 🚀 Quick Start

```bash
git clone https://github.com
cd Multi-Pass-Inner-Dialogue-Dynamic-Routing-PyTorch
pip install torch scikit-learn numpy
python dynamic_dialogue_benchmark.py
```
