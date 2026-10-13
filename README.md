<div align="center">

# Predictive Geometry of Markets

### A JEPA Research Journal

**Self-supervised world-models for financial time series - the architectures, the breakthroughs, and the dead ends.**

[![Read the Preprint](https://img.shields.io/badge/📖_Read_the_Preprint-114_pages-1f6feb?style=for-the-badge)](./predictive_geometry_of_markets_deSully_v1.pdf)

![Status](https://img.shields.io/badge/status-working_preprint-orange)
![Framework](https://img.shields.io/badge/framework-PyTorch-ee4c2c)
![Topics](https://img.shields.io/badge/topics-JEPA_·_SSL_·_RL_·_World--Models-6f42c1)
![Chapters](https://img.shields.io/badge/chapters-22-2ea44f)

*Chuck de Sully · 2026*

</div>

---

## TL;DR

Most machine learning on markets tries to predict the next price. This project bets that the useful structure is not the next number — it is **the configuration the market is in, and how that configuration evolves**.

Over a five-month research program, I built and dismantled roughly a dozen architectures that learn a *geometry of market states* using **Joint Embedding Predictive Architectures (JEPA)**, then trained downstream policies to act on that geometry. The result is a 114-page research journal that treats failures as first-class results. It covers what actually moved the needle, what never did, and the methodology that caught a +60% backtest that turned out to be an illusion.

> **The headline finding:** the representation of price and the discipline of training mattered far more than the choice of network.

---

## The Core Bet

Instead of regressing tomorrow's return, a JEPA predicts the **embedding** of a future observation inside a representation the model is learning at the same time:

$$
\mathcal{L}_{\text{JEPA}} = d\Big(p_\phi\big(f_\theta(x)\big),\ \text{sg}\big[f_{\bar\theta}(y)\big]\Big)
$$

The encoder is free to decide that two superficially different price windows are "the same situation" and that tomorrow's state is a short, predictable hop from today's, even when tomorrow's price is not. The goal is a **world-model**, not a point forecast.

Markets make this hard, and the book is organized around three recurring adversaries:

| Adversary | Why it's dangerous | Where it's fought |
|---|---|---|
| **Collapse** | The model invents its own targets, so mapping everything to one point gives zero loss and zero information. | Ch 3, 6, 11, 15, 20, 21 |
| **Moving goal posts** | Letting gradient into the target encoder is powerful and destabilizing in equal measure. | Ch 4, 8, 18, 20 |
| **No ground truth** | On markets, "downstream" means out-of-sample money — exactly where overfitting and look-ahead leakage hide. | Ch 5, 17, 19 |

---

## The Research Arc

```mermaid
flowchart LR
    A["Multi-Head<br/>Concept JEPA"] --> B["Spectral Gated<br/>Network"]
    B --> C["V-JEPA<br/>Sequence Turn"]
    C --> D["Independent<br/>Concept Slots"]
    D --> E["Reward-Driven &<br/>Dopamine JEPA"]
    E --> F["Action-Conditioned<br/>World-Models"]
    F --> G["VAE → Critic →<br/>JEPA → RL Stack"]
    G --> H["Discrete-Codebook<br/>World-Model + Planning"]

    style A fill:#e8f0fe,stroke:#1f6feb
    style H fill:#e6f4ea,stroke:#2ea44f
```

Every architecture is a response to a specific way its predecessor was unsatisfying. Shared embedders collapsed concepts, so distinct embedders were added. Continuous prediction smeared toward the conditional mean, so the latent space was discretized. Because of this lineage, each component has a documented reason for existing.

### The current frontier: a discrete world-model you can plan against

```mermaid
flowchart TB
    P["Price series"] --> R["Multi-scale EMA z-scores<br/>→ windowed DCT"]
    R --> V["VAE encoder<br/>(denoising perception)"]
    V -->|"μ (detached)"| J["JEPA<br/>(predictive geometry)"]
    J --> Q["Discrete codebook<br/>(budgeted dynamic codes)"]
    Q --> PI["Policy / allocator"]
    Q --> WM["Factorized world-model<br/>move-head + code-head"]
    WM --> PL["One-step planning overlay<br/>trust-weighted tilt + CASH gate"]
    PL --> PI
    C["Critic"] -.->|"allowed: shapes encoder"| V
    PI -.->|"RL gradient contained<br/>to JEPA layer"| J
```

---

## Highlights

### 🔬 Findings

- **Reward scale was the model.** A policy that refused to sell during drawdowns didn't have a representation problem. It had a *vanishing-gradient problem caused by the reward's scale* (daily returns ≈ 10⁻²). Fixing the scale produced the single largest jump in capability in the whole program. (Ch 12)
- **Attention carries the nonlinearity.** A variance-guided linearization method showed the predictor's transformer feed-forward blocks could go *fully linear* without degrading evaluation. The self-attention did the nonlinear work, while the per-slot feature adapters were the true nonlinear bottleneck. (Ch 16)
- **A beautifully organized space the forecaster couldn't navigate.** A prototype head separated up-moves from down-moves with ~90% accuracy on ground-truth embedding deltas, but the predictor's own forecasts reached only ~54%. Defining the right metric, the *gap* between those two numbers, is what made the representation honest. (Ch 18)
- **Profitable without predicting direction.** A critic-free policy beat buy-and-hold with directional accuracy barely above chance (~52–53%). The edge came from *asymmetric capture*: participating more in up-moves than down-moves. That was diagnosed as a reflex rather than understanding, which motivated building the geometry explicitly. (Ch 13)
- **Let the critic shape perception, not the profit gradient.** Allowing slow, distributional critic gradients into the VAE encoder roughly doubled Sharpe, while raw RL gradients stayed firewalled from it. (Ch 20)
- **Discretization escapes conditional-mean collapse.** Turning intractable continuous next-embedding regression into categorical prediction over a learned codebook was the cleanest fix for a collapse that had followed every continuous predictor. (Ch 21)

### 🧪 Original mechanisms

| Mechanism | Idea | Ch |
|---|---|---|
| **Budgeted dynamic codes** | Instead of randomly reseeding dead codebook entries, *split the highest-error live code*. This keeps the vocabulary size fixed while moving resolution to where the market is most ambiguous. | 21 |
| **Factorized code predictor** | Separate *whether* the regime moves (rare-event head) from *where* it moves (transition-only head) to defeat persistence collapse in heavily overlapping windows. | 21 |
| **Signed prototype loss ("dopamine")** | Route gradients by the *sign* of reward-prediction error: pleasure may move the goal posts, pain may not. | 13 |
| **Variance-guided linearization** | Learnable per-neuron activation blends, pushed to exact zero with ISTA soft-thresholding on a tightening variance-percentile schedule, which reveals the "discovered architecture." | 16 |
| **Self-indexed reward** | An EMA-teacher copy of the policy serves as a moving benchmark. Beating your past self becomes a self-play autocurriculum. | 21 |
| **Frequency-banded concept experts** | Spectral bands of differing predictability, each with its own JEPA heads, gated by their own predictive competence. | 7 |
| **"Shutter speed" representation** | Multi-scale EMA z-scores of log price, transformed with a rolling DCT. This was the one component that outlived every architecture built on top of it. | 2 |

### 🛡️ Methodology: The Leakage Adversary

> *"Suspicion should scale with performance."*

**The +60% that wasn't.** A rotating-portfolio engine produced a spectacular ~+60% return. The forensics toolkit traced it to a backward-constructed "on-ramp" history for newly added assets. That synthetic past was a function of future prices, so the train/test split was clean while the *features* were contaminated. Once the leak was removed, the result collapsed back to baseline. (Ch 17)

**The 1.22 Sharpe that learned nothing.** A multi-asset RL policy reported a net Sharpe of ≈1.22. A diagnostic showed it was sitting at a uniform 1/31 allocation, and an equal-weight baseline added specifically to expose this scored ≈1.25. A symmetry argument explains why permutation-symmetric penalties have *zero directional gradient* at that fixed point. (Ch 19)

**The standing forensic checklist** (Ch 5):

- [x] Walk-forward simulation with explicit no-lookahead verification
- [x] Permutation / shuffle tests — if performance survives, it was never signal
- [x] Allocation–return correlation and payoff-asymmetry checks
- [x] Rolling out-of-sample Sharpe, not a single aggregate
- [x] OOS-rebased equity curves with a visible split line
- [x] A dumb, non-ML baseline that any claimed alpha must beat
- [x] Personally trace one feature through the pipeline to prove it cannot see the future

---

## What Actually Moved the Needle

From the book's closing chapter, ranked by impact. Most of these are not architectures:

1. **Reward scale and shape.** The reward, not the network, was the model.
2. **Honest-evaluation discipline.** It didn't improve performance; it improved *truth*.
3. **Gradient-routing discipline.** For every signal, decide whether it flows into the encoder, moves the target, or is a detached hint.
4. **The frequency representation.** The most transferable single decision in the project.
5. **Anti-collapse infrastructure.** SigReg / Epps–Pulley, covariance regularization, repulsion, FSQ, code-splitting.
6. **Discretization.** The escape from conditional-mean collapse.
7. **Diagnostics over loss curves.** Every silent failure that was caught was caught by a diagnostic that the loss curve had concealed.

---

## Reading Guide

Each chapter is written to stand alone as a short research paper: motivation, method, what was tried, findings and pivots, and open questions.

| If you are... | Start with |
|---|---|
| A **self-supervised learning** researcher | Ch 1 (thesis) → Ch 3 (anti-collapse) → Ch 16 (discovered architectures) → Ch 21 (discrete world-model) |
| A **reinforcement learning** practitioner | Ch 12 (reward scale) → Ch 13 (dopamine / critic-free) → Ch 19 (portfolio traps) → Ch 20 (gradient law) |
| A **quant** or anyone evaluating models | Ch 5 (leakage doctrine) → Ch 17 (the +60% reckoning) → Ch 19 (equal-weight trap) → Ch 22 (honest assessment) |
| **Short on time** | Ch 1, then Ch 22 |

<details>
<summary><b>Full table of contents</b></summary>

| Part | Chapter | Page |
|---|---|---|
| **I — Foundations** | 1. The Thesis: Why Predict in Embedding Space | 6 |
| | 2. A Frequency-Domain Representation of Price | 9 |
| | 3. Keeping Representations Alive: Anti-Collapse & Independence | 12 |
| | 4. Moving the Goal Posts: Gradient-Flow Discipline | 16 |
| | 5. The Leakage Adversary: Look-Ahead Bias & Honest Evaluation | 19 |
| **II — The Gated Concept-JEPA Lineage** | 6. Multi-Head Concept JEPA & Translator–Prototype Gating | 23 |
| | 7. The Spectral Predictive Gating Network | 28 |
| | 8. Two-Phase Training, the Cross-Attention Trader & Gate Pathologies | 33 |
| | 9. A Physics-Inspired EMA Baseline | 38 |
| **III — The Sequence Turn** | 10. From Frames to Sequences (V-JEPA) & the Clean Rewrite | 43 |
| **IV — Slots, Rewards & the RL Turn** | 11. Slots & Statistical Independence | 50 |
| | 12. The Reward-Scale Breakthrough | 56 |
| | 13. Reward-Driven, Dopamine & Duality JEPA | 60 |
| **V — World-Models, Exposure & Geometry** | 14. Action-Conditioned World-Models, Exposure Proxies & Hyperbolic Geometry | 67 |
| | 15. Opening the Black Box: Probing & Interpretability | 72 |
| | 16. Discovered Architectures: Variance-Guided Linearization | 77 |
| **VI — Portfolios & Honest Evaluation** | 17. Relative-Strength Portfolios & the Look-Ahead Reckoning | 83 |
| | 18. Decoupling Prediction from Allocation | 86 |
| **VII — The VAE–JEPA–RL Synthesis** | 19. Multi-Asset Portfolio RL: Traps, Collapse & Rotation | 92 |
| | 20. The VAE → Critic → JEPA → RL-Critic Stack | 98 |
| **VIII — Discrete World-Models & Planning** | 21. Discrete-Codebook JEPA, Self-Indexed Rewards & Planning | 105 |
| **IX — Reflections** | 22. What Moved the Needle & Open Problems | 111 |

</details>

---

## Open Problems

These are the threads I think are most promising, and I'd welcome collaboration on any of them:

- **Multi-step planning.** The discrete world-model currently plans one step ahead. True latent rollouts are the natural next step, and the discretization was built largely to make them possible.
- **Shared geometry across assets.** Can one self-supervised geometry transfer to unseen assets? This is the most plausible route to real generalization, and the least explored.
- **The purity-versus-profit boundary.** When should the objective of making money be allowed to reshape the representation of the world? The book's current answer is graded: slow, distributional signals may touch the encoder, and fast, high-variance profit gradients may not. That answer is not final.
- **The fundamental question.** Can a JEPA-style world-model robustly beat simple baselines out-of-sample on real markets? This work doesn't answer that. It does make the question much better posed.

---

## Status & Honesty Note

This is a **working preprint**, not a peer-reviewed publication. In keeping with the book's own evaluation doctrine, quantitative results that have not yet been reconciled against saved experiment logs and re-audited for leakage are marked `[RESULT TK]`. **No claim of a profitable trading system is made or implied.** The contribution is methodological: a map of the terrain, including the cliffs.

*Nothing here is financial advice.*

---

## Citation

```bibtex
@misc{desully2026predictive,
  author = {de Sully, Chuck},
  title  = {Predictive Geometry of Markets: A JEPA Research Journal},
  year   = {2026},
  note   = {Working preprint},
  url    = {https://github.com/cdesully/ML_Research}
}
```

---

## About the Author

**Chuck de Sully** is an AI/ML research engineer and Staff Software Engineer with an M.S. in Artificial Intelligence from Johns Hopkins University. His research spans self-supervised representation learning, reinforcement learning, evolutionary optimization, and the interpretability of learned systems. He is particularly interested in understanding *why* models work, not only *whether* they do.

[LinkedIn](https://linkedin.com/in/chuckdesully).
