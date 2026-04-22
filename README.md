# ARYA PRAMAN: Inference-Time Scaling codebase (AIMO3)

This repository contains the core components and "tricks" used to achieve **40/50** on the AI Mathematical Olympiad (AIMO3) Progress Prize 3 Leaderboard.

## The 40/50 Secret Sauce

Achieving 40/50 under a strict Kaggle single-GPU constraint required abandoning traditional "deep-search" and instead prioritizing **generative diversity** and **entropy-based filtering**. 

Here are the 4 main architectural changes that unlocked the top-tier score:

### 1. The Diversity Pivot (Disabling Top-P)
*Code: `src/sampling_engine.py`*

Standard implementations use low temperatures ($T=0.6$) and Top-P filtering to ensure "safe" code generation. This causes **Correlation Traps**—where independent agents make the exact same algebraic error.
We run `vLLM` with **Temperature = 1.0** and **Top-P = 1.0**. This exposes the full vocabulary to the model, maximizing sampling variance so that 8 parallel agents take completely different structural approaches to the math problem. 

### 2. The Advanced Entropy Voting System (AEVS)
*Code: `src/aevs_consensus.py`*

Instead of treating all votes equally, AEVS calculates the Shannon Entropy ($H$) of the generated reasoning trace using token log-probabilities. 
- Votes are weighted by $\frac{1}{H}$.
- Traces with high uncertainty (high entropy) are heavily penalized.
- It uses a dual-pathway system: If a consensus forms early, it exits via a **Tier-1 Fast Path**. If agents disagree, it triggers a **Tier-2 Diversity Path** that filters out mathematically redundant paths using Determinantal Point Processes (DPP).

### 3. Stateful execution via Persistent Sandboxes
*Code: `src/sandbox_env.py`*

The standard Kaggle `subprocess.run()` loses all Python variables between tool calls. 
By bootstrapping a **Praman Sandbox Fleet** of persistent Jupyter kernels, agents can define variables in `Turn 1` and plot or manipulate them in `Turn 5`. Furthermore, we pre-inject `mpmath` with 100-digit precision and `PSLQ` to anchor fuzzy numerical drift into exact symbolic truths (e.g. recovering exact fractions from 0.333...).

### 4. Flat Budget Allocation (Surviving the 9-hour limit)
*Code: `src/budget_allocator.py`*

Because our agents explore wide hypothesis trees, difficult problems will easily timeout. We designed a strict `AdaptiveBudgetAllocator` that calculates `time_elapsed` and reserves a guaranteed base budget for all *future* problems before granting surplus compute to the current one. This ensures we never miss scoring an easy problem at the end of the set just because the model got stuck on a geometry problem in the middle.

---

## Directory Structure
- `src/aevs_consensus.py`: Entropy calculation and dual-tier voting logic.
- `src/sampling_engine.py`: Optimal FP8 KV-Cache serving configurations.
- `src/budget_allocator.py`: Wall-clock protection limits.
- `src/sandbox_env.py`: The persistent Jupyter kernel injection logic.
