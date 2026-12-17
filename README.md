# stopcast

[![CI](https://github.com/etelleschaves/stopcast/actions/workflows/ci.yml/badge.svg)](https://github.com/etelleschaves/stopcast/actions/workflows/ci.yml)

Selection-safe early stopping; identification of the step to roll back to; and non-destructive checkpoints, all for coding agents.

At some point most runs will start heading off in an unproductive direction. It may then be many, perhaps dozens, of steps and corresponding edits and tests until some maximum number of steps is reached. Conversely, many runs will continue to make further edits, and test, well after making an edit which passes all tests, and some percentage of these will then fail one or more tests. So there is wastage of compute at both extremes of a run.

`stopcast` processes a common format of per-step data from a variety of agents and harnesses (OpenHands, SWE-agent, Antigravity, Claude Code). It can be used as a library, evaluated on **73,100 real runs** (none synthetic), or as a stand-alone command-line tool to monitor current runs, give a conformal p-value indicating likelihood of eventual failure, identify the step to roll back to, and take a checkpoint at each step passing all tests.

---

## Real-Data Findings (`73,100` Public Trajectories)

The runs used for training and evaluation are from: `nebius/SWE-rebench-openhands-trajectories`, `67,074` runs over `1,823` repos, divided `60:20:20` train:calibration:test (`42,305` / `13,265` / `11,504`), with no overlap of repos between sets; and `SWE-bench/SWE-smith-trajectories`, `6,026` runs (`tool` shards `0000`–`0001`) over `125` repos, reserved to test generalization to a different distribution of agents, models and repos.

There are two obvious observations about the raw data. Almost all resolved runs continue beyond the step at which they make their last edit to source code: `99.14%` for SWE-rebench, a mean of `10.44` steps, `22.27%` of resolved-run tokens; `98.02%` for SWE-smith. And a large proportion fail one or more tests after previously passing all: `65.98%` for SWE-rebench.

### 1. Negative Stopping on Unseen Repositories (`341` repos, `11,504` runs)

![Unseen-Repo Early Stopping Frontier](artifacts/pareto_unseen_repos.svg)

| Policy | Target $\alpha$ | False-Abort Rate | Failed-Run Recall | Failed Steps Saved | Failed Tokens Saved | Total Tokens Saved | Net Resolve Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No Stop | — | 0.00% | 0.0% | 0.0% | 0.0% | 0.0% | 50.94% |
| Fixed Step Cap (`T=93`, cal p95) | 0.05 | 5.19% | 16.4% | 1.3% | 1.3% | 0.9% | 48.30% |
| Fixed Step Cap (`T=81`, cal p90) | 0.10 | 10.63% | 26.3% | 5.0% | 5.5% | 4.0% | 45.52% |
| Heuristic Loop-Killer | — | 35.12% | 50.3% | 30.2% | 30.9% | 26.2% | 33.05% |
| Naive Per-Step Threshold (peeking bug) | 0.05 | 15.73% | 37.4% | 18.5% | 20.0% | 14.8% | 42.92% |
| **Stopcast LogReg Conformal** | **0.05** | **6.06%** | **18.1%** | **6.7%** | **7.1%** | **4.9%** | **47.85%** |
| **Stopcast LightGBM Conformal** | **0.02** | **1.93%** | **9.6%** | **3.2%** | **3.5%** | **2.2%** | **49.96%** |
| **Stopcast LightGBM Conformal** | **0.05** | **5.63%** | **19.1%** | **7.5%** | **8.1%** | **5.5%** | **48.07%** |
| **Stopcast LightGBM Conformal** | **0.10** | **11.37%** | **30.0%** | **13.6%** | **14.9%** | **10.8%** | **45.15%** |

As you might expect, stopping when some criterion first exceeds its 95th percentile over all steps gives too many false positives, `15.73%` instead of `5%`. A variety of ad-hoc criteria to terminate loops all result in unacceptable numbers of true positives being aborted: `35.12%` for OpenHands, `59.60%` for SWE-smith. The selection-safe procedure aborts `6.1` times as many tokens of failed runs as imposing a comparable fixed maximum number of steps. LightGBM gives only slightly better performance than logistic regression (`8.13%` vs `7.14%` of tokens of failed runs aborted), suggesting most of the benefit is from the set of features and the procedure itself, not from depth of trees. A compact zero-pickle JSON export of the calibrated logistic model ships bundled in the package (`artifacts/stopcast_default_conformal.json`).

### 2. Repo-Clustered (Inverse-Size Weighted) Conformal Calibration

| Calibration Method (`LightGBM`) | Target $\alpha$ | Threshold | Micro Trajectory FAR | Macro Per-Repo FAR | Failed Tokens Saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooled Conformal | 0.02 | 0.8515 | 1.93% | 2.89% | 3.52% |
| **Repo-Clustered Weighted Conformal** | **0.02** | **0.8610** | **1.43%** | **1.95%** | **2.64%** |
| Pooled Conformal | 0.05 | 0.8104 | 5.63% | 6.34% | 8.13% |
| **Repo-Clustered Weighted Conformal** | **0.05** | **0.8187** | **4.57%** | **5.38%** | **7.16%** |
| Pooled Conformal | 0.10 | 0.7651 | 11.37% | 11.93% | 14.85% |
| **Repo-Clustered Weighted Conformal** | **0.10** | **0.7707** | **10.68%** | **11.39%** | **14.06%** |

As there can be very many issues per repository in SWE-rebench, giving equal weight to each trajectory when calculating the calibration quantile would give undue influence to large repositories. If instead we weight each trajectory by `1` over the number of issues in the relevant repository, that is, so each repository has total weight `1`, we see improved coverage for all `3` desired levels of `alpha` on unseen repositories. In particular the macro false-abort rate over all repositories is `1.95%` rather than `2.89%` for `alpha=0.02`, and the micro false-abort rate is `4.57%` instead of `5.63%` for `alpha=0.05`, while still avoiding `7.16%` of tokens which would otherwise be used in a failed run.

### 3. Positive Stopping vs. Live Git Checkpointing

| Policy | Target $\alpha$ | Premature-Lock Rate | Valid Locks | Post-Edit Lag Steps Saved | Post-Edit Lag Tokens Saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Heuristic (tests green + 3 idle steps) | — | 38.26% | 1,305 | 12.1% | 10.1% |
| **Stopcast Positive Conformal** | **0.05** | **3.68%** | **725** | **3.3%** | **2.2%** |
| **Stopcast Positive Conformal** | **0.10** | **7.65%** | **1,219** | **6.4%** | **4.4%** |

To assess performance stopping successful runs, we count any lock prior to the last edit to source code (or on a failed run) as premature. Bounding premature locks at `5%` allows stopping only `3.3%` of steps following the last edit. It would be unsafe to assume that because all tests currently pass there are no further tests that may fail, so when monitoring live runs we instead take a checkpoint. If further edits are desirable there is no harm done; if the run subsequently fails one or more tests we can restore.

### 4. Cross-Harness Distribution Shift (`OpenHands / Qwen3` → `SWE-agent / Claude & GPT-4o`)

![Cross-Harness Distribution Shift](artifacts/ood_shift_recovery.svg)

| Policy on SWE-smith (`6,026` runs) | Target $\alpha$ | False-Abort Rate | Failed Recall | Failed Steps Saved | Failed Tokens Saved | Net Resolve Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OOD Heuristic Loop-Killer | — | 59.60% | 58.9% | 50.5% | 34.6% | 19.28% |
| Zero-Shot Transfer (OpenHands threshold) | 0.05 | 0.56% | 2.3% | 0.8% | 0.7% | 47.46% |
| Few-Shot 1-Param Recalibration (`15%` target repos, frozen LightGBM) | 0.05 | 2.79% | 10.1% | 4.3% | 3.8% | 49.65% |
| **Online ACI Recalibration (streaming, zero pre-calibration)** | **0.05** | **3.96%** | **11.7%** | **5.5%** | **4.7%** | **45.83%** |

Runs in the SWE-smith data set are much shorter, mean `24` steps compared to `58`. So applying the threshold derived from OpenHands should be very conservative. Re-estimating just the single scalar threshold on target repos (or updating it online via ACI) gives `5.6` to `6.8` times as many tokens of failed runs aborted, still with less than `5%` true positives aborted. No re-training of any of the underlying trees was done. On the other hand, no positive locks were made zero-shot, indicating a much lower threshold would be appropriate on shorter harnesses.

---

## Selection-Safe Calibration

For any strictly causal step score $s_t(X_{0:t})$, stopping at the first step $t \ge t_{\min}$ where $s_t > q$ fires on trajectory $i$ if and only if its running maximum exceeds $q$:

$$M_i = \max_{t \ge t_{\min},\; t < T_i} s_t(X_{i, 0:t}) > q.$$

Calibrating $\hat{q}_\alpha$ as the finite-sample conformal quantile of $\{M_i\}$ over the $n_1$ resolved calibration runs (either unweighted or inverse-repo-size weighted with $w_i = 1/n_r$ and unit mass at $+\infty$):

$$\hat{q}_\alpha = \text{Quantile}\!\left(\{M_i : Y_i = 1\} \cup \{+\infty\},\; \frac{\lceil (1 - \alpha)(n_1 + 1) \rceil}{n_1 + 1}\right)$$

controls $\mathbb{P}(\text{False Abort} \mid Y_{\text{new}} = 1) \le \alpha$ in finite samples under exchangeability. On an abort at step $\tau$, rollback attribution reports the latest safe prefix $t_{\text{safe}} = \max\{t < \tau : s_t \le \hat{q}_{\text{safe}}\}$ and the sharpest hazard jump $\arg\max_{t_{\text{safe}} < t \le \tau}(s_t - s_{t-1})$.

---

## Quickstart & CLI

Requires Python `3.11+` and `uv` (or `pip`).

```bash
# Install globally as a CLI tool (ships with the zero-pickle default conformal model)
uv tool install git+https://github.com/etelleschaves/stopcast.git

# Or clone for development / running benchmarks
git clone https://github.com/etelleschaves/stopcast.git
cd stopcast
uv sync --extra dev
```

### Live Monitoring, Recalibration, Swarm Mode & Claude Code Hook

Since you will typically want to code somewhat differently when using `stopcast` compared to running through an SWE benchmark, `stopcast recalibrate` will re-estimate an appropriate value of the sole conformal parameter based on your past runs under Antigravity or Claude Code, writing this to `~/.stopcast/`, and leaving the underlying model weights unchanged. If you wish to run several agents simultaneously against one or more repositories, `stopcast swarm` will watch all corresponding log files and associated Git worktrees, and report if any pair of agents attempt to modify a common file. If using Claude Code you may wish to call `stopcast hook-claude` from within `PostToolUse`, to make a non-destructive checkpoint if tests pass, and report any conformal-based cautions.

```bash
# 1. Recalibrate the 1-parameter threshold to your own Antigravity or Claude Code history
stopcast recalibrate --antigravity --alpha 0.05
stopcast recalibrate --claude --alpha 0.05

# 2. Watch your active session and snapshot your Git repo on green tests
stopcast watch --latest-antigravity --repo /path/to/your/repo
stopcast watch --latest-claude --repo /path/to/your/repo

# 3. Monitor multiple parallel sessions & linked Git worktrees for file-edit collisions
stopcast swarm --antigravity-recent 4 --worktrees /path/to/your/repo
stopcast swarm --claude-recent 4 --once

# 4. Print a ready-to-paste ~/.claude/settings.json PostToolUse hook
stopcast print-claude-hook

# 5. Post-mortem analysis of any transcript
stopcast analyze --latest-antigravity --latest-turn
stopcast analyze path/to/transcript.jsonl --json
```

### Non-Destructive Git Checkpoints

Checkpoints are made via a separate Git index file, and include all tracked and untracked files, leaving all usual Git state unchanged.

```bash
stopcast checkpoints /path/to/your/repo
stopcast restore <sha> --repo /path/to/your/repo          # dry-run diff stat
stopcast restore <sha> --repo /path/to/your/repo --apply  # restore files
```

### Reproducing the Benchmark

```bash
mkdir -p data
curl -fSL "https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories/resolve/main/trajectories.parquet" \
  -o data/swe_rebench_openhands.parquet
curl -fSL "https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories/resolve/refs%2Fconvert%2Fparquet/default/tool/0000.parquet" \
  -o data/swe_smith_tool_0000.parquet
curl -fSL "https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories/resolve/refs%2Fconvert%2Fparquet/default/tool/0001.parquet" \
  -o data/swe_smith_tool_0001.parquet

uv run stopcast benchmark \
  --openhands data/swe_rebench_openhands.parquet \
  --swe-smith data/swe_smith_tool_0000.parquet \
  --swe-smith data/swe_smith_tool_0001.parquet
```

---

## Project Layout & Notes

```text
src/stopcast/
├── schema.py          # Normalized causal TrajectoryStep / Trajectory dataclasses
├── parsers/           # OpenHands, SWE-agent, Antigravity, Claude Code + auto-detect
├── features.py        # 48 strictly causal O(1) prefix features
├── conformal.py       # Selection-safe & repo-clustered weighted calibrators, rollback, online ACI
├── model.py           # LightGBM + LogReg training & zero-pickle JSON export
├── baselines.py       # Fixed step cap, heuristic loop-killer, naive per-step peeking baseline
├── benchmark.py       # Repo-grouped unseen-repo & cross-harness OOD evaluation
├── checkpoint.py      # Non-destructive isolated-index Git snapshot & restore
├── hooks.py           # Claude Code PostToolUse hook handler & settings generator
├── swarm.py           # Multi-session & linked Git worktree collision monitor
├── watcher.py         # Live JSONL tailer and Rich terminal panel
├── plots.py           # Zero-dependency SVG frontier charts
└── cli.py             # Typer CLI entrypoints
```

Number of tokens per run for the various data sets was approximated as number of characters divided by 4. Actual number of tokens billed can be used where available, for example from Antigravity and Claude Code. All features can readily be computed given just the sequence of actions taken and associated file changes, errors and test results, and so on, and do not depend on details of the particular harness.

```bash
uv run pytest
uv run ruff check src tests
```

## License

MIT — see [LICENSE](LICENSE).
