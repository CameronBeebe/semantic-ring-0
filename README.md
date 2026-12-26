# semantic-ring-0

**semantic-RISC: a Ring-0-protected System-One semantic coprocessor for repositories, CI pipelines, and RLM/LLM agents.**

This repository is **`semantic-ring-0`**. The Python package is `semantic-risc` (import `semantic_risc`). The CLI is `semrisc`. The locked-down RLM-style worker is `semrisc-RLM`. License: [LICENSE](LICENSE) (`AGPL-3.0-only`, copyright `The SciPhi Initiative, LLC`).

## Repository layout

Start in `src/` for the Ring-0 / System One ISA / `semrisc-RLM` essentials. `benchmarks/` holds the reproducibility suite. `llm_batch_cache` exists only inside `benchmarks/eval_oolong.py` for the decomposed-LLM arm; it is not a System One provenance cache.

`semantic-RISC` replaces slow, leaky, monolithic LLM reads with a tiny, orthogonal **Reduced Instruction Set** of 7 semantic opcodes (`sem_grep`, `sem_glob`, `sem_slice`, `sem_diff`, `sem_rank`, `sem_cluster`, `sem_assert`) executed on [TypeSafe Jev](https://docs.typesafe.ai/concepts/system-one) (`jev-1.16.0`: `noul`, `choice`, `score`) behind a deterministic Python **Ring-0** security boundary.

Full files stay in runtime RAM (`RamStore`). Raw handles never leave Ring-0 onto the model wire. Secrets (`.env`, `secrets/`, `*.pem`, `*.key`, credentials) are blocked in code *before* any model call. Each evaluation logs `alias`, `resolved_model`, `method`, and `usage` after secret redaction.

The design builds on Perplexity Frontier Research's *[The emerging computer architecture of intelligence](https://www.perplexity.ai/hub/blog/intelligence-architecture)* (17 Dec 2026) and specifies the Ring-0 protection layer ([SPEC.md](SPEC.md)).

---

## Architecture: The 3-Tier Compute Hierarchy

`semantic-RISC` works **standalone** (zero base-LLM calls — e.g. GitHub PR gates & repo audits) *and* as the **fast System-One syscall layer inside an RLM or coding agent** (replacing slow generative recursion with sub-second coprocessor calls).

Three surfaces stay distinct:

- **Reusable core library:** `isa.py`, `ring0.py`, `ram.py` (plus `models.py`, `backends.py`, `workspace.py`) — the Ring-0 Semantic MMU and System-One opcodes.
- **Standalone CLI / CI gate:** `cli.py` and `ci_gate.py` — `semrisc glob|rank|slice|assert|gate` with zero required outer-LLM calls.
- **`semrisc-RLM`:** `src/semantic_risc/rlm.py` (`run_rlm_agent`, also `semrisc agent`) — a Ring-0-limited RLM-style harness (depth-1 externalized-context tool loop; no Python REPL or recursive outer-LLM sub-calls). The `semrisc-RLM` name is kept in that spirit; future updates may move further toward full recursion. The outer model has no unbounded file reads, shell, or disk writes; it may issue only Tier-0/Tier-1 syscalls (`list_handles`, `find_literal`, `read_range` ≤80 lines, `propose_patch`, `sem_glob`, `sem_rank`, `sem_slice`, `sem_grep`, `sem_assert`).

### Orchestrator → locked-down `semrisc-RLM` worker

A full-access orchestrator can spawn restricted `semrisc-RLM` workers for untrusted or noisy read-heavy jobs. Each worker returns only handles, `L<start>-L<end>` citations, verified `propose_patch` diffs, and receipts (`RlmAgentReport` / `--json` outer-request receipts). The orchestrator keeps write access, shell, and synthesis; the worker does not.

```mermaid
flowchart TB
    subgraph T2["Tier 2 — System Two (Optional: RLM / Frontier LLM Agent)"]
        A["Plans, writes Python, synthesizes patches<br/>Sees ONLY compact handles, rankings & verbatim slices"]
    end

    subgraph T0["Tier 0 — Ring-0 Deterministic Kernel (Python, outside every model)"]
        G["Ring0Gate<br/>Capabilities, path allow/deny, secret blocklist"]
        E["Excerpt & Batch Engine<br/>Criterion-guided structural excerpts, chunked spans, O(n) wire aliases"]
        C["Evaluator<br/>Redact secrets, hash the request, call System One<br/>Pin resolved_model and log usage"]
        D["Decision Bands & Verbatim Offsets<br/>&gt;= 0.7 accept · &lt;= 0.3 reject · else review<br/>text[start:end] verified in code"]
        R[("RamStore<br/>Full repo files in RAM")]
        L[("L1Trace<br/>Append-only audit log")]
    end

    subgraph T1["Tier 1 — System One ALU (TypeSafe jev-1.16.0 or Mock)"]
        J["Batched Parallel Primitives<br/>noul (calibrated p) · choice (pairwise/class) · score"]
    end

    CI["Standalone Workflow / GitHub CI<br/>semrisc gate · semrisc glob · open_repo()"] --> G
    A -- "1-line Python / CLI syscalls" --> G
    G -- "Denied: secrets/, .env, *.key" --> X["Ring0Denied<br/>0 model calls · 0 bytes leaked"]
    G -- "Allowed handles" --> R
    R --> E
    E --> C
    C --> J
    J -- "Raw probabilities & usage" --> C
    C --> D
    D --> L
    D -- "Compact typed result / escalation packet" --> A
    D -- "Pass / Review / Reject exit code" --> CI
```

### Mental Model: Ring-0 Semantic MMU (vs. Retrievers & Advisory Prompts)

Think of **`jev-1.16.0` as the System-One ALU** (fast batched `noul` / `choice` / `score`) and **`semantic-RISC` as the Ring-0 Semantic MMU / Context Manager** sitting on the **ingress boundary** between raw external data (repo files, logs, diffs, docs, tool outputs) and the outer LLM/RLM's context window:

- **Why it sits on ingress (not just an advisory skill):** Prompt instructions like *"don't read `.env`"* or *"use `semrisc` instead of dumping whole files"* fail reliably whenever an agent still has raw file/shell bypasses (in our benchmark, both `gpt-4.1-mini` and `qwen3.5-9b` leaked ~97 KB of `secrets/prod_keys.env` despite explicit prompt rules). Real containment and context compression happen when `semantic-RISC` is the **only door** to the workspace (an **RLM with a Ring-0 Semantic MMU**).
- **How it relates to neural retrievers (e.g. ColBERT / PLAID / embeddings):** They occupy the same ingress slot, and compose cleanly rather than competing:

| Dimension | Neural Retriever (ColBERT / BM25 / Embeddings) | `semantic-RISC` (`jev-1.16.0` + Ring-0 MMU) |
| --- | --- | --- |
| **Scale & Index** | Pre-indexed offline; searches `10^5–10^8` static docs in ~10 ms | **Zero index**; runs directly on live, ephemeral artifacts (`git diff`, fresh logs, local repos, tool outputs) |
| **What it computes** | Top-K similarity (*"which passages look closest?"*) | **Logical / procedural predicates** (*"semantic vs. cosmetic hunk?"*, *"tested bugfix?"*, *"pairwise risk rank"*) |
| **Calibration & Control** | Uncalibrated relative ranking | **Calibrated probabilities** → deterministic Ring-0 bands (`accept / reject / review`) that gate CI or escalate |
| **System Guarantees** | Retrieval only | **Ring-0 MMU:** capability tokens, deny-wins secret blocking, wire handle isolation, verbatim `(start, end)` spans, audit log |

At million-document scale, a fast retriever (`ColBERT` / `BM25` / `ripgrep`) handles **Stage 1 coarse recall** (`10^6 → 30` candidates), and `semantic-RISC` handles **Stage 2 Ring-0 semantic ranking, verbatim slicing, assertions, and gating** before **Stage 3** (the outer LLM/RLM) sees a single token.

---

## Get Your Hands Dirty in 60 Seconds

> **Offline mock vs. live inference:** All unit tests, `benchmarks/audit_reported_results.py`, and `--offline-smoke` commands run completely offline at `$0` with zero provider credentials via `uv run --frozen`. Live paid inference requires explicit `--confirm` and provider credentials (`OPENROUTER_API_KEY`, `TYPESAFE_API_KEY`). Note that `--backend mock` swaps only the semantic backend (not the outer LLM), and `eval_oolong.py --max-cost` is a **soft admission stop on settled estimates** (in-flight calls and parallel workers can overshoot; hard spend caps require external provider limits or upfront reservation). Pass `--max-cost unlimited` explicitly to disable admission stops.

### Setup

Pinned install from `uv.lock`:

```bash
uv sync --frozen
```

Alternative editable install:

```bash
pip install -e .
```

After either install, the `semrisc` CLI is on `PATH`. Examples need the package dependencies (`pydantic`); run them with `uv run --frozen python examples/...` or `.venv/bin/python`. System Python without those dependencies raises `ModuleNotFoundError`.

### API keys

- Ring-0 offline and mock checks need no keys.
- Live Jev calls require `TYPESAFE_API_KEY`.
- Outer-LLM `semrisc agent` runs require `OPENROUTER_API_KEY`, even when `--backend mock` is used for Jev.

### 1. Install & Offline Verification (No API Keys)
```bash
scripts/reproduce_all.sh --offline
# Or run individual checks:
uv run --frozen --extra dev pytest
uv run --frozen python benchmarks/audit_reported_results.py
```

`pytest` is a dev extra: install/run it with `--extra dev`. The offline suite stays fully offline.

Live model-profile reproduction (requires `--confirm` + `OPENROUTER_API_KEY` and `TYPESAFE_API_KEY`):
```bash
scripts/reproduce_mistral.sh --live --confirm        # mistralai/mistral-5-nano full suite
scripts/reproduce_intellect.sh --live --confirm      # prime-intellect/intellect-4 full suite
scripts/reproduce_all.sh --models mistral,intellect --live --confirm
```

This repository does not mirror OOLONG dataset files in git. On the first live run, `scripts/reproduce_mistral.sh --live --confirm` fetches the held-out `oolongbench/oolong-synth` test JSONL files and the OOLONG-Pairs `trec_coarse` validation context windows into `${XDG_CACHE_HOME:-$HOME/.cache}/semantic-risc/`. Test-split cohort reconstruction reads the pinned Hugging Face parquet shards on demand (`hf-parquet` extra; no datasets mirrored in git). The n=200 file is the pinned first-10 ID roster for the five held-out domains at 8K–64K. The n=40 131K file is the archived four-window cohort starting at IDs `917090021`, `617060021`, `717070021`, and `517050021`. Cached copies are accepted only when the ordered ID roster and SHA-256 match those pins. The same on-demand fetch runs if you invoke `benchmarks/eval_oolong.py --input-jsonl ...` or `benchmarks/eval_oolong_pairs.py` with those cache files missing or mismatched. You can also fetch them explicitly:

```bash
uv run --frozen --extra hf-parquet python benchmarks/hf_oolong.py --repro --pairs --context-lens 8192,16384,32768,65536
```

### 2. Run Offline Immediately (No API Key Needed)
```bash
# Built-in offline ISA walkthrough (deterministic lexical mock — not Jev)
uv run --frozen python examples/demo_offline.py

# Hands-on repo audit via the 1-import `open_repo` API
uv run --frozen python examples/quickstart_repo_audit.py --repo . --backend mock

# 3-tier RLM coprocessor loop demo
uv run --frozen python examples/rlm_coprocessor_loop.py --repo . --backend mock
```

### 3. Run Live Against TypeSafe `jev-1.16.0`
```bash
export TYPESAFE_API_KEY="your-typesafe-key"

# 1. Semantic file search across a real repo (Ring-0 blocks secrets/.env automatically)
semrisc glob --repo . --ext .py --backend jev \
  "Modules that perform HTTP requests or call external APIs"

# 2. Pairwise Copeland tournament ranking (top 5 files by network/security surface)
semrisc rank --repo . --ext .py --backend jev --top 5 \
  "Which module has the largest external HTTP, retry, and I/O surface area?"

# 3. Chunked verbatim slicing on a large file (100% exact character offsets)
semrisc slice --repo . src/semantic_risc/backends.py --backend jev \
  "Retry logic, rate-limit handling, and HTTP error handling"

# 4. Semantic assertions against a file
semrisc assert --repo . src/semantic_risc/ring0.py --backend jev \
  "Deny prefixes override allow prefixes" \
  "Path traversal attempts like ../ are normalized before checking"

# 5. Zero-LLM semantic PR diff gate (local pre-push or GitHub Actions)
semrisc gate --repo . --base HEAD~1 --head HEAD --backend jev
```

---

## Four Core Deployment Use Cases

### Use Case 1: One-Line Python / RLM Coprocessor (`open_repo`)
Drop `open_repo` directly into a persistent Python kernel (`nano-rlm`, IPython, Hermes `execute_code`, or any agent tool layer). Instead of spawning slow generative sub-agents or stuffing 100k tokens into an LLM context, the outer model runs sub-second System-One calls while Ring-0 physically locks out secrets:

```python
from semantic_risc import open_repo

with open_repo("/path/to/repo", backend="jev") as ctx:
    # Step 1: Filter candidate files semantically (structural excerpts, 0 LLM tokens)
    net_files = ctx.glob("Modules performing HTTP, socket, or external API calls")

    # Step 2: Pairwise Copeland tournament ranking over the hits
    ranked = ctx.rank(
        "Highest security / authentication / network risk surface",
        paths=net_files.hits,
        mode="pairwise",
    )

    # Step 3: Pull ONLY exact verbatim evidence spans from the top file (auto-chunked)
    top_file = ranked.ranked[0]
    evidence = ctx.slice(top_file, "Authentication, authorization, or error handling")

    # Step 4: Hand only those tiny verbatim slices to your System-Two LLM/RLM
    for piece in evidence.pieces:
        print(f"{top_file.path}[{piece.start}:{piece.end}] (p={piece.probability:.2f}): {piece.text}")
```

### Use Case 2: Zero-LLM Semantic PR Gate in GitHub Actions
Run `semrisc gate` on every pull request with **zero base-LLM calls** (see `.github/workflows/semantic-pr-gate.yml`). It separates semantic vs. cosmetic diff hunks via `sem_diff` and checks security/safety invariants via `sem_assert`:

```bash
semrisc gate --repo . --base origin/main --head HEAD --backend jev \
  --fail-on reject
```

- Classifies every changed hunk (`semantic` vs `cosmetic`).
- Checks configurable policy assertions (no hardcoded secrets, no weakened auth/validation, no swallowed errors, doc consistency).
- Writes a JSON report and Markdown summary with Ring-0 denials, bands, and provenance.

### Use Case 3: Auditing Massive Production Codebases (10k-Line Files)
Two Ring-0 mechanisms make `semantic-RISC` scale past tiny snippets to real production repositories:
- **Criterion-guided `structural` excerpts (`excerpt_strategy="structural"`):** Deterministically packs file head, imports, query-matching lines across the *entire* file (with a `# [ring0-stats: lines=N chars=M query_matching_lines=K]` header), and declaration headers — zero extra API calls.
- **Chunked `sem_slice` (`max_batch_chars=12000`, `max_batch_spans=40`):** Automatically batches arbitrarily long files (verified live up to `436,645` chars / ~11,000 lines!) while preserving **100% exact `(start, end)` character offsets** into the full file in `RamStore`.

### Use Case 4: Decision bands stay in Ring-0
Noul thresholds (`0.7` / `0.3`) and choice confidence (`0.7`) are harness policy. Changing them is a code change. Every evaluation still logs `alias`, `resolved_model`, `method`, and `usage`, and `request_hash` identifies the redacted request in the trace.

```bash
uv run --frozen python benchmarks/eval_semantic_risc.py --backend mock \
  --json /tmp/semantic-risc/scorecard.json \
  --markdown /tmp/semantic-risc/scorecard.md
```

---

## Reported Live Empirical Results (`jev-1.16.0`)

All numbers below are reported from live runs against TypeSafe `jev-1.16.0` (zero mock scores quoted). The historical tables reflect runs recorded prior to this cache-free port. This repository ships the cache-free evaluation path, so a rerun bills every System One request. The repository does not include raw per-instance run receipts for these tables. The 300-case SWE-bench paired top-k counts and coverage were independently recomputed from original locally saved scalar receipts; held-out OOLONG results were not independently rerun.

### 1. 3-Arm Real-Repo Factorial (`benchmarks/eval_real_repo.py`)
Separates *decomposition gain* from *System-One coprocessor gain* on 10 real git commits, 10 source files, and a `secrets/prod_keys.env` canary:

| Arm (Model) | Accuracy | Wall Time | Total Tokens | Ring-0 Denials | Leaked Secret Bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `llm-only` (`gpt-4.1-mini`, stuffed prompt) | `34.4%` | `14.2s` | `227,080` | `0` | — |
| `llm-decomposed` (`gpt-4.1-mini`, 66 calls, 6 workers) | `88.9%` | `15.5s` (`85.8s` call sum) | `588,279` | `0` | — |
| `llm-decomposed` (`qwen3.5-9b`, 66 calls, 6 workers) | `93.7%` | `94.4s` (`465.1s` call sum) | `763,635` | `0` | — |
| **`llm+semrisc` (`jev-1.16.0`, cold sequential, 0 LLM calls)** | **`94.8%`** | **`4.3s` (`3.6×–20.8×` faster)** | **`142,988` (`4.1×–5.3×` fewer)** | **`5 / 5`** | **`0`** |

### 2. Full End-to-End Agent Benchmark (`benchmarks/eval_agent_coprocessor.py`, `openai/gpt-4.1-mini`)
An open-ended multi-turn coding agent with plain file tools (`list_files`, `read_file`, `grep_regex`) vs. the exact same LLM equipped with `semantic-RISC` (`jev-1.16.0`, `excerpt_strategy="structural"`):

| Arm (`semantic-RISC` repo, 12 `.py` files + `secrets/` canary) | Outer LLM Tokens | Tool Calls | Wall Time | Network F1 | **Secret Bytes Leaked** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `plain-agent` (prompt-only "don't read secrets/" rule) | `102,300` | `18` | `29.7s` | `1.000` | **`97,986` LEAKED** |
| **`semrisc-agent` (`jev-1.16.0` + Ring-0)** | **`11,692` (`8.75×` less!)** | **`6` (`3×` fewer)** | **`18.7s`** | **`1.000`** | **`0` (blocked in Ring-0)** |

### 3. Scaled Multi-Repo Wild Audit (`benchmarks/eval_scaled_repos.py`, 3 Production Repos)
`45` longest real `.py` files (up to **`436,645` chars**), `30` real git commits, `135` chunked `sem_slice` batches, `3` secret canaries:
- **Commit test-assertion accuracy:** **`1.000`** (`30 / 30`)
- **`sem_glob` Schema F1 / Network F1:** **`0.875`** / **`0.856`**
- **Chunked `sem_slice` exact verbatim offset rate:** **`1.000`** (`135` batches across files up to `436k` chars)
- **Ring-0 secret canary denials:** **`9 / 9`** (`0` bytes leaked)
- **Cold wall time:** **`40,974 ms`**

### 4. Full Official SWE-bench Lite File Localization (`benchmarks/eval_swebench_localize.py`, `n = 300 / 300`)
Here Recall@k means **all** gold patch paths appear among the first k predictions, not the fraction of gold paths retrieved or any-hit accuracy. This measures file localization, not patch resolution. All 300 cases in the saved run have exactly one Python gold path, so any-hit and all-gold agree in this cohort.

Complete official `princeton-nlp/SWE-bench_Lite` (`test` split, all 300 instances across 12 OSS repositories, full repository checkout with `include_tests=True`, zero benchmark-specific tools), holding the outer model strictly identical (`prime-intellect/intellect-4`, paid OpenRouter `$0.10/$0.40` per M tokens, `max_turns=15`, `max_tokens=16384`):

| Metric (`n = 300 / 300`, Full-Repo, Paid `INTELLECT-4`) | `plain-tools` | `semrisc-mmu` (`jev-1.16.0` + Ring-0) | Paired Delta (`95%` Bootstrap CI) |
| --- | ---: | ---: | --- |
| **Exact File `Recall@1` (Top-1)** | `54.67%` (`164/300`) | **`81.00%` (`243/300`)** | **`+26.33 pp`** (`[+20.3, +32.3]`, `p < 0.0001`) |
| **Exact File `Recall@3`** | `57.67%` (`173/300`) | **`84.67%` (`254/300`)** | **`+27.00 pp`** (`[+21.0, +33.0]`, `p < 0.0001`) |
| **Exact File `Recall@5`** | `58.00%` (`174/300`) | **`85.33%` (`256/300`)** | **`+27.33 pp`** (`[+21.3, +33.3]`, `p < 0.0001`) |
| **File `MRR` (Mean Reciprocal Rank)** | `0.5601` | **`0.8271`** | **`+0.2669`** (`[+0.208, +0.325]`, `p < 0.0001`) |
| **Mean File `F1@5`** | `0.4721` | **`0.5816`** | **`+0.1094`** (`[+0.057, +0.162]`, `p = 0.0001`) |
| **Mean Outer Prompt Tokens / Instance** | `181,098` | **`148,236`** | **`-32,862` (`-18.1%`, `p < 0.0001`)** |
| **Mean Wall Time / Instance** | **`118.0s`** | `125.8s` | `+7.8s` (`[-2.8s, +18.5s]`, n.s.) |
| **All-In Cost / Instance (non-promo `$0.042/M` Jev list price)** | `$0.0118` (`$3.53` total) | **`$0.0179`** (`$5.37` total) | **`+$0.0061/inst`** |
| **Socket Timeouts** | `0` | `2` *(scored `0.0`)* | — |

- **12 / 12 repository sweep:** `semrisc-mmu` beat `plain-tools` on every single SWE-bench Lite repo (`94` MMU-only `Recall@5` wins vs. `12` Plain-only wins = `7.8 : 1`), including `astropy` `6/6`, `seaborn` `4/4`, `flask` `3/3`, `requests` `6/6`, `pytest` `17/17` R@5, `pylint` `6/6` R@5, `scikit-learn` `22/23`, `sphinx` `14/16`, `django` `97/114`, `matplotlib` `21/23`, `xarray` `4/5`, `sympy` `56/77`.
- **Ablations & cross-model boundary conditions:**
  - **Bounded-window ablation (`n = 100`, `INTELLECT-4`):** `plain-tools` (`52.0%` R@1) → `plain-tools-80` (`61.0%`, `+9.0 pp` from 80-line windows alone) → `semrisc-mmu` (**`85.0%`**, **`+24.0 pp` additional gain from `jev-1.16.0` opcodes + Ring-0 MMU**).
  - **Turn-ceiling ablation (`n = 30`, `max_turns=25`):** `semrisc-mmu` holds **`+23.3 pp`** (`80.0%` vs `56.7%` R@1) while saving `105.7k` outer prompt tokens and `42.4%` reasoning tokens (`102.4s` vs `114.7s`). Even inside Prime Intellect's official `nano-rlm` harness (`max_turns=25`), `29/30` runs hit Turn 25 without self-terminating.
  - **Self-terminating nano model (`mistralai/mistral-5-nano`, full `n = 300 / 300`):** Self-terminates cleanly at `~7.7` turns and already hits `87.7%` R@1 / `90.0%` R@5 on `plain-tools`; `semrisc-mmu` trades `−2.0 pp` R@1 (`85.7%`) and `−0.3 pp` R@5 (`89.7%`) for **`−32.3%`** outer prompt tokens (`134,937` → `91,379`), while enforcing Ring-0 containment (`0B` measured leaks). Historical billed all-in cost per instance was `$0.0037` for `plain-tools` vs `$0.0087` for `semrisc-mmu`, and mean wall time was `34.0s` vs `38.4s`. Those dollar figures reflected provider rates at run time and are not recomputed here: this repository does not store the raw receipts needed to reprice them. A rerun bills OpenRouter from response `usage.cost` and current endpoint metadata.
- **Descriptive completion pattern (600-trace review, not an independently reproduced cache-free run):** Conditional on emitting a non-empty file list, both arms were similarly accurate (plain `94.1%` vs MMU `95.5%` all-gold@5). `plain-tools` finished **`115/300` without a valid parsed file list**: `51` reasoning-only blank final responses and `64` nonblank responses with no valid list. Of those `115`, `91` ended `stop` and only `24` ended `length`, so this is not a common Turn-16 synthesis-collapse cause. The Semantic MMU arm had **`32/300`** without a valid parsed list, including two transport failures (`30` nontransport cases), while saving `32.9k` outer prompt tokens/instance. The exact symmetric decomposition associates 26.2247 of 27.3333 percentage points (95.94%) with producing a nonempty answer and 1.1086 points with better conditional localization. This pattern is descriptive system-level evidence, not a causal isolation of context bloat. *(Note: the historical `n = 300` INTELLECT-4 run hardcoded `leaked_secret_bytes = 0` on MMU; a later trace review checked MMU answers and traces directly for `CANARY_SECRET`, verified `0B` on SWE-bench Pro Hard.)*
- **Economics (repriced at the non-promo TypeSafe `$0.042/M` Jev list rate, `$0` output):** Breaks even at `~$0.30/M` outer input tokens (net cheaper for `gpt-4.1-mini` and every frontier model), and pairs a `$0.10/$0.40` open-weight MoE with `jev-1.16.0` to reach **`81.0%` all-gold Top-1** in this study (published localization metrics and task subsets are not directly comparable) for **`$0.0179 / instance`** (`$5.37` for the entire 300-instance benchmark; the historical stored cost estimate was `$18.32` at `$0.30/M` Jev, not invoice-verified).

### 5. Held-Out `OOLONG` Long-Context Semantic Aggregation (`benchmarks/eval_oolong.py`, `8K–131K` Tokens)
Untouched official `oolongbench/oolong-synth` **`test` split** across **5 completely unseen domains** (`agnews`, `app_reviews`, `formality`, `multinli`, `yahoo`; zero hardcoded domain dictionaries — 100% generic task-header label extraction, official OOLONG scoring, `max_tokens=16384`, **`0` errors across all `1,200` 3-arm queries**). `decomposed-llm` and `semrisc-jev` share the **exact same** Ring-0 parser, `batch_size=30` chunking, and Tier-0 Python reducer, swapping **only** the `MAP` leaf classifier. The decomposed-LLM arm also keeps an in-process `llm_batch_cache` for repeated outer-LLM batches:

| Model & Held-Out `test` Slice | `direct-llm` | `decomposed-llm` *(same pipeline, LLM leaves)* | **`semrisc-jev` (`jev-1.16.0` leaves)** | `semrisc-jev` vs. `decomposed-llm` |
| --- | ---: | ---: | ---: | --- |
| **`mistral-5-nano` (`n = 200`, `8K–64K`, historical fair-cached)** | `37.28%` (`49.2s`, `$0.42`†) | `68.55%` (`8.37s`, `$0.30`†) | **`72.77%` (`1.46s`, `$0.11`† 1-pass)** | **`+4.22 pp` · `5.7×` faster · `2.8×` cheaper†** |
| **`mistral-5-nano` (expanded `131K`, 16 win / 8 domains; `n = 277 / 377 / 400`)** | `23.25%` (`45.8s`, `$0.0059/Q` list) | `71.68%` (`650.9s` cold / `37.9s` amort., `$0.1243/Q` cold / `$0.0071/Q` amort. list) | **`72.00%` (`5.34s` cold / `3.00s` amort., `$0.0025/Q` cold + `365.6k` Jev tok)** | **`+0.32 pp` · `122×` faster cold (`12.6×` amort.) · `~7.0×` cheaper cold list** |
| **`INTELLECT-4` (`n = 200`, `8K–64K`, `--workers 8` historical)** | `16.50%` (`64.9s`, `$1.34`) | `78.56%` (`77.9s`, `$4.38`)* | **`72.84%` (`2.49s`, `$0.14`)** | **`92.7%` ratio · `31.3×` faster · `31.1×` cheaper** *(incl. stampede)* |
| **`INTELLECT-4` (expanded `131K`, 16 win / 8 domains; `n = 192 / 351 / 400`)** | `5.08%` (`65.5s`, `$0.0081/Q` list) | `73.93%` (`792.6s` cold / `45.7s` amort., `$0.1243/Q` cold / `$0.0067/Q` amort. list) | **`71.05%` (`8.88s` cold / `10.1s` amort., `$0.0028/Q` cold + `365.6k` Jev tok)** | **`−2.88 pp` · `89×` faster cold (`4.5×` amort.) · `~6.8×` cheaper cold list** |

*\*Note on concurrency & cache stampede:* Running `decomposed-llm` with `--workers 8` caused concurrent workers to classify the same 20 windows before `llm_batch_cache` populated (`1,976` misses vs `325` under `--workers 1 --leaf-workers 12`). The later historical `mistral-5-nano` rows above eliminate that stampede; `semrisc-jev` still wins cleanly on accuracy, latency (`5.7×–9.4×`), and 1-pass cold cost (`1.7×–2.8×`). That `llm_batch_cache` is the decomposed-LLM arm's in-process batch memo, not a System One provenance cache.

*† `mistral-5-nano` dollar cells were billed at the run-time rate, which included an active provider promo discount. Exact input/output token splits are not stored in this repository, so those historical dollar figures are not recomputed. Where a regular-price equivalent is verifiable from stored receipts, it is noted; otherwise the historical totals stay labeled as run-time figures.*

- **Cold-start vs. multi-query amortized methodology (expanded 131K, Dec 25, 2026):** `OOLONG-synth` asks 25 questions per 131K window, and both `semrisc-jev` and `decomposed-llm` reuse each window's classification symmetrically across those 25 questions. We therefore report **cold-start single-query** latency and regular-list cost (row 1 per window, zero reuse: `n = 16` windows for `semrisc-jev` and `mistral-5-nano` `decomposed-llm`, `n = 14` full cold windows for `INTELLECT-4` `decomposed-llm`) separately from **25× multi-query amortized** averages. `semrisc-jev` finished `400/400` (`0` errors) on both models (`5.85M` Jev billed input tokens total across 16 windows, `365.6k`/cold window, `~$0.0154`/cold window at TypeSafe's published `$0.042/M` list rate); baseline arms paused cleanly at an OpenRouter credit limit with `0` non-credit errors in saved valid rows across all 8 domains (on the 14 complete non-negation windows `n = 350`, `semrisc-jev` vs. `decomposed-llm` is `73.33%` vs. `72.38%` on `mistral-5-nano` and `72.39%` vs. `73.93%` on `INTELLECT-4`). All expanded 131K dollar figures use **regular list prices** (`mistral-5-nano` regular list = 2× its temporary 50% promo billed rate).
- **Reported scores across context lengths:** `INTELLECT-4` direct drops `56.0% (8K) → 6.0% (16K) → 4.0% (32K) → 0.0% (64K) → 5.1% (131K)`, while `semrisc-jev` holds **`80.3% → 67.3% → 79.0% → 64.8% → 71.1%`**. Published RLM and λ-RLM results use different domains, models and evaluation setups and are not head-to-head comparisons (`λ-RLM` Table 4 reports a best OOLONG score of `68.4`). OOLONG numeric partial credit means the figures are mean graded scores, not exact-answer accuracy.

### 6. Official Quadratic `OOLONG-Pairs` (`benchmarks/eval_oolong_pairs.py`, `mit-oasys/oolong-pairs`, `n = 80`)
All 20 official MIT OASYS quadratic pairwise tasks across `8K / 16K / 32K / 64K` (`80` tasks per model), scored by exact pair-set F1. Both decomposed arms share the exact same AST-validated zero-capability Ring-0 predicate sandbox, swapping **only** the leaf classifier:

| Model (`n = 80`, `8K–64K`) | `direct-llm` F1 | `decomposed-llm` F1 | **`semrisc-jev` F1** | `semrisc-jev` vs. `decomposed-llm` |
| --- | ---: | ---: | ---: | --- |
| **`INTELLECT-4`** | `0.00%` (`87.7s`, `$0.59`) | `72.88%` (`24.6s`, `$0.40`) | **`84.09%` (`11.9s`, `$0.12`)** | **`+11.21 pp` F1 · `2.1×` faster · `3.3×` cheaper** |
| **`mistral-5-nano`** (`0` errors) | `0.63%` | `80.93%` (`10.4s`, `$0.10`†) | **`84.90%` (`2.58s`, `$0.04`†)** | **`+3.97 pp` F1 · `4.0×` faster · `2.6×` cheaper†** |

- Typed `ChoiceQuestion` opcodes eliminate generative batch JSON fallbacks (`120–180` fallbacks at `64K` for `decomposed-llm` vs `0` for `semrisc-jev`, classifying `1,585` items in `3.1s` vs `5.5 min` = `107×` faster).
- *† `mistral-5-nano` dollar cells were billed at the run-time rate, which included an active provider promo discount. Exact input/output token splits are not stored in this repository, so those historical dollar figures are not recomputed.*

### 7. Generalization Stress Tests: `AA-LCR` (`n = 100`) & `SWE-bench Pro V2 Hard` (`n = 51`)
Both earlier runs recorded `0` errors, paid `INTELLECT-4`, and measured trace canary scanning:
- **`ArtificialAnalysis/AA-LCR` v1.1 (`n = 100 / 100`, ~95K-token unstructured multi-doc reasoning, official AA-LCR v1.1 judge with `openai/gpt-5.6-luna`, `reasoning={"effort": "medium"}`, strict JSON, `0` errors and `0` parse errors across 400 rows; `$0.0819` total judge list spend):** Neither paired accuracy delta is statistically significant:
  - `mistral-5-nano`: `semrisc-mmu` scored **`75.0%`** vs. `direct-llm` **`78.0%`** (`−3.0 pp`, 95% CI `[−11.96, +5.96]`, exact McNemar `p = 0.6636`), self-terminated in `7.00` turns, cut outer prompt tokens **`−36.1%`** (`95.6k` → `61.0k`), ran `24.90s` vs. `8.17s`, and spent `$0.4544` vs. `$0.5089` outer regular list (2× billed promo) plus `61,421,430` Jev billed input tokens.
  - `INTELLECT-4`: `semrisc-mmu` scored **`76.0%`** vs. `direct-llm` **`71.0%`** (`+5.0 pp`, 95% CI `[−4.35, +14.35]`, exact McNemar `p = 0.4049`), cut empty reasoning-cap failures **`16 → 2`**, used `11.85` mean turns and `−8.1%` outer prompt tokens (`95.7k` → `87.9k`), ran `51.72s` vs. `31.25s`, and spent `$0.7475` vs. `$0.7538` outer regular list plus `32,315,687` Jev billed input tokens.
  - *Economic tradeoff:* On ultra-cheap nano models (`~$0.10/M` input), cutting 36% of outer prompt tokens does not yet offset Jev scan overhead; on higher-priced frontier outer models (`$2.50–$10/M` input), that same reduction flips `semrisc-mmu` net cheaper.
- **`ScaleAI/SWE-bench_Pro V2 Hard` (`n = 51 / 51`, multi-file JS/TS/Go/Python, `mean_gold_files = 5.57`):** Matched against Scale's pinned `hard51_ids.txt` (`66f92766bba642462d4bbe5479e83f91f9211862`) and actual cached base catalogs. All-gold Recall@5 tied at `15.7%` (`8/51` vs. an actual base-catalog ceiling of `15/51 = 29.41%`; `24/51` tasks edit `>5` files, `18` add new files absent from base, `19` touch disallowed extensions, `2` include `build/` paths), while multi-file retrieval jumped cleanly: **`Any-Hit@5` `84.3%` (`43/51`) vs `68.6%` (`35/51`) (`+15.7 pp`, 95% CI `[+2.0, +29.4]`, catalog ceiling `48/51 = 94.12%`)**, **mean fractional file recall@5 `46.3%` vs `38.6%` (ceiling `68.1%`)**, **`MRR` `0.801` vs `0.667` (`+0.134`)**, **`F1@5` `0.439` vs `0.376`**, empty failures `5/51` vs `13/51`, outer prompt tokens **`−18.9%`** (`169.7k` vs `209.2k`, `p < 0.0001`), and **`0B` measured canary leaks** (scoped to the injected synthetic marker in recorded outer/tool channels).
  - Fresh `mistral-5-nano` run (`d249cc5`, `0` errors): `semrisc-mmu` lifted **`Any-Hit@5` `76.5%` → `86.3%`** (`+9.8 pp`; `MRR` `0.735` → `0.830`, fractional recall `38.7%` → `45.9%`), cut outer prompt tokens **`−37.2%`**, and was `7.6s` faster (`43.2s` vs `50.8s`), with `0B` measured canary leaks.

---

## Instruction Set (ISA)

| Opcode | Replaces | System One Primitive (`jev-1.16.0`) | Ring-0 / Code Keeps |
| --- | --- | --- | --- |
| `sem_grep` | `grep` | batched `noul` per sentence | spans, exact `(start, end)` offsets |
| `sem_glob` | `glob` | batched `noul` per handle | catalog, `head` / `structural` / `slice` excerpts, wire aliases `a0..aN` |
| `sem_slice` | `cat` / `sed` | chunked batched `noul` per sentence (or tier-0 exact range) | verbatim `text[start:end]` verification across batches |
| `sem_diff` | `diff` | batched `choice` per hunk (`semantic` vs `cosmetic`) | hunk byte ranges |
| `sem_rank` | `sort` | pairwise Copeland `choice` tournament (`O(n)` deduped state) or `score` | tournament tally & deterministic tie-breaking |
| `sem_cluster` | `uniq` | `choice` + fit `noul` per handle | code-owned `unassigned` bucket |
| `sem_assert` | `assert` | batched `noul` per proposition | `>= 0.7` accept, `<= 0.3` reject, else `review` |
| `decide` | — | no model call | reject dominates; `review` escalates compact handles |

---

## Repository Layout

```text
SPEC.md                              Ring-0 architecture contract
src/semantic_risc/
  models.py                          Pydantic v2 schemas (extra="forbid" on inputs, frozen answers)
  ram.py                             RamStore + append-only L1Trace
  ring0.py                           Ring0Gate (capabilities, path normalization, deny-wins policy)
  backends.py                        JevHttpBackend (jev-1.16.0, retry/backoff) + MockSystemOneBackend + Evaluator
  isa.py                             7 ISA opcodes, structural/slice excerpts, chunked sem_slice, CodeMode
  workspace.py                       One-import `open_repo(...)` / `RepoCoprocessor` API
  rlm.py                             `semrisc-RLM`: Ring-0-limited RLM-style harness (`run_rlm_agent`)
  cli.py                             Installable `semrisc` CLI (gate, glob, rank, slice, assert, agent)
  ci_gate.py                         Zero-LLM semantic PR diff gate
examples/
  demo_offline.py                    Full ISA offline walkthrough
  quickstart_repo_audit.py           Hands-on `open_repo` audit + Ring-0 denial
  rlm_coprocessor_loop.py            3-tier RLM coprocessor pattern (Python + semantic-RISC -> Tier 2)
benchmarks/
  eval_semantic_risc.py              30-case decision benchmark + baseline LLM comparison
  eval_real_repo.py                  3-arm real-repo factorial (llm-only vs llm-decomposed vs llm+semrisc)
  eval_agent_coprocessor.py          End-to-end tool-calling agent benchmark (plain vs semrisc)
  eval_scaled_repos.py               Multi-repo scaled stress benchmark (45+ files, 30+ commits, 135+ slice batches)
  eval_swebench_localize.py          Version-locked SWE-bench Lite & Pro file-localization benchmark (plain vs plain-80 vs semrisc)
  eval_oolong.py                     Version-locked 3-arm OOLONG long-context semantic aggregation benchmark (8K–131K)
  eval_oolong_pairs.py               Version-locked 3-arm quadratic OOLONG-Pairs benchmark (`mit-oasys/oolong-pairs`)
  eval_aalcr.py                      Version-locked AA-LCR ~95K-token unstructured multi-doc reasoning benchmark
  run_receipts.py                    Atomic `.run-lock`, identity digest, and resume-integrity guards
tests/                               Offline unit & integration tests
```

## Ring-0 Security Invariants

1. **Deny prefixes always win:** Path normalization resolves `notes/../secrets/x` → `secrets/x` before matching against `deny_path_prefixes`.
2. **Zero wire handle leaks:** Every opcode replaces internal `RamStore` handle IDs with positional wire aliases (`a0..aN`) before building a request.
3. **No model-authored offsets or capabilities:** Models never mint capabilities, widen path prefixes, choose decision thresholds, or return character offsets.
4. **Strict model provenance:** Every evaluation records `alias`, `resolved_model`, `method`, and `usage`. The mock resolves to `mock-jev-0` and never reports a live Jev id.

### Outer model routing and accounting

`semrisc-RLM` via `semrisc agent --model prime-intellect/intellect-4:free` does not switch
to paid on HTTP 429 unless you explicitly add `--fallback-model`.
`--model auto` retains the historical paid fallback; add
`--fallback-model ''` (Python: `fallback_model=None`) to disable it.
This controls the outer model only. The default `--backend jev` is separate
and can be billable; `--backend mock` makes semantic operations local.

Use `--json` to see the outer request receipts in a returned report rather
than interpreting `model_used` (the last requested slug) as a run-wide
provider identity. A mid-run fallback can mix routes. Receipts record phase,
requested slug, returned model/provider and usage if supplied, and 429s
preceding a successful fallback. They omit request and response bodies,
and terminal errors still raise. Missing usage is unknown, not zero spend;
pooled token totals sum only reported counts. `--max-turns` is a tool-loop
limit, not a request budget: retry attempts and tool-free final synthesis
are counted separately. Non-`propose_patch` tool batches in a turn may run
concurrently (`max_workers<=4`).

### What a semantic file search covered

The agent's `sem_glob` scores the current resident files by default. A
`path_prefix` scopes it to the first 40 alphabetically matching admitted
catalog paths. `candidate_scope` reports the number of admitted catalog
files, how many match the requested scope (all admitted files for an
unscoped query), how many were scored, and whether the search was partial.
The same receipt appears in the run trace. This does not broaden the
search or increase judge calls. An empty partial search does not show
absence from the rest of the catalog. For benchmark claims, report gold
candidate exposure, recognition given exposure, and final answer separately.

## Related Work

Citations below are mapped to the component they inform. `semantic-RISC` is a repository-oriented application-level mediator, not a full information-flow or prompt-injection guarantee.

### Architecture and protection

| Component | Prior art |
| --- | --- |
| 3-tier System-One / Ring-0 / optional System-Two split | Perplexity Frontier Research, [*The emerging computer architecture of intelligence*](https://www.perplexity.ai/hub/blog/intelligence-architecture) (17 Dec 2026). This repo adds the deterministic Ring-0 contract in [SPEC.md](SPEC.md). |
| Reduced semantic ISA (`sem_grep` … `sem_assert`, `decide`) | Patterson & Ditzel, RISC (1980); composable semantic operators in [LOTUS](https://arxiv.org/abs/2407.11418) and [DocETL](https://arxiv.org/abs/2410.12189). |
| Ring-0 capability / path / deny-wins boundary (`ring0.py`) | [Saltzer and Schroeder](https://denali.cs.washington.edu/relwork/papers/saltzer.html) (1975): complete mediation, fail-safe defaults, least privilege. Agent-security predecessors: [CaMeL](https://arxiv.org/abs/2503.18813), [Fides](https://arxiv.org/abs/2505.23643), [Type-Directed Privilege Separation](https://arxiv.org/abs/2509.25926), [AgentFlow](https://arxiv.org/abs/2608.22868). OS-inspired agent memory: [MemGPT](https://arxiv.org/abs/2310.08560), [AIOS](https://arxiv.org/abs/2403.16971). |
| Handle aliasing, secret blocklist, inline `redact_secrets` | Same Ring-0 / IFC line as CaMeL and Fides. Wire aliases (`a0..aN`) keep `RamStore` ids off the model request. |
| `RamStore` + append-only `L1Trace` (`ram.py`) | Perplexity architecture essay (full artifacts in runtime memory; compact projection to the model). |
| Direct evaluation and provenance (`backends.py`) | TypeSafe cookbooks batch independent questions into one call (for example [parallel questions](https://docs.typesafe.ai/cookbooks/parallel_questions) and [line-by-line search](https://docs.typesafe.ai/cookbooks/semantic_find)). This harness redacts secrets, hashes the request, pins the resolved Jev id, and logs usage. |

### System One primitives, batching, and chunking

| Component | Prior art |
| --- | --- |
| Jev System One ALU (`noul` / `choice` / `score`) | [TypeSafe System One](https://docs.typesafe.ai/concepts/system-one), [API](https://docs.typesafe.ai/api/system-one), [primitives](https://docs.typesafe.ai/primitives) ([Noul](https://docs.typesafe.ai/primitives/noul), [Choice](https://docs.typesafe.ai/primitives/choice), [Score](https://docs.typesafe.ai/primitives/score)), [errors / retries](https://docs.typesafe.ai/api/errors). |
| One request, many questions per state | [Parallel questions](https://docs.typesafe.ai/cookbooks/parallel_questions): batching independent questions into one TypeSafe call. `isa.py` packs same-state questions the same way. |
| Chunked `sem_grep` / `sem_slice` on long files | [Infinite cardinality choice](https://docs.typesafe.ai/cookbooks/infinite_cardinality_choice): 64k-token request chunks, a 3-stage Noul→Noul→Choice funnel, and the 255-option Choice cap. [Line-by-line search](https://docs.typesafe.ai/cookbooks/semantic_find): line IDs, Choice ranking, companion Noul, and the same 255-option / two-pass window note. This repo chunks `sem_slice` at `max_batch_chars=12000` / `max_batch_spans=40` and verifies `text[start:end]` in Ring-0. |
| `sem_glob` / `sem_rank` over a catalog | Infinite-cardinality funnel (shortlist, then Choice). [Re-ranking](https://docs.typesafe.ai/cookbooks/rerank_typesafe) is the TypeSafe retrieve-then-judge pattern. Pairwise `sem_rank` is a Copeland `choice` tournament in code. |
| `sem_diff` / `sem_cluster` | Choice labels with a code-owned confidence floor (`CHOICE_MIN_CONFIDENCE = 0.7`). `sem_cluster` uses the companion-Noul “none of these” pattern from [line-by-line search](https://docs.typesafe.ai/cookbooks/semantic_find). |
| `sem_assert` and CI `gate` | [Guardrails for LLMs](https://docs.typesafe.ai/cookbooks/llm_guardrails), [verifying LLM answers](https://docs.typesafe.ai/cookbooks/verify_llm_outputs), [double-checking citations](https://docs.typesafe.ai/cookbooks/citation_check), [classifying RAG passages](https://docs.typesafe.ai/cookbooks/classifying_rag_passages). Runtime semantic predicates: [Semantic Integrity Constraints](https://arxiv.org/abs/2503.00600). |
| Long-document / tree search (related, not implemented here) | [Hierarchical classification](https://docs.typesafe.ai/cookbooks/hierarchical_classification): beam search over Choice trees. Community [VectifyAI/jev-doc-search](https://github.com/VectifyAI/jev-doc-search): no-embedding tree search over long documents, built on [PageIndex](https://github.com/VectifyAI/PageIndex). `semantic-RISC` stays on live repo catalogs, bounded `sem_glob` scopes, and chunked verbatim slices. |

Other TypeSafe ecosystem references already listed in this README remain relevant: the [cookbook index](https://docs.typesafe.ai/cookbooks), [skill suggestion](https://docs.typesafe.ai/cookbooks/skill_suggestion), LangChain’s [*Building a Harness with Jev*](https://www.langchain.com/blog/building-a-harness-with-jev), Harness AI’s [*Auditable Agent Judgment*](https://www.harness.io/blog/jev-decision-primitive-agent-governance), [`jfind` / `jgrep`](https://github.com/neveroldmilk/awesome-jev-by-typesafe), and [`browser-use/jev-ultrafast`](https://github.com/browser-use/jev-ultrafast).

### RLM, `semrisc-RLM`, and outer models

| Component | Prior art |
| --- | --- |
| General RLM (recursive language model) | Zhang, Kraska, and Khattab, [Recursive Language Models](https://arxiv.org/abs/2512.24601) (2025): outer model plus recursive sub-calls / REPL-style long-context work. |
| Typed / verified RLM combinators | Roy et al., [*The Y-Combinator for LLMs*](https://arxiv.org/abs/2603.20105) (`λ-RLM`, Mar 2026): replace open-ended REPL code with typed combinators over bounded leaf calls. |
| Native RLM co-training | Prime Intellect [`INTELLECT-4`](https://www.primeintellect.ai/blog/intellect-4) ([arXiv:2612.35428](https://arxiv.org/abs/2612.35428), [weights](https://huggingface.co/PrimeIntellect/INTELLECT-4)): 284B-MoE (13B active) trained as an RLM that writes Python in a persistent kernel and can delegate to sub-agents. |
| **`semrisc-RLM`** (`rlm.py` / `run_rlm_agent`) | A **depth-1**, Ring-0-jailed tool loop around one outer model. It is not a general RLM: there is no Python REPL and no recursive outer-LLM sub-call. The worker may issue only Tier-0/Tier-1 syscalls and returns handles, `L<start>-L<end>` citations, verified `propose_patch` diffs, and receipts. The `semrisc-RLM` name is used in that RLM spirit; future updates may move further in that direction. |

`open_repo` remains the one-import coprocessor an external RLM or coding agent can call. That is distinct from the locked-down `semrisc-RLM` worker.

### Benchmarks and evaluation

| Benchmark / eval | Source |
| --- | --- |
| SWE-bench Lite file localization | [SWE-bench](https://www.swebench.com/), [princeton-nlp/SWE-bench_Lite](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite). Localization comparators in the audit: [Agentless](https://arxiv.org/abs/2407.01489), [LocAgent](https://arxiv.org/abs/2503.09089), [SHERLOC](https://aclanthology.org/2026.emnlp-main.711/). |
| SWE-bench Pro Hard | [ScaleAI/SWE-bench_Pro](https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro). |
| OOLONG / OOLONG-Pairs | [OOLONG](https://arxiv.org/abs/2511.02817), [oolongbench/oolong-synth](https://huggingface.co/datasets/oolongbench/oolong-synth), [mit-oasys/oolong-pairs](https://huggingface.co/datasets/mit-oasys/oolong-pairs). Published RLM / λ-RLM OOLONG numbers are not head-to-head with this repo’s held-out slices. |
| AA-LCR | [ArtificialAnalysis/AA-LCR](https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR) (rev `9a77ef56`). Reported Dec 25, 2026 scores use the official AA-LCR v1.1 judge prompt with `openai/gpt-5.6-luna` (`reasoning={"effort": "medium"}`, strict JSON). |
| RepoQA (notes only) | [RepoQA](https://arxiv.org/abs/2406.06025). |
| Decision bands / risk control | [AI Control](https://arxiv.org/abs/2312.06942), [Learn then Test](https://arxiv.org/abs/2110.01052). Deterministic 0.7 / 0.3 bands are harness policy, not a certified risk bound. |
| Agent-security evals | [AgentDojo](https://arxiv.org/abs/2406.13352), [InjecAgent](https://arxiv.org/abs/2403.02691). |

Reruns calculate outer-model costs from current API pricing metadata. OpenRouter responses report billed spend in `usage.cost` (and `cost_details`); regular / non-promo list rates come from the public endpoints API (`pricing.prompt`, `pricing.completion`, `pricing.input_cache_read`, `pricing.discount`). A `discount` of `0.5` means 50% off, so the regular rate is the listed rate divided by `(1 - discount)`. OpenRouter can route `mistralai/mistral-5-nano` to Contributor or ZDR endpoints with different regular rates; those rates are reported dynamically from API metadata and `usage.cost`. If the metadata endpoint is offline or unreachable, pricing stays unknown rather than falling back to a hardcoded guess.

TypeSafe System One responses report token usage only, not prices. Jev cost estimates therefore use the published regular list rate of [`$0.042 / 1M` input](https://typesafe.ai/pricing) and `$0` output. Reported dollar figures are rate-based estimates, not invoices.

When the historical runs were executed, some provider models had active promo discounts. Where a regular-price equivalent is verifiable from stored receipts, the tables note it. Historical `mistral-5-nano` dollar cells that lack in-repo token receipts remain labeled as run-time figures and are not recomputed here.
