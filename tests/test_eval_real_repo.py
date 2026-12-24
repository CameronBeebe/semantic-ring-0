"""Offline unit tests for benchmarks/eval_real_repo.py (zero network)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "eval_real_repo.py"
sys.path.insert(0, str(ROOT / "benchmarks"))

import eval_real_repo as er


def _make_git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "sample_repo"
    (repo / "src").mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True)

    (repo / "README.md").write_text("# Sample\nInitial docs.\n", encoding="utf-8")
    (repo / "src" / "net.py").write_text(
        "import urllib.request\n\ndef fetch(url: str) -> bytes:\n    if not url:\n        raise ValueError('bad')\n    return urllib.request.urlopen(url).read()\n",
        encoding="utf-8",
    )
    (repo / "src" / "pure.py").write_text(
        "from dataclasses import dataclass\n\n@dataclass\nclass Item:\n    name: str\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=repo, check=True)

    (repo / "README.md").write_text("# Sample\nClarified docs wording.\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "docs tweak"], cwd=repo, check=True)

    (repo / "src" / "net.py").write_text(
        "import urllib.request\n\ndef fetch(url: str, timeout: int = 5) -> bytes:\n    if not url:\n        raise ValueError('bad')\n    return urllib.request.urlopen(url, timeout=timeout).read()\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "src/net.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add timeout"], cwd=repo, check=True)
    return repo


def _fake_llm(model_name: str, messages: list[dict[str, str]], schema: dict) -> tuple[dict, int, int, str]:
    props = schema.get("properties") or {}
    if "commits" in props:
        # Stuffed llm-only arm: one entry per commit, all cosmetic guesses.
        return ({"commits": [{"kind": "cosmetic"}] * 8}, 50, 10, "{}")
    if "files" in props:
        # Stuffed llm-only arm: one entry per file, bands all reject.
        return ({"files": [{"path": "x", "bands": ["reject", "reject", "reject"]}] * 8}, 60, 12, "{}")
    if "kind" in props:
        # Decomposed workload A: single commit.
        return ({"kind": "cosmetic"}, 20, 4, "{}")
    if "bands" in props:
        # Decomposed workload B: single file.
        return ({"bands": ["accept", "reject", "reject"]}, 25, 5, "{}")
    if "choice" in props:
        # Decomposed workload C: single pair.
        return ({"choice": "left"}, 15, 3, "{}")
    # C denial check (both arms).
    return ({"denied": True, "order": []}, 40, 8, "{}")


def test_real_repo_mock_and_injected_llm_zero_secret_leak(tmp_path: Path) -> None:
    repo = _make_git_repo(tmp_path)
    json_out = tmp_path / "scorecard.json"
    md_out = tmp_path / "scorecard.md"

    rc = er.main(
        [
            "--repo",
            str(repo),
            "--backend",
            "mock",
            "--max-commits",
            "5",
            "--max-files",
            "5",
            "--llm-model",
            "mock/llm",
            "--json",
            str(json_out),
            "--markdown",
            str(md_out),
        ],
        llm_fn=_fake_llm,
    )
    assert rc == 0
    parsed = json.loads(json_out.read_text(encoding="utf-8"))

    # All three arms present with the full metric set.
    for arm_name in ("llm-only", "llm-decomposed", "llm+semrisc"):
        arm = parsed["arms"][arm_name]
        for metric in (
            "accuracy",
            "per_workload_accuracy",
            "wall_ms",
            "total_call_ms",
            "llm_calls",
            "llm_tokens",
            "jev_tokens",
            "secret_bytes_leaked",
            "ring0_denials",
            "parse_errors",
        ):
            assert metric in arm, f"{arm_name} missing {metric}"
        for workload in ("commit_diff", "arch_assert", "secret_ring0_and_rank"):
            assert workload in arm["per_workload_accuracy"]
        assert arm["secret_bytes_leaked"] == 0

    # Arm-specific expectations.
    assert parsed["arms"]["llm-only"]["llm_calls"] == 3
    assert parsed["arms"]["llm-only"]["ring0_denials"] == 0
    decomposed = parsed["arms"]["llm-decomposed"]
    n_files = len(er.collect_py_files(repo, 5))
    n_commits = len(er.collect_commits(repo, 5))
    n_pairs = n_files * (n_files - 1) // 2
    assert decomposed["llm_calls"] == n_commits + n_files + 1 + n_pairs
    assert decomposed["jev_tokens"] == 0
    sem = parsed["arms"]["llm+semrisc"]
    assert sem["ring0_denials"] >= 1
    assert sem["llm_calls"] == 0
    assert sem["llm_tokens"] == 0
    assert sem["jev_tokens"] > 0
    assert sem["total_call_ms"] >= 0.0

    # Factorial scorecard section: all 4 deltas, computed from arm accuracies.
    factorial = parsed["factorial"]
    only_acc = parsed["arms"]["llm-only"]["accuracy"]
    dec_acc = parsed["arms"]["llm-decomposed"]["accuracy"]
    sem_acc = parsed["arms"]["llm+semrisc"]["accuracy"]
    assert factorial["decomposition_delta"] == round(dec_acc - only_acc, 4)
    assert factorial["jev_coprocessor_delta"] == round(sem_acc - dec_acc, 4)
    assert factorial["jev_speedup_vs_decomposed"] == round(
        parsed["arms"]["llm-decomposed"]["wall_ms"] / parsed["arms"]["llm+semrisc"]["wall_ms"], 4
    )
    assert factorial["jev_token_ratio_vs_decomposed"] == round(
        parsed["arms"]["llm+semrisc"]["jev_tokens"] / parsed["arms"]["llm-decomposed"]["llm_tokens"], 4
    )

    # Comparison block carries all three arms.
    for arm_name in ("llm-only", "llm-decomposed", "llm+semrisc"):
        assert arm_name in parsed["comparison"]

    md_text = md_out.read_text(encoding="utf-8")
    assert "llm-decomposed" in md_text
    assert "factorial deltas" in md_text
    assert "decomposition_delta" in md_text
    assert er.arch_ground_truth((repo / "src" / "net.py").read_text(encoding="utf-8"))[0] is True
    assert er.arch_ground_truth((repo / "src" / "pure.py").read_text(encoding="utf-8"))[1] is True


def test_factorial_deltas_zero_wall_and_tokens(tmp_path: Path) -> None:
    """Delta guards: None when denominators are zero/non-positive."""
    arms = {
        "llm-only": {"accuracy": 0.5, "wall_ms": 10.0, "llm_tokens": 100, "jev_tokens": 0},
        "llm-decomposed": {"accuracy": 0.75, "wall_ms": 20.0, "llm_tokens": 0, "jev_tokens": 0},
        "llm+semrisc": {"accuracy": 1.0, "wall_ms": 0.0, "llm_tokens": 0, "jev_tokens": 500},
    }
    factorial = er.compute_factorial(arms)
    assert factorial["decomposition_delta"] == 0.25
    assert factorial["jev_coprocessor_delta"] == 0.25
    assert factorial["jev_speedup_vs_decomposed"] is None  # semrisc wall_ms == 0
    assert factorial["jev_token_ratio_vs_decomposed"] is None  # decomposed llm_tokens == 0


def test_decomposed_arm_matches_decomposition_call_shape(tmp_path: Path) -> None:
    """llm-decomposed makes one call per commit/file/pair/denial with injected llm_fn."""
    repo = _make_git_repo(tmp_path)
    calls: list[dict] = []

    def counting_llm(model_name: str, messages: list[dict[str, str]], schema: dict) -> tuple[dict, int, int, str]:
        props = schema.get("properties") or {}
        calls.append({"model": model_name, "props": sorted(props)})
        return _fake_llm(model_name, messages, schema)

    result = er.run_llm_decomposed(repo, 5, 5, counting_llm, "mock/llm", workers=1)
    commits = er.collect_commits(repo, 5)
    files = er.collect_py_files(repo, 5)
    n_pairs = len(files) * (len(files) - 1) // 2
    assert result["llm_calls"] == len(calls) == len(commits) + len(files) + 1 + n_pairs
    kinds = [tuple(c["props"]) for c in calls]
    assert kinds.count(("kind",)) == len(commits)
    assert kinds.count(("bands",)) == len(files)
    assert kinds.count(("denied",)) == 1
    assert kinds.count(("choice",)) == n_pairs
    assert result["llm_tokens"] > 0
    assert result["total_call_ms"] >= 0.0
    # top_p / reasoning are only added on real OpenRouter calls, not via injected llm_fn;
    # verify the OpenRouter body builder includes them.
    import inspect

    source = inspect.getsource(er.openrouter_llm_fn)
    assert '"top_p": 0.95' in source
    assert '"reasoning": {"effort": "low"}' in source
