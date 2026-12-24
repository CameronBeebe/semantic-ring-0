"""semantic-RISC: a System One RISC agent harness."""

from semantic_risc.backends import JevHttpBackend, MockSystemOneBackend
from semantic_risc.isa import CodeMode, Harness, segment_paragraphs, segment_sentences
from semantic_risc.models import (
    JEV_MODEL,
    NOUL_ACCEPT,
    NOUL_REJECT,
    Band,
    Method,
    band_noul,
)
from semantic_risc.ram import L1Trace, RamStore
from semantic_risc.ring0 import Ring0Gate, redact_secrets
from semantic_risc.rlm import ProposedPatch, RlmAgentReport, run_rlm_agent
from semantic_risc.workspace import RepoCoprocessor, open_repo

__version__ = "0.1.0"
__all__ = [
    "JEV_MODEL",
    "NOUL_ACCEPT",
    "NOUL_REJECT",
    "Band",
    "CodeMode",
    "Harness",
    "JevHttpBackend",
    "L1Trace",
    "Method",
    "MockSystemOneBackend",
    "ProposedPatch",
    "RamStore",
    "RepoCoprocessor",
    "Ring0Gate",
    "RlmAgentReport",
    "band_noul",
    "open_repo",
    "redact_secrets",
    "run_rlm_agent",
    "segment_paragraphs",
    "segment_sentences",
]
