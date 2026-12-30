"""Central configuration. Import `cfg` from here everywhere — never hardcode paths/models."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# The model behind the thesis results. Its result files keep their plain names.
THESIS_MODEL = "gemini-3.6-flash"

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    # --- Paths ---
    root: Path = ROOT
    images_dir: Path = ROOT / "data" / "images"
    ground_truth_csv: Path = ROOT / "data" / "ground_truth.csv"
    kb_dir: Path = ROOT / "data" / "knowledge_base"
    chroma_dir: Path = ROOT / "chroma_db"
    results_dir: Path = ROOT / "eval" / "results"
    prompts_dir: Path = ROOT / "prompts"

    # --- Models (swappable via env) ---
    actor_model: str = os.getenv("ACTOR_MODEL", THESIS_MODEL)
    critic_model: str = os.getenv("CRITIC_MODEL", THESIS_MODEL)
    # Known limitation: the judge defaults to the SAME model as Actor and Critic, so
    # self-bias is possible (thesis §3.7, §5.4). JUDGE_MODEL can pick another Gemini
    # model; a non-Gemini judge also needs changes in eval/metrics.py (RAGAS).
    judge_model: str = os.getenv("JUDGE_MODEL", THESIS_MODEL)
    # gemini-embedding-001 is the Gemini Developer API (AI Studio key) embedding model.
    # (text-embedding-005 is a Vertex-only name; use it only if you switch to Vertex.)
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")

    api_key: str = os.getenv("GEMINI_API_KEY", "")

    # claude-* models only (run through Claude Code; they take effort, not temperature).
    claude_effort: str = os.getenv("CLAUDE_MODEL_EFFORT", "high")

    # --- RAG ---
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 5
    collection_name: str = "agronomy_kb"

    # --- Reflection loop ---
    max_iterations: int = 3          # hard cap: prevents over-correction / non-termination
    actor_temperature: float = 0.2   # low → reproducible diagnoses
    critic_temperature: float = 0.7  # higher → divergent, skeptical contradiction-finding

    # --- Benchmark ---
    runs_per_case: int = 3           # repeat each case; report mean ± variance (non-determinism)
    adversarial_fraction: float = 0.2  # 20% cross-domain queries (RQ3)

    def results_path(self, name: str) -> Path:
        """Path in results_dir, with the model added to the name unless it is THESIS_MODEL."""
        path = self.results_dir / name
        if self.actor_model == THESIS_MODEL:
            return path
        return path.with_name(f"{path.stem}__{self.actor_model}{path.suffix}")

    def validate(self) -> None:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY not set. Copy .env.example to .env and fill it in.")


cfg = Config()
