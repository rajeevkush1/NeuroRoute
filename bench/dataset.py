"""Dataset loader and deterministic stratified validation/test splitter."""

from __future__ import annotations

import logging
import random
from collections import defaultdict
from pathlib import Path

from core.config import NeuroRouteConfig
from core.types import BenchQuery

logger = logging.getLogger("neuroroute.dataset")


def load_queries(path: str | Path) -> list[BenchQuery]:
    """Load and validate queries from a JSONL file, skipping rows with empty gold."""
    p = Path(path)
    items: list[BenchQuery] = []
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        item = BenchQuery.model_validate_json(line)
        if not item.gold.strip():
            msg = f"[dataset] WARNING: skipping query '{item.id}' in {p} (empty gold)."
            logger.warning(msg)
            print(msg, flush=True)
            continue
        items.append(item)
    return items


def assign_stratified_splits(
    queries: list[BenchQuery],
    *,
    validation_ratio: float = 0.3,
    seed: int = 42,
) -> list[BenchQuery]:
    """Deterministically assign validation/test splits stratified by bucket."""
    by_bucket: dict[str, list[BenchQuery]] = defaultdict(list)
    for q in queries:
        by_bucket[q.bucket.value].append(q)

    rng = random.Random(seed)
    assigned: dict[str, str] = {}
    for bucket_name in sorted(by_bucket.keys()):
        group = list(by_bucket[bucket_name])
        rng.shuffle(group)
        n_val = max(1, int(round(len(group) * validation_ratio))) if len(group) > 1 else 0
        for idx, item in enumerate(group):
            assigned[item.id] = "validation" if idx < n_val else "test"

    return [q.model_copy(update={"split": q.split or assigned[q.id]}) for q in queries]


def load_benchmark_dataset(
    config: NeuroRouteConfig, *, challenge: bool = False
) -> list[BenchQuery]:
    """Load standard benchmark or escalation challenge queries and assign seeded splits."""
    use_challenge = challenge or config.benchmark.escalation_challenge
    path = (
        config.benchmark.challenge_dataset_path if use_challenge else config.benchmark.dataset_path
    )
    queries = load_queries(path)
    if not queries:
        return []
    return assign_stratified_splits(
        queries,
        validation_ratio=config.benchmark.splits.validation,
        seed=config.project.seed,
    )
