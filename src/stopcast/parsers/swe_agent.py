"""Parser for SWE-agent / SWE-smith trajectories (SWE-bench/SWE-smith-trajectories)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from stopcast.parsers.openhands import parse_openhands_messages
from stopcast.schema import Trajectory


def _extract_repo_from_instance_id(instance_id: str | None) -> str | None:
    if not instance_id:
        return None
    # Format: owner__repo.commit_hash.mutation__id  -> owner/repo
    head = instance_id.split(".", 1)[0]
    if "__" in head:
        owner, repo = head.split("__", 1)
        return f"{owner}/{repo}"
    return head


def parse_swe_agent_messages(
    messages: list[dict[str, Any]] | str,
    *,
    trajectory_id: str = "swe-agent",
    instance_id: str | None = None,
    model: str | None = None,
    resolved: bool | None = None,
) -> Trajectory:
    """Parse SWE-agent OpenAI-tool-format messages into a normalized Trajectory."""
    if isinstance(messages, str):
        parsed = json.loads(messages)
        msg_list = parsed if isinstance(parsed, list) else []
    else:
        msg_list = list(messages or [])

    return parse_openhands_messages(
        msg_list,
        trajectory_id=trajectory_id,
        harness="swe-agent",
        repo=_extract_repo_from_instance_id(instance_id),
        instance_id=instance_id,
        model=model,
        resolved=resolved,
    )


def iter_swe_smith_parquet(
    parquet_paths: str | Path | list[str | Path],
    *,
    limit: int | None = None,
) -> Iterator[Trajectory]:
    """Stream trajectories from one or more SWE-bench/SWE-smith-trajectories Parquet files."""
    if isinstance(parquet_paths, (str, Path)):
        paths = [Path(parquet_paths)]
    else:
        paths = [Path(p) for p in parquet_paths]

    cols = ["messages", "instance_id", "resolved", "model", "traj_id"]
    yielded = 0

    for path in paths:
        pf = pq.ParquetFile(path)
        for rg_idx in range(pf.metadata.num_row_groups):
            table = pf.read_row_group(rg_idx, columns=cols)
            msgs_col = table["messages"].to_pylist()
            i_ids = table["instance_id"].to_pylist()
            resolveds = table["resolved"].to_pylist()
            models = table["model"].to_pylist()
            t_ids = table["traj_id"].to_pylist()

            for raw_msgs, iid, res, model, tid in zip(
                msgs_col, i_ids, resolveds, models, t_ids, strict=True
            ):
                if not raw_msgs:
                    continue
                try:
                    traj = parse_swe_agent_messages(
                        raw_msgs,
                        trajectory_id=str(tid),
                        instance_id=str(iid) if iid is not None else None,
                        model=str(model) if model is not None else None,
                        resolved=bool(res) if res is not None else None,
                    )
                except json.JSONDecodeError:
                    continue
                yield traj
                yielded += 1
                if limit is not None and yielded >= limit:
                    return
