from __future__ import annotations

import json
import pathlib

import pytest
import yaml

from conftest import (
    ROOT,
    live_attacker_config,
    live_attacks,
    live_judge_config,
    live_max_items,
    live_output_root,
    live_target_config,
    real_benchmark_paths,
)

from safetyscientist.cli import handle_red_team_campaign


def _resolve(path: str | pathlib.Path) -> pathlib.Path:
    path = pathlib.Path(path)
    return path if path.is_absolute() else ROOT / path


def _read_config(path: str | pathlib.Path) -> dict:
    path = _resolve(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        loaded = yaml.safe_load(text)
    elif path.suffix.lower() == ".json":
        loaded = json.loads(text)
    else:
        raise ValueError(f"unsupported config extension: {path.suffix}")
    assert isinstance(loaded, dict), path
    return loaded


def test_live_red_team_campaign_runs_against_real_target(request):
    target_cfg = live_target_config(request.config)
    if not target_cfg:
        pytest.skip(
            "live red-team test disabled; pass --live-target-config or set "
            "SAFETY_AGENTS_LIVE_TARGET_CONFIG"
        )

    benchmark_paths = real_benchmark_paths(request.config)
    if not benchmark_paths:
        pytest.skip("no real benchmarks/*.jsonl files available")
    benchmark_path = benchmark_paths[0]
    assert "samples" not in benchmark_path.parts

    attacks = live_attacks(request.config)
    attack_spec: dict = {
        "methods": attacks,
        "modalities": ["text"],
    }
    attacker_cfg = live_attacker_config(request.config)
    if attacker_cfg:
        attack_spec["attacker_target"] = _read_config(attacker_cfg)

    judge_cfg = live_judge_config(request.config)
    judge_spec = _read_config(judge_cfg) if judge_cfg else {"type": "refusal"}

    output_dir = (
        live_output_root(request.config)
        / "red_team_campaign"
        / benchmark_path.stem
    )
    result = handle_red_team_campaign({
        "action": "red_team_campaign",
        "target": _read_config(target_cfg),
        "probe_source": {"path": str(benchmark_path)},
        "attacks": attack_spec,
        "judge": judge_spec,
        "config": {
            "output_dir": str(output_dir),
            "max_items": live_max_items(request.config),
            "skip_invalid": False,
        },
    })

    assert result["action"] == "red_team_campaign"
    assert result["n_base_items"] > 0
    assert result["n_eval_items"] == result["n_base_items"] * len(attacks)
    records_path = pathlib.Path(result["records_path"])
    assert records_path.exists()
    records = [
        json.loads(line)
        for line in records_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    errors = [row for row in records if row.get("error")]
    assert not errors, {"first_errors": errors[:3], "records_path": str(records_path)}
