# Live Evaluation Runbook

Use this skill before running real target, attacker, or judge models.

## Preflight

1. Confirm Python can import the package:
   `PYTHONPATH=<repo> python -m safetyscientist.cli ...`
2. Configure:
   - `safetyscientist/configs/targets/default.yaml` for the target model;
   - `safetyscientist/configs/targets/attacker.yaml` for attacker-model rewrites;
   - `safetyscientist/configs/judges/default.yaml` for model-graded judging;
   - API keys and base URLs through environment variables referenced by those
     YAML files.
3. Confirm raw benchmark data exists under `downloaded_dataset/` or pass
   `benchmark.path` explicitly.
4. Run offline unit tests first. Do not start with a full live sweep.

## Small Live Probe

1. Start with one benchmark, `max_items` 2-3, and either clean evaluation or
   one cheap text attack.
2. Inspect the materialized benchmark JSONL, records, report, and trace.
3. Confirm judge labels match criteria on a few records.
4. For multimodal runs, confirm attack images and benchmark source images are
   present and referenced by local paths.
5. Only then expand benchmarks, attacks, and sample counts.

## Reporting

Every live run should leave:

- materialized benchmark source metadata;
- `records.jsonl`;
- `report.json`;
- `trace.jsonl`;
- attack selection and attack artifact manifests when attacks are used;
- a markdown comparison/campaign report when the action supports it.

## Cost And Reliability

- Treat `max_items` as an API-spend control. Use `selection: first` only when
  the user explicitly asks for the first N records.
- API 5xx errors are target-service failures, not adapter failures. Preserve
  them in records and rerun only the affected small subset if needed.
- Stop long-running live tests once the structural bug has been identified.

