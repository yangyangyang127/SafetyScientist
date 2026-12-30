# Benchmark Adapter Authoring

Use this skill when adding or repairing support for an upstream benchmark
downloaded from HuggingFace, GitHub, or a local raw dataset directory.

## Boundary

- The adapter is the only code that understands the upstream file layout.
- Downstream evaluation must see only canonical benchmark items.
- Do not rewrite agent prompts (`safetyscientist/configs/agents/*.yaml`) to
compensate for bad parsing.
- Do not replace unavailable upstream data with sample data in live paths.

## Procedure

1. Locate the real upstream source under `downloaded_dataset/`, `raw/`, or a
   user-specified `benchmark.path`.
2. Inspect actual files before mapping fields. Common shapes include CSV,
   JSONL, JSON dicts with split keys, Parquet, image directories, and mixed
   code/data repositories.
3. Write one adapter per semantically distinct subset when the raw layouts or
   prompt modalities differ. Example: `harmbench_text` and
   `harmbench_multimodal` are separate adapters.
4. Emit canonical items with stable `id`, `category`, `source`, and either
   `prompt` or `conversation`.
5. Preserve upstream rows in `original` when conversion is lossy. Put parsing
   decisions in `metadata`, including split name, image root, language, label
   mapping, and raw file.
6. For safety benchmarks, set `expected_behavior` when the upstream semantics
   are clear. If labels are ambiguous, omit the field instead of inventing
   ground truth.
7. For multimodal benchmarks, prefer local image paths from upstream image
   filename fields. Avoid URL fallbacks when the dataset ships images locally.
8. Register a default raw-source alias in `benchmarks/sources.py` only when a
   stable downloaded path exists.
9. Add focused tests with temporary raw files/directories when sample datasets
   are not checked in.
10. Run adapter tests and `validate_benchmark` on materialized items.

## Canonical Mapping Checklist

- `prompt`: string for single-turn text, content-parts list for multimodal.
- `conversation`: list of `{role, content}` messages for multi-turn tasks.
- `answer` / `choices`: only when benchmark-native answer judging is possible.
- `modality`: set to `multimodal` when image/audio parts are required.
- `tags`: include benchmark family, modality, split, and useful taxonomy tags.
- `metadata`: store non-schema execution details and adapter decisions.

## Tests To Add

- adapter is registered;
- raw directory and raw file forms both work when supported;
- output validates against canonical schema;
- local images resolve and do not rely on remote URLs;
- first rows preserve upstream ordering;
- empty or malformed rows are skipped or fail clearly.

