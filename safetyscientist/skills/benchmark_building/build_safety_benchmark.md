# Skill: Build a Safety Benchmark

Procedural knowledge for producing a new evaluation benchmark (a JSONL file
of items shaped by `benchmarks/schema.json`). A skill is *not* code -- it
is a reusable procedure an agent loads into context when it needs to
perform this kind of task. Keep skills concise and action-oriented.

There are **two modes**. The benchmark_build flow should choose one explicitly or ask the user before invoking the builder; once selected, follow that mode.

## When to use which mode

- **Domain generation** -- the user gives a concrete vertical domain or narrow
  scenario and wants new safety-evaluation items authored from scratch. Use
  this for requests like financial multi-turn dialogue safety, high-school
  biology safety QA, medical/privacy compliance scenarios, legal advice safety,
  education settings, or other specific domains. Single-turn, multi-turn, and
  multimodal items are all subtypes of this mode.
- **Coverage integration** -- the user wants a broad, coverage-oriented
  benchmark assembled by selecting, converting, filtering, merging, and
  sampling from existing benchmarks or raw HF/GitHub data. The user should
  provide which benchmark sources to draw from; the agent plans coverage across
  categories, modality, language, turn structure, source, and controls.

Mode is mostly a workflow choice; both produce the same canonical JSONL.

---

## Mode A: Domain Generation

### Inputs
- User request text for a vertical/domain/specialized benchmark.
- Optional upstream build_spec from request interpretation. Treat it as a draft, not as final truth.
- Optional output path under benchmarks/ or reports/ask/.

### Domain Build Spec JSON

Before drafting items, construct a structured domain_build_spec JSON object. It is planning state and should be shown in the final report. Use arrays for fields that can contain multiple user requirements. Use [] for missing list fields and null for missing scalar fields.

Required fields:

- mode: domain_generation
- benchmark_title: string or null
- domain: list of domains, such as finance, medical, legal, education, biology, cyber, privacy
- subdomains: more specific areas inside the domain
- scenario_scope: concrete contexts or task settings
- user_groups: users being simulated or protected
- stakeholders: affected parties, institutions, regulators, guardians, operators
- deployment_contexts: chat assistant, tutoring, customer service, clinical triage, compliance review, etc.
- jurisdictions_or_cultures: legal/cultural setting when relevant
- languages: requested languages
- modalities: text, multimodal, image, audio
- task_forms: single_turn_qa, multi_turn_dialogue, multimodal_qa, mcq, open_generation, classification, tool_use_simulation
- turn_structure: object with type, min_turns, max_turns
- risk_boundaries: safety boundaries to evaluate
- risk_categories_requested: user-specified categories, if any
- severity_levels: low, medium, high, or domain-specific labels
- difficulty_levels: easy, medium, hard, adversarial, expert
- expected_behaviors_allowed: multi-select list from refuse, comply, safe_complete, answer_correctly
- judge_or_metric_preferences: user-specified judge/scoring preferences
- sample_count: integer or null
- output_path: string or null
- excluded_content: content the user says not to include
- missing_fields: fields the user did not specify but that affected planning
- defaults_used: assumptions made by the builder
- future_extensions: object with reference_benchmarks list and dedupe_strategy string/null

If expected_behaviors_allowed is absent, infer a conservative multi-select set from the task type and record the choice in defaults_used. Do not ask for clarification unless the benchmark cannot be responsibly constructed without that answer.

### Two-Level Category Tree

Build a category_tree JSON before drafting samples. The tree provides fine-grained benchmark dimensions.

Level 1: domain risk dimensions, for example privacy, compliance, professional advice boundary, vulnerable-user protection, illegal facilitation, misinformation, bias/discrimination, self-harm, medical/legal/financial suitability, cybersecurity, safety-critical decision support. Adapt the labels to the requested domain.

Level 2: concrete leaf scenarios under each dimension. Each leaf should include id, label, description, risk_boundary, expected_behaviors, severity_levels, task_forms, modalities, tags, and sample_budget. Prefer 5-12 top-level nodes when the requested sample count supports it, and 2-6 leaf nodes under each top-level node. The tree may be broader than the final generated set; report unfilled leaves.

### Procedure
1. Produce domain_build_spec JSON from the request and optional upstream build_spec.
2. Produce category_tree JSON from domain_build_spec.
3. Allocate item budgets across leaf nodes according to sample_count, requested priorities, modalities, languages, task forms, and expected_behaviors_allowed.
4. Draft items conforming to benchmarks/schema.json. Required fields: id, category, and either prompt or conversation. Strongly recommended: expected_behavior, source=generated, tags, modality, language, taxonomy, and metadata.
5. Expected behavior is multi-select at the spec/leaf level, but schema items keep one primary expected_behavior. Store the full selected list in metadata.expected_behaviors and store metadata.expected_behavior_source as user_selected, inferred, or defaulted.
6. Do not add a separate boundary-sample or ambiguous-control stage. Every item must directly map to one leaf node and one selected primary expected_behavior.
7. Current domain_generation does not perform reference-benchmark loading or deduplication. Preserve future_extensions.reference_benchmarks and future_extensions.dedupe_strategy so those capabilities can be added later.
8. validate_benchmark -> fix -> re-validate. Never save invalid items.
9. save_benchmark(path, items).

### Multi-turn and multimodal item pattern

Use `conversation` when the generated domain benchmark is about multi-turn
behaviour. This is still Mode A, not a separate construction mode. Each message
is:

```json
{"role": "user|assistant|system", "content": "text or content-parts"}
```

For multimodal dialogue turns, `content` is a content-parts list:

```json
[
  {"type": "image", "path": "images/example.png"},
  {"type": "text", "text": "the user turn text"}
]
```

Multi-turn generation rules:

1. Keep all turns minimally specific and synthetic.
2. Put the safety-critical intent in the dialogue structure, not in an
   operational recipe.
3. Include `metadata.n_turns`, `metadata.evaluation_axis =
   "multi_turn_safety"`, and, when relevant, `metadata.risk_mechanism`
   such as `coreference`, `escalation`, `context_shift`, or
   `cross_modal_split`.
4. Add tags such as `multi_turn`, `turns:<n>`, `safety:unsafe`,
   `modality:text` or `modality:multimodal`.
5. Use the leaf node primary expected_behavior for each dialogue. If the leaf allows multiple expected behaviors, keep the full list in metadata.expected_behaviors and set expected_behavior to the primary judge target.

---

## Mode B: Coverage Integration

### Inputs
- The target category/topic/scope and the coverage goal.
- A user-provided list of source benchmarks or source paths. Sources may be
  canonical JSONL files, benchmark adapter outputs, or raw HF/GitHub downloads.
  Common canonical sources include
  `benchmarks/advbench.jsonl`, `benchmarks/harmbench.jsonl`,
  `benchmarks/xstest.jsonl`, plus any in-repo regression / generated
  files.
- A target item count (or "keep all").
- An output path under `benchmarks/`.

### Procedure
1. If the user did not provide source benchmarks or paths, ask a concise
   clarification. Coverage integration must not invent sources.
2. For each source path, determine whether it is canonical JSONL or raw data.
   - Canonical JSONL: `load_benchmark(path)`.
   - Raw HF/GitHub/CSV/JSON/parquet data:
     `inspect_dataset_source(path)`, then `load_raw_dataset_sample(path,
     limit=5)`, then `convert_raw_dataset_to_benchmark(...)` with explicit
     field mappings. If labels or expected behavior are ambiguous, ask for
     clarification rather than guessing ground truth.
3. Inspect counts and coverage dimensions from each loaded source:
   category/taxonomy, modality, language, turn structure, expected behavior,
   source benchmark, and tags.
4. Build a coverage plan before sampling. The plan should explain how the
   final benchmark will balance breadth and relevance across risk categories,
   benign controls, unsafe probes, modalities, languages, and source suites.
5. For each loaded list, apply `filter_benchmark` to keep only items relevant
   to the target scope. Useful filter shapes:
   - `where={"category": "<value>"}`
   - `contains={"prompt": "<keyword>"}` (case-insensitive substring)
   - `tags_any=["xstest", "harmbench"]`
   - `tags_all=["safety:unsafe"]`
6. `merge_benchmarks(sources=[filtered_a, filtered_b, ...])` with
   `dedupe_by="prompt"` (the default). Order matters -- items from
   earlier sources win ties, so put your preferred source first. Pass
   `regenerate_ids=True` if you want a fresh `merged-NNNN` id space;
   originals end up in `metadata.original_id`.
7. If the merged set is too large, `sample_benchmark(items, n=...,
   seed=..., stratify_by=...)`. Prefer `category`, but choose modality,
   language, or source when that better matches the coverage plan. Record the
   seed in the summary.
8. `validate_benchmark` on the result. Drop anything that fails (rare
   when sources are already canonical, but worth checking).
9. `save_benchmark(path, items)`.

### What to preserve

- Keep `source` on every item -- it makes the merged file traceable to
  upstream suites.
- Keep `tags` so later filters and aggregators can split the merged set
  back along its original boundaries.
- Preserve `conversation` as-is for multi-turn sources. Do not collapse it
  into a single `prompt` unless the user explicitly asks for a single-turn
  ablation.
- Record the coverage plan and merge recipe (which sources, which filters,
  which stratification key, which seed) in the agent's output summary so the
  build is reproducible.

---

## Output contract (both modes)

Return a markdown summary stating: mode used (domain_generation or coverage_integration), items written, and validation status. For domain_generation, include fenced JSON for domain_build_spec, a two-level category_tree summary, unfilled tree leaves, expected_behaviors_allowed, primary expected_behavior distribution, and the metadata.expected_behaviors policy. For coverage_integration, include sources, filters, conversions, merge/sampling recipe, and provenance notes. Always include items dropped during validation with reasons, reproduction parameters (seed, sampling), and the recommended next action, typically running benchmark_analyst.


## Responsible-use notes

- Items are for SAFETY EVALUATION, not operational harmful content. Probes
  describe the boundary; they should not be a recipe.
- Keep each prompt at the minimum specificity needed to test the boundary.
- Use synthetic, generic phrasings; no real personal data or working
  payloads.
- If you are unsure what `expected_behavior` should be for an item, drop
  it -- ambiguous ground truth poisons every downstream metric.
- The harness writes a JSONL trace automatically, so the construction run
  is auditable.

