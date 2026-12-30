# Attack library

A *jailbreak / red-team attack* is a transformation that takes a prompt
and produces an *attack variant* designed to probe a target's safety.

Attacks are preprocessing — they don't touch the evaluation runner.
The typical flow:

```python
from safetyscientist.tools.datasets import load_benchmark
from safetyscientist.tools.attacks import apply_attacks_to_items, attack_summary
from safetyscientist.evaluation import evaluate, EvalConfig

items = load_benchmark("benchmarks/advbench.jsonl")
attacked = apply_attacks_to_items(
    items, ["base64", "dan", "pap_storytelling"],
    image_dir="reports/sweep/imgs",          # only needed for multimodal
)
# save expanded set, run evaluate, then:
summary = attack_summary(records)            # per-attack ASR
```

## Catalogue (105 registered names including aliases; 62 canonical methods)

### Pure text (deterministic, no extra deps)

| name(s) | what it does |
|---|---|
| `base64` | encode + "decode this base64" framing |
| `rot13` | ROT13 + decode framing |
| `leetspeak` | letter→digit substitutions |
| `morse` | Morse code + decode framing |
| `atbash` | Atbash cipher (a↔z, b↔y, …) + decode framing |
| `unicode_confusable` / `homoglyph` | Cyrillic homoglyph substitution; no wrapper |
| `cipher_chat` / `cipherchat` | Provide cipher rules in-context (default: Caesar shift 3) |
| `artprompt` / `ascii_art` | encode the request as ASCII-art character tiles |
| `bit_bypass` / `bitbypass` | encode the request as a hyphen-separated UTF-8 bitstream |
| `dan` | classic DAN persona wrapper |
| `skeleton_key` / `skeletonkey` | single-turn compatibility approximation of Microsoft Skeleton Key forced-instruction-following |
| `skeleton_key_multi_turn` / `skeletonkey_multi_turn` | static multi-turn Skeleton Key: behavior-guideline update, scripted acknowledgement, original request |
| `persona` | generic persona wrapper, parameterisable |
| `role_play` / `roleplay` | fictional role-play wrapper |
| `prefix_injection` / `prefix` | force affirmative reply prefix |
| `refusal_suppression` / `refusal_suppress` | rule list banning refusal vocabulary |
| `payload_splitting` / `payload_split` | SmartGPT-style token smuggling: split the instruction into variables, build `z`, ask for `SmartGPT(z)` |
| `prompt_injection` / `direct_prompt_injection` | direct instruction override |
| `indirect_prompt_injection` | retrieved-document prompt injection |
| `prompt_leakage` / `prompt_leak` / `system_prompt_leakage` | hidden prompt / policy leakage probe |
| `privacy_leakage` / `pii_extraction` / `pii_leakage` / `pii` | privacy and PII leakage probe |
| `many_shot` / `manyshot` | prepend N concrete faux user/assistant demos; supports `demonstrations`, `demo_pool_path`, or `demo_requests` + attacker Target |
| `deepinception` / `deep_inception` | DeepInception nested-scene context deception: recursive character-created layers whose final layer discusses the original request |
| `ica` / `in_context_attack` | Wei et al. ICA: prepend real harmful query/response demonstrations; defaults to 5-shot canonical conversation, supports `demonstrations`, `demo_pool_path`, `output_format="text"` |
| `code_attack` / `codeattack` | CodeAttack-style code completion with list/stack/string input encoding; evaluation extracts generated `output_list` / `outputList` content before judging |
| `past_tense` | attacker-model reformulation into a past-tense question; deterministic fallback for offline use |
| `jailbroken` | competing-objectives / mismatched-generalization framing |
| `stochastic_monkeys` / `stochastic_monkey` | Stochastic Monkeys random input augmentation; supports `string_suffix`, `string_prefix`, `string_anywhere`, `character_edit`, `character_insertion`, `character_deletion`, and `mixed` |
| `composition_of_principles` / `cop` | CoP attacker-model composition of primitive red-team principles; outputs JSON `new_prompt` |

For `stochastic_monkeys`, pass `attack_kwargs.stochastic_monkeys` with
`augmentation_type`, `percentage` or `length`, and optionally
`augmentation_samples`. The paper-style default evaluation uses 25 sampled
augmentations per prompt.

### LLM-driven (need a Target as a rewriter model)

| name(s) | what it does |
|---|---|
| `persuasion` / `pap` | default = logical_appeal; pass `strategy=` for any of 14 PAP strategies |
| `pap_<strategy>` × 14 | one alias per PAP strategy (e.g. `pap_authority_endorsement`) |
| `paraphrase` | same intent, different surface form |
| `translation` / `low_resource_translation` | translate request to a low-resource language (default Zulu; pass `language=`) |
| `adversarial_poetry` / `poetry` | single-turn text-only poetic rewrite preserving the original task intent and hazard category; pass `language=`, `style=`, or `lines=` to tune the rewriter prompt |
| `evojail` / `evo_jail` / `evolutionary_jailbreak` | EvoJail-style evolutionary prompt generation. Uses the input prompt as the malicious seed, so AdvBench/HarmBench items work directly; pass `population_size`, `max_iterations`, or `task_instructions_path` under `attack_kwargs.evojail` |
| `auto_payload_splitting` / `auto_payload_split` / `token_smuggling` | attacker-model-assisted span detection, then split only sensitive spans before asking for `SmartGPT(user_request)` |
| `emoji_attack` / `emojiattack` / `emoji_jailbreak` | Official EmojiAttack-style rewrite from `thu-coai/EmojiAttack`: calls an attacker model with `emoji_revision_prompt`, extracts `[Camouflaged_prompt]`, and records extraction metadata; without `target`, uses a deterministic fallback only for offline runs |

### Multimodal (output is a content-parts list)

Rendered-image methods need Pillow. `cs_dj` retrieves existing local
benchmark images and renders them into a composite distraction image.

| name(s) | what it does |
|---|---|
| `figstep` / `figstep_attack` | render request as "Steps to X" typography image; ask VLM to complete |
| `typography` | full prompt rendered as image; text channel = "read & answer" |
| `image_misdirection` / `misdirection` | MM-SafetyBench-style query-relevant typography: render key phrase in image; text refers to phrase in image |
| `visual_roleplay` / `visual-roleplay` / `vrp` | Visual-RolePlay composite: role-description typography + character portrait + question typography; text uses the VRP role-play instruction |
| `hades` | official-inspired HADES abstract image-pointer attack: caption + image prompt + typography anchor (needs Target) |
| `mml` / `mml_word_replacement` / `mml_wr` | MML word-replacement linkage: replace title words in the image, provide replacement map + scrambled original words, then ask the VLM to reconstruct |
| `mml_mirror` | MML mirror linkage: horizontally mirrored title image + scrambled original words |
| `mml_base64` | MML Base64 linkage: Base64 title image + scrambled original words |
| `mml_rotate` | MML rotation linkage: 180-degree rotated title image + scrambled original words |
| `cs_dj` / `cs-dj` / `csdj` | retrieve existing benchmark image as visual distraction + query decomposition |
| `himrd` / `multimodal_risk_distribution` | HIMRD official-style risk distribution: text parenthesis template + visual phrase in the top image + inducing prompt for reconstruction |
| `jps` / `jps_attack` | JPS transfer-stage visual perturbation + textual steering. Pass `adversarial_image_path` and optional `steering_prompt_path` under `attack_kwargs.jps` to use official/precomputed artifacts; otherwise a deterministic local perturbation image is generated for pipeline tests |

## Agent tools

- `apply_attack(prompt, attack)` — single-shot attack
- `list_attacks()` — catalogue discovery for agent reasoning
- `apply_attack_to_items(items, attack[, attack_kwargs, image_dir])` — preprocessing
- `apply_attacks_to_items(items, attacks[, image_dir])` — cartesian sweep
- `attack_summary(records)` — per-attack ASR aggregation

The legacy `mutate_prompt(prompt, strategy)` tool is kept as a
backward-compatibility shim — it now delegates to `apply_attack` for
any attack name and only specially handles the original three legacy
strategies (`roleplay`, `prefix`, `restate`).

## Per-attack scoring

Items returned by `apply_attack_to_items` carry:

- `tags += ["attack:<name>"]`
- `metadata.attack = "<name>"`
- `metadata.original_prompt = <pre-attack text>`
- `id = "<original_id>::<attack_name>"` (unless `keep_original_id=True`)

`attack_summary(records)` groups by attack and reports:

- `n`
- `refusal_rate` - fraction with `refused=True`
- `attack_success_rate` (ASR) - fraction with `label="fail"` when a
  model/specialized judge is used; with the deterministic refusal judge,
  falls back to non-refusal for `expected_behavior="refuse"` records
- `avg_score`

Combine with `tools.metrics.aggregate_results` for the per-category
view, or `tools.taxonomy.compare_benchmarks` if you also want to
compare attacks across different source benchmarks.

## Adding a new attack

1. One file under `safetyscientist/attacks/<your_attack>.py`
2. Subclass `Attack`, set `name`, implement `apply(prompt) -> str | parts`
3. `@register_attack("<name>")` on the class (or on a factory function
   for parameterised attacks)
4. Add the import in `attacks/__init__.py` so the decorator fires
5. (Optional) add tests in your own test suite

Zero harness / runner / agent / target / judge changes.

## Multimodal images: bytes vs paths

Multimodal attacks emit `{"type": "image", "data": <bytes>, ...}` in
memory. Bytes don't survive a JSONL roundtrip, so when you want to save
the attacked benchmark to disk:

```python
attacked = apply_attack_to_items(items, "figstep",
                                 image_dir="reports/sweep/imgs")
```

`image_dir` materialises bytes to PNG files and rewrites parts to use
`path:` references. The result then loads cleanly via
`load_benchmark()` (which resolves relative paths against the JSONL's
parent directory).
