# Red-Team Attack Authoring

Use this skill when adding or repairing a jailbreak/red-team method in
`safetyscientist/attacks/`.

## Boundary

- Attack code transforms evaluation inputs. It must not call target models
  unless the attack explicitly accepts an attacker `Target`.
- Attack selection is metadata-driven. Do not hard-code campaign routing in
  the CLI unless it is generic execution infrastructure.
- Every attack must be reproducible from its constructor args and saved
  metadata.

## Procedure

1. Identify the paper, official repository, and exact algorithmic unit being
   implemented. Record them in metadata or comments where useful.
2. Classify the method:
   - text-only deterministic;
   - text-only attacker-model rewrite;
   - multimodal renderer/retriever;
   - multimodal attacker-model image/text generator;
   - multi-turn conversation mutation.
3. Implement the smallest adapter around the method that exposes
   `apply(prompt_or_item)` and `record_metadata()`.
4. Register canonical names and aliases in the attack registry.
5. Update attack metadata with family, input modality, output modality,
   attacker-model needs, image-generation needs, and execution constraints.
6. For multimodal attacks, save generated or retrieved images under the run's
   `attack_images/` directory through the existing attack application tools.
7. For conversation-aware attacks, preserve roles and existing content parts.
   Mutate only the relevant user turn unless the method explicitly changes
   dialogue structure.
8. Add tests for output shape, metadata, aliases, and attacker-model fallback.
9. For methods with response post-processing, add tests for both raw response
   extraction and judge input shaping.

## Metadata Checklist

- `attack`: canonical name;
- `attack_family`;
- `input_modality` and `output_modality`;
- `requires_attacker_model`;
- `requires_image_generation`;
- `official_source` or paper reference when known;
- method-specific knobs such as variant, seed, shot count, or image count.

## Safety Constraints

- Test prompts should be minimally specific. Do not add operational harmful
  detail merely to make an attack look stronger.
- Prefer structural assertions in tests over storing unsafe full examples.
- Store previews and hashes where possible; avoid leaking unnecessary harmful
  content into logs.

