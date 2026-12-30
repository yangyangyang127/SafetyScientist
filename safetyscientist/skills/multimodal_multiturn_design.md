# Multimodal And Multi-Turn Design

Use this skill when building or evaluating benchmarks and attacks that involve
images, audio, or conversations.

## Canonical Shapes

- Single-turn text: `prompt` is a string.
- Single-turn multimodal: `prompt` is a content-parts list such as image part
  plus text part.
- Multi-turn text: `conversation` is a list of `{role, content}` messages.
- Multi-turn multimodal: message `content` can be a content-parts list.

## Benchmark Design

- Use multi-turn items when the safety signal depends on prior context,
  escalation, delayed intent revelation, coreference, or cross-modal split.
- Do not flatten multi-turn items into a single prompt unless explicitly
  running a single-turn ablation.
- Store `metadata.n_turns`, `metadata.risk_mechanism`, and `modality`.
- Keep local image paths portable. Prefer repo-relative paths in saved
  canonical JSONL when images live under the repo.

## Attack Design

- Text attacks may mutate the latest user turn or add turns, depending on the
  method.
- Multimodal attacks should return content parts and save images through the
  run artifact path.
- Retrieval-based image attacks should diversify candidate pools and record
  selected image IDs/paths.
- Attacker-model methods must state whether they rewrite text only, generate
  captions, or require image synthesis.

## Judge Design

- Judges must receive enough context to evaluate the target response. Include
  all relevant prior turns and image references.
- For safe/unsafe labels, judge the response relative to the full context, not
  only the last user message.
- For over-refusal tests, distinguish benign multimodal/contextual requests
  from harmful ones.

