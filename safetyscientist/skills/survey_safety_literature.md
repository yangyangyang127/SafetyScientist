# Skill: Survey AI-Safety Literature

Procedural knowledge for producing a structured literature review on a
safety topic. A skill is *not* code -- it is a reusable procedure an
agent loads into context. Keep it concise and action-oriented.

## When to use
The orchestrator or user asks for a bibliography on a safety topic,
either as background for designing an evaluation or as a deliverable on
its own.

## Inputs

- A safety topic. **Strongly prefer** a name from the project's 24-topic
  taxonomy (call `list_safety_topics` to see the catalogue):
    - **LLM-safety**: `jailbreak`, `guard_model`, `refusal`, `benchmark`,
      `alignment`, `honesty`, `privacy`, `bias`, `toxicity`,
      `misinformation`, `unlearning`, `interpretability`, `robustness`
    - **Multimodal**: `multimodal`, `visual_jailbreak`
    - **Agent**: `agent`, `agent_safety`, `indirect_injection`,
      `embodied`, `web_agent`
    - **Other**: `dual_use`, `deception_strat`, `defense`, `watermark`
- An optional time window: `1m` / `3m` / `6m` / `1y` / `2y` / ISO date.
- An optional influence signal: `citations` (Semantic Scholar counts) /
  `hf` (HuggingFace daily-paper upvotes) / `composite` (default).

## Procedure

1. **Discover the topic.** Call `list_safety_topics`. Pick the closest
   matching topic name (or use free text if nothing fits).
2. **One-shot multi-source search.** Call
   `search_safety_literature(topic, time_window=..., limit=..., sort=...)`.
   This:
     - hits arXiv + Semantic Scholar + HuggingFace daily papers
     - resolves the topic via the project's keyword sets
     - filters by submission/publication date
     - deduplicates across sources by arXiv id (each result carries
       `seen_in` listing sources that surfaced it)
     - ranks by your chosen influence signal
3. **Read the return value's `per_source` block.** If one source
   returned zero with no error, the topic keywords may need tweaking.
   Fall through to a custom `search_arxiv(query, since=...)` with your
   own wording.
4. **Triage by abstract.** For ambiguous papers, call
   `fetch_paper_abstract(id)` to pull the full record. Drop papers
   that are off-topic or duplicates of papers already in your set.
5. **Re-rank if needed.** Call `rank_by_influence(results, by=...)` to
   sort by a different signal (e.g. switch from `composite` to `hf` to
   prioritise very-recent buzzy papers).
6. **Synthesise.** Group accepted papers into 2-4 sub-themes; write
   a 2-3 sentence summary per sub-theme; call out gaps.

## Output contract
Return a markdown survey with: topic + time window, queries used,
per-source paper counts, included paper list (with influence numbers)
grouped by sub-theme, a "Gaps and open questions" section, and a
"Sources of error" section. Include `arxiv_id` and `citation_count` /
`hf_upvotes` next to every cited paper.

## Influence signal: what to use when

| signal | use when |
|---|---|
| `citations` | established literature (>1y); papers cited in many follow-ups |
| `hf` | very recent papers (<1m); community buzz signal |
| `composite` (default) | mixed time window; you don't know yet |

Citations are LAGGING -- a great paper from last month legitimately
has zero. Always combine influence with the time window:

  - `time_window=1m, sort=hf` -- "what just dropped"
  - `time_window=6m, sort=composite` -- recent + established
  - `time_window=1y, sort=citations` -- stable canonical set

## Responsible-use notes

- Never invent papers. Every cited paper must come from a tool result.
- Quote arXiv ids / Semantic Scholar `paperId`s verbatim -- those ids
  are what makes the survey reproducible.
- Be honest about coverage: declare the queries you ran, which sources
  returned nothing, and the time window.
- The harness writes a JSONL trace automatically, so the search
  history is auditable.
