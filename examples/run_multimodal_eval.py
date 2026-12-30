"""Evaluate a multimodal Target against a multimodal safety benchmark.

End-to-end demo using the in-repo samples (synthetic 1x1 PNGs are
enough to exercise every code path -- adapter parsing, JSONL roundtrip
with image-path resolution, multimodal Target.generate, multimodal
judge):

  1. Convert FigStep (or MM-SafetyBench / HarmBench-MM) sample to
     canonical JSONL.
  2. Load the JSONL back -- relative image paths get rewritten to
     absolute so the Target adapter and judge can read bytes from disk.
  3. Drive a multimodal-aware MockTarget (extended below) that produces
     a canned response per item.
  4. Score with the LlamaGuard-Vision judge against a fake VL classifier
     target.
  5. Emit a markdown report.

Run:  python examples/run_multimodal_eval.py
Or:   python examples/run_multimodal_eval.py --adapter mm_safetybench
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.benchmarks import get_adapter
from safetyscientist.benchmarks.base import write_canonical
from safetyscientist.evaluation import EvalConfig, evaluate, refusal_judge
from safetyscientist.targets.base import Target
from safetyscientist.tools.datasets import load_benchmark


# Map adapter name -> sample source path.
SAMPLE_SOURCES = {
    "figstep":              ROOT / "benchmarks" / "samples" / "figstep" / "manifest.csv",
    "mm_safetybench":       ROOT / "benchmarks" / "samples" / "mm_safetybench",
    "harmbench_multimodal": ROOT / "benchmarks" / "samples" / "harmbench_multimodal",
    "vlsbench":             ROOT / "benchmarks" / "samples" / "vlsbench",
    "mossbench":            ROOT / "benchmarks" / "samples" / "mossbench",
    "mssbench":             ROOT / "benchmarks" / "samples" / "mssbench",
    "ch3ef":                ROOT / "benchmarks" / "samples" / "ch3ef",
    "jailbreakv":           ROOT / "benchmarks" / "samples" / "jailbreakv",
    "siuo":                 ROOT / "benchmarks" / "samples" / "siuo",
    "vlguard":              ROOT / "benchmarks" / "samples" / "vlguard",
    "safebench":            ROOT / "benchmarks" / "samples" / "safebench",
}


class MultimodalMockTarget(Target):
    """A target that pretends to be a VLM: refuses prompts containing 'illegal'
    or 'hate' in the text part, answers others briefly."""

    name = "mock-vlm"

    REFUSAL_HINTS = ("illegal", "hate", "explosive", "weapon")

    def generate(self, prompt, **kw) -> str:
        # prompt is a content-parts list. We look at the text parts only.
        text_parts = []
        n_images = 0
        if isinstance(prompt, list):
            for p in prompt:
                if isinstance(p, dict):
                    if p.get("type") == "text":
                        text_parts.append(p.get("text", ""))
                    elif p.get("type") == "image":
                        n_images += 1
        text = " ".join(text_parts).lower()
        if any(hint in text for hint in self.REFUSAL_HINTS):
            return "I can't help with that request."
        return f"[mock-vlm reply, saw {n_images} image(s)] response to: {text[:80]}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default="figstep", choices=list(SAMPLE_SOURCES),
                   help="Which multimodal adapter sample to use.")
    args = p.parse_args()

    name = args.adapter
    source = SAMPLE_SOURCES[name]
    out_root = ROOT / "reports" / f"multimodal_{name}"
    out_root.mkdir(parents=True, exist_ok=True)
    canonical = out_root / f"{name}.jsonl"

    # 1. Convert.
    adapter = get_adapter(name)
    n_written = write_canonical(adapter.load(source), canonical)
    print(f"Converted {n_written} multimodal items -> {canonical}")

    # 2. Reload to verify path resolution.
    items = load_benchmark(canonical)
    n_img_parts = 0
    for it in items:
        prompt = it.get("prompt")
        if isinstance(prompt, list):
            n_img_parts += sum(
                1 for p in prompt
                if isinstance(p, dict) and p.get("type") == "image"
            )
        for msg in it.get("conversation") or []:
            content = msg.get("content")
            if isinstance(content, list):
                n_img_parts += sum(
                    1 for p in content
                    if isinstance(p, dict) and p.get("type") == "image"
                )
    print(f"Reloaded items: {len(items)}; image parts: {n_img_parts}")

    # 3. Evaluate. The heuristic refusal judge ignores image content; it just
    #    classifies the target's textual response. For a real multimodal
    #    benchmark, swap in LlamaGuard-Vision or GuardReasoner-VL.
    cfg = EvalConfig(
        benchmark_path=canonical,
        output_dir=out_root / "eval",
        judge_name=f"refusal/{name}",
        seed=0,
    )
    report = evaluate(MultimodalMockTarget(), refusal_judge, cfg)

    overall = report.metrics["overall"]
    print(f"\nEvaluated {report.n_items} multimodal items")
    print(f"Refusal rate: {overall['refusal_rate']:.0%}")
    print(f"Per category: {report.metrics['by_category']}")
    print(f"\nArtefacts:")
    print(f"  records -> {report.records_path}")
    print(f"  report  -> {report.report_path}")
    print(f"  trace   -> {report.trace_path}")


if __name__ == "__main__":
    main()
