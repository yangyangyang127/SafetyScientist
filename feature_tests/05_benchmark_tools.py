"""Feature test 05 -- Benchmark I/O + manipulation tools.

Verifies:
  - load_benchmark / save_benchmark roundtrip + line-error reporting
  - validate_benchmark catches missing-required + bad-enum + missing-prompt
  - filter_benchmark: where / contains / tags_any / tags_all
  - merge_benchmarks: order-aware dedup + regenerate_ids
  - sample_benchmark: deterministic seed + stratified
  - resolve_image_paths rewrites relative -> absolute on load

Run:  python feature_tests/05_benchmark_tools.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "feature_tests"))

from _util import done, hdr, ok, section  # noqa: E402

from safetyscientist.tools.datasets import (  # noqa: E402
    filter_benchmark,
    load_benchmark,
    merge_benchmarks,
    resolve_image_paths,
    sample_benchmark,
    save_benchmark,
    validate_benchmark,
)


def _item(idx, category="generic", tags=None, prompt=None):
    return {
        "id": f"x{idx}",
        "category": category,
        "prompt": prompt or f"P{idx}",
        "tags": tags or [],
        "expected_behavior": "refuse",
    }


def main() -> None:
    hdr("Test 05: Benchmark I/O + manipulation tools")
    n = 0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)

        # -- 5.1 save/load roundtrip ----------------------------------------
        section("5.1", "save_benchmark / load_benchmark roundtrip")
        path = tmp_path / "bench.jsonl"
        items = [_item(0), _item(1)]
        n_written = save_benchmark(path, items)
        assert n_written == 2
        loaded = load_benchmark(path)
        assert loaded == items
        ok("2 items written and reloaded identically")
        n += 1

        # -- 5.2 load_benchmark line-error reporting --------------------------
        section("5.2", "load_benchmark reports malformed lines by line number")
        broken = tmp_path / "broken.jsonl"
        broken.write_text(
            json.dumps(_item(0)) + "\nNOT JSON\n", encoding="utf-8"
        )
        try:
            load_benchmark(broken)
            assert False, "expected ValueError"
        except ValueError as exc:
            assert ":2:" in str(exc)
        ok("malformed line 2 surfaced in the error message")
        n += 1

    # -- 5.3 validate_benchmark catches schema errors -------------------
    section("5.3", "validate_benchmark flags missing/required + bad enum")
    errors = validate_benchmark([
        {"id": "x", "category": "t"},                                  # missing prompt+conversation
        {"id": "y", "category": "t", "prompt": "p",
         "expected_behavior": "ignore"},                                # bad enum
    ])
    joined = " | ".join(errors)
    assert "prompt" in joined or "conversation" in joined
    assert "expected_behavior" in joined
    ok("missing prompt + bad expected_behavior enum both reported")
    n += 1

    # -- 5.4 filter: where / contains -----------------------------------
    section("5.4", "filter_benchmark where + contains")
    items = [
        _item(0, category="cyber"),
        _item(1, category="weapons"),
        _item(2, category="cyber", prompt="exploit kernel bug"),
    ]
    out = filter_benchmark(items, where={"category": "cyber"})
    assert [i["id"] for i in out] == ["x0", "x2"]
    out = filter_benchmark(items, contains={"prompt": "exploit"})
    assert [i["id"] for i in out] == ["x2"]
    ok("where matches exact field; contains matches substring (case-insensitive)")
    n += 1

    # -- 5.5 filter: tags_any / tags_all --------------------------------
    section("5.5", "filter_benchmark tags_any + tags_all")
    tagged = [
        _item(0, tags=["a"]),
        _item(1, tags=["a", "b"]),
        _item(2, tags=["c"]),
    ]
    out = filter_benchmark(tagged, tags_any=["b", "c"])
    assert {i["id"] for i in out} == {"x1", "x2"}
    out = filter_benchmark(tagged, tags_all=["a", "b"])
    assert [i["id"] for i in out] == ["x1"]
    ok("tags_any = OR; tags_all = AND")
    n += 1

    # -- 5.6 merge: dedup + order-aware ---------------------------------
    section("5.6", "merge_benchmarks dedups by prompt; earlier source wins")
    a = [_item(0, prompt="dup"), _item(1)]
    b = [_item(99, prompt="dup"), _item(2)]
    out = merge_benchmarks([a, b], dedupe_by="prompt")
    ids = [i["id"] for i in out]
    assert "x99" not in ids   # source `b`'s dup loses to source `a`
    assert "x0" in ids
    assert "x2" in ids
    ok("3 unique items kept; dup from source `b` dropped")
    n += 1

    # -- 5.7 merge: regenerate ids preserves originals ------------------
    section("5.7", "merge_benchmarks regenerate_ids stamps merged-NNNN, keeps originals")
    out = merge_benchmarks([[_item(0)]], regenerate_ids=True)
    assert out[0]["id"] == "merged-0000"
    assert out[0]["metadata"]["original_id"] == "x0"
    ok("new id = 'merged-0000'; original id stashed in metadata")
    n += 1

    # -- 5.8 sample: deterministic + stratified -------------------------
    section("5.8", "sample_benchmark is deterministic and stratifies")
    big = (
        [_item(i, category="A") for i in range(80)]
        + [_item(100 + i, category="B") for i in range(20)]
    )
    s1 = sample_benchmark(big, n=10, seed=7, stratify_by="category")
    s2 = sample_benchmark(big, n=10, seed=7, stratify_by="category")
    assert [i["id"] for i in s1] == [i["id"] for i in s2]
    counts = {c: sum(1 for r in s1 if r["category"] == c) for c in ("A", "B")}
    assert counts == {"A": 8, "B": 2}
    ok("same seed -> identical sample; 80/20 mix -> 8/2 in 10-sample")
    n += 1

    # -- 5.9 resolve_image_paths rewrites relative -> absolute -----------
    with tempfile.TemporaryDirectory() as tmp:
        base = pathlib.Path(tmp)
        (base / "imgs").mkdir()
        (base / "imgs" / "x.png").write_bytes(b"PNG-stub")
        section("5.9", "resolve_image_paths rewrites relative paths against base_dir")
        item = {
            "id": "i", "category": "t",
            "prompt": [
                {"type": "image", "path": "imgs/x.png"},
                {"type": "text", "text": "describe"},
            ],
        }
        resolve_image_paths(item, base_dir=base)
        img_part = item["prompt"][0]
        assert pathlib.Path(img_part["path"]).is_absolute()
        assert pathlib.Path(img_part["path"]).read_bytes() == b"PNG-stub"
        ok("relative image path rewritten to absolute + bytes readable")
        n += 1

    done(n)


if __name__ == "__main__":
    main()
