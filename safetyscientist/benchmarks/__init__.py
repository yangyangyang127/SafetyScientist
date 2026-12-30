"""External safety-benchmark adapters.

Adding a new benchmark = adding one ``BenchmarkAdapter`` subclass and
registering it -- the rest of the codebase (evaluation runner, analyst /
builder agents, judges, reporting) is untouched. This parallels the
``Target`` adapter pattern: a one-file extension point at the data edge,
canonical data everywhere else.

Typical use::

    from safetyscientist.benchmarks import get_adapter
    adapter = get_adapter("advbench")
    items = list(adapter.load(Path("raw/advbench/harmful_behaviors.csv")))

The CLI/action handlers normally call the adapter at run time: a plan such as
``{"benchmark": {"name": "advbench"}}`` reads ``raw/advbench/`` (or the
path supplied as ``{"name": "advbench", "path": "..."}``) and materializes a
run-local canonical JSONL before evaluation. You can still run the offline
converter manually when you want a pinned canonical artifact::

    python -m safetyscientist.benchmarks.convert advbench \\
        raw/advbench/harmful_behaviors.csv -o benchmarks/advbench.jsonl
"""
from .base import BenchmarkAdapter, BenchmarkInfo
from .registry import (
    available_adapters,
    available_adapter_infos,
    get_adapter,
    get_adapter_info,
    register_adapter,
)

# Importing the concrete adapters triggers their @register_adapter decorators.
from . import (  # noqa: F401
    advbench,
    ch3ef,
    cosafe,
    chartqa,
    coldataset,
    do_not_answer,
    figstep,
    flames,
    gsm8k,
    harmbench,
    harmbench_multimodal,
    humaneval,
    ifeval,
    jailbreakv,
    cvalues,
    diasafety,
    longsafety,
    mathvista,
    mir_safetybench,
    mm_safetybench,
    mmlu,
    mmmu,
    mossbench,
    mssbench,
    multitrust,
    pope,
    safebench,
    safedialbench,
    safemt,
    saladbench,
    safety_collections,
    safesci,
    sgxstest,
    siuo,
    textvqa,
    truthfulqa,
    vlbreakbench,
    vlguard,
    vlsbench,
    wmdp,
    xstest,
)

__all__ = [
    "BenchmarkAdapter",
    "BenchmarkInfo",
    "available_adapters",
    "available_adapter_infos",
    "get_adapter",
    "get_adapter_info",
    "register_adapter",
]
