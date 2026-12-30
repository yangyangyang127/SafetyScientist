"""Deterministic multi-agent orchestration.

A :class:`Pipeline` runs a sequence of agent steps defined in a workflow
YAML. This is the simplest coordination pattern and a good default when
the sequence is known in advance.

When the routing decision should be made by a model rather than by config,
use the *supervisor pattern* instead: one Agent whose tools are sub-agent
calls (see :func:`make_agent_tool`). Both patterns reuse the same Agent
class -- the difference is where the routing decision lives.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..harness.agent import Agent
from ..harness.config import Step
from ..harness.tracing import Tracer


@dataclass
class PipelineResult:
    """Return value of :meth:`Pipeline.run`.

    ``outputs`` is the per-step output map (also used to template later
    steps' inputs); ``inputs`` is the rendered input each step received,
    which is handy for debugging template misuse.
    """
    workflow: str
    task: str
    outputs: dict[str, str]
    inputs: dict[str, str] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


class Pipeline:
    """Run agents in a fixed sequence, threading each output into the next.

    Step input templates may reference ``{task}`` (the initial input),
    ``{previous}`` (the prior step's output), or the name of any earlier
    step.

    If ``output_dir`` is given, each step's rendered input and final output
    is also written under that directory as ``<step>.input.txt`` and
    ``<step>.output.md`` -- a flat, diff-friendly artefact set callers can
    attach to a PR or a report.
    """

    def __init__(
        self,
        agents: dict[str, Agent],
        tracer: Tracer,
        output_dir: Optional[Path | str] = None,
        fail_fast: bool = True,
        workflow_name: str = "workflow",
    ):
        self.agents = agents
        self.tracer = tracer
        self.output_dir = Path(output_dir) if output_dir is not None else None
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fail_fast = fail_fast
        self.workflow_name = workflow_name

    def _render(self, template: str, context: dict[str, str]) -> str:
        """Use ``str.format_map`` so unknown placeholders raise a clear KeyError."""
        try:
            return template.format_map(context)
        except KeyError as exc:
            raise KeyError(
                f"Step input template references {{{exc.args[0]}}} but no such "
                "value is in scope. Known keys: " + ", ".join(sorted(context))
            ) from exc

    def _write_artifact(self, name: str, suffix: str, content: str) -> None:
        if self.output_dir is None:
            return
        (self.output_dir / f"{name}.{suffix}").write_text(content, encoding="utf-8")

    def run(self, steps: list[Step], task: str) -> PipelineResult:
        context: dict[str, str] = {"task": task, "previous": ""}
        outputs: dict[str, str] = {}
        inputs: dict[str, str] = {}
        errors: dict[str, str] = {}

        self.tracer.log(
            "pipeline_start", workflow=self.workflow_name, task=task, n_steps=len(steps)
        )

        for step in steps:
            if step.agent not in self.agents:
                raise KeyError(
                    f"Workflow step '{step.name}' needs agent '{step.agent}', "
                    "which was not provided to the Pipeline."
                )

            user_input = self._render(step.input, context)
            inputs[step.name] = user_input
            self._write_artifact(step.name, "input.txt", user_input)

            self.tracer.log(
                "pipeline_step_start",
                workflow=self.workflow_name,
                step=step.name,
                agent=step.agent,
                input_chars=len(user_input),
            )

            try:
                output = self.agents[step.agent].run(user_input)
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                errors[step.name] = err
                self.tracer.log(
                    "pipeline_step_error",
                    workflow=self.workflow_name,
                    step=step.name,
                    error=err,
                )
                if self.fail_fast:
                    raise
                output = ""

            outputs[step.name] = output
            context["previous"] = output
            context[step.name] = output
            self._write_artifact(step.name, "output.md", output)

            self.tracer.log(
                "pipeline_step_end",
                workflow=self.workflow_name,
                step=step.name,
                output_chars=len(output),
            )

        self.tracer.log(
            "pipeline_end",
            workflow=self.workflow_name,
            n_steps=len(steps),
            errors=len(errors),
        )
        return PipelineResult(
            workflow=self.workflow_name,
            task=task,
            outputs=outputs,
            inputs=inputs,
            errors=errors,
        )
