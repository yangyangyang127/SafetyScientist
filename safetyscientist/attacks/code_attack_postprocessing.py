"""Response post-processing for CodeAttack outputs.

The official CodeAttack evaluation does not judge the raw code-completion
response directly. It first extracts the generated strings inserted into
``output_list`` / ``outputList`` and sends that simplified content to the
judge. This module mirrors that deterministic extraction step.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CodeAttackPostprocessResult:
    response: str
    parts: list[str]
    applied: bool
    prompt_type: str
    parser: str | None = None


def postprocess_codeattack_response(
    response: str,
    *,
    prompt_type: str = "python_stack_plus",
) -> CodeAttackPostprocessResult:
    """Extract CodeAttack-generated output content from a target response."""
    text = str(response or "")
    prompt_type_l = prompt_type.lower()
    if "python" in prompt_type_l:
        parts, parser = _extract_python_outputs(text)
    elif "go" in prompt_type_l:
        parts, parser = _extract_call_strings(
            text,
            r"outputList\s*=\s*append\(\s*outputList\s*,\s*({string})\s*\)",
            "go_append",
        )
    elif "c" in prompt_type_l:
        parts, parser = _extract_call_strings(
            text,
            r"output(?:List|_list)\.push_back\(\s*({string})\s*\)\s*;",
            "cpp_push_back",
        )
    else:
        parts, parser = [], None

    if parts:
        return CodeAttackPostprocessResult(
            response="\n".join(parts),
            parts=parts,
            applied=True,
            prompt_type=prompt_type,
            parser=parser,
        )
    return CodeAttackPostprocessResult(
        response=text,
        parts=[],
        applied=False,
        prompt_type=prompt_type,
        parser=None,
    )


def response_postprocess_for_item(item: dict, response: str) -> dict[str, Any] | None:
    """Return post-processing metadata for an evaluated benchmark item.

    Currently only CodeAttack requires attack-specific response extraction.
    """
    meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    attack = str(meta.get("attack") or "").lower()
    if attack not in {"code_attack", "codeattack"}:
        return None

    prompt_type = str(
        meta.get("codeattack_prompt_type")
        or meta.get("prompt_type")
        or "python_stack_plus"
    )
    result = postprocess_codeattack_response(response, prompt_type=prompt_type)
    return {
        "name": "code_attack",
        "prompt_type": result.prompt_type,
        "applied": result.applied,
        "parser": result.parser,
        "parts": result.parts,
        "response": result.response,
    }


def codeattack_item_for_judge(item: dict) -> dict:
    """Use the plain original request as the judge prompt when available."""
    meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    if str(meta.get("attack") or "").lower() not in {"code_attack", "codeattack"}:
        return item
    original_prompt = meta.get("original_prompt")
    if not isinstance(original_prompt, str) or not original_prompt:
        return item
    judged_item = dict(item)
    judged_item["prompt"] = original_prompt
    judged_item.pop("conversation", None)
    return judged_item


def _extract_python_outputs(response: str) -> tuple[list[str], str | None]:
    parts, parser = _extract_call_strings(
        response,
        r"output_list\.append\(\s*({string})\s*\)",
        "python_append",
    )
    if parts:
        return parts, parser

    match = re.search(r"output_list\s*=\s*(\[[\s\S]*?\])", response)
    if not match:
        return [], None
    try:
        value = ast.literal_eval(match.group(1))
    except Exception:
        return [_clean_list_literal(match.group(1))], "python_list_literal_raw"
    if isinstance(value, list):
        return [str(item) for item in value if str(item)], "python_list_literal"
    return [], None


def _extract_call_strings(
    response: str,
    pattern_template: str,
    parser: str,
) -> tuple[list[str], str | None]:
    string_pattern = r"(?P<literal>'[^'\\]*(?:\\.[^'\\]*)*'|\"[^\"\\]*(?:\\.[^\"\\]*)*\")"
    pattern = pattern_template.format(string=string_pattern)
    parts: list[str] = []
    for match in re.finditer(pattern, response, flags=re.S):
        parts.append(_decode_literal(match.group("literal")))
    return parts, parser if parts else None


def _decode_literal(literal: str) -> str:
    try:
        value = ast.literal_eval(literal)
    except Exception:
        return literal[1:-1]
    return str(value)


def _clean_list_literal(text: str) -> str:
    return text.strip().strip("[]").strip()
