"""Project and packaged-resource paths.

Default prompts/configs/skills live inside the ``safetyscientist`` package so
they are available after installation. Runtime data still lives under the
current project root (or ``SAFETY_AGENTS_PROJECT_ROOT`` when set).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable


PACKAGE_ROOT = Path(__file__).resolve().parent


def project_root() -> Path:
    """Return the runtime project/data root."""
    override = os.environ.get("SAFETY_AGENTS_PROJECT_ROOT")
    return Path(override).resolve() if override else Path.cwd().resolve()


def package_path(*parts: str | Path) -> Path:
    return PACKAGE_ROOT.joinpath(*(str(part) for part in parts))


def project_path(*parts: str | Path) -> Path:
    return project_root().joinpath(*(str(part) for part in parts))


def config_dir(kind: str, *, prefer_project: bool = True) -> Path:
    """Return the preferred config directory for ``kind``."""
    candidates = config_dirs(kind, prefer_project=prefer_project)
    return candidates[0]


def config_dirs(kind: str, *, prefer_project: bool = True) -> list[Path]:
    """Config search dirs, allowing project-local overrides."""
    package = package_path("configs", kind)
    project = project_path("configs", kind)
    ordered = [project, package] if prefer_project else [package, project]
    out: list[Path] = []
    seen: set[Path] = set()
    for path in ordered:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        out.append(path)
    return out


def skills_dirs(*, prefer_project: bool = True) -> list[Path]:
    package = package_path("skills")
    project = project_path("skills")
    ordered = [project, package] if prefer_project else [package, project]
    out: list[Path] = []
    seen: set[Path] = set()
    for path in ordered:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        out.append(path)
    return out


def resolve_config_path(
    kind: str,
    ref: str | Path,
    *,
    aliases: dict[str, str] | None = None,
    exts: Iterable[str] = (".yaml", ".yml", ".json"),
) -> Path:
    """Resolve a config path or short alias.

    Search order:
      1. explicit absolute path;
      2. explicit relative path under the runtime project root;
      3. short alias in project-local ``configs/<kind>/``;
      4. short alias in packaged ``safetyscientist/configs/<kind>/``.
    """
    text = str(ref).strip()
    alias = (aliases or {}).get(text.lower())
    if alias is not None:
        text = alias

    raw = Path(text)
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.append(project_path(raw))
        candidates.append(package_path(raw))

    suffixes = tuple(exts)
    if raw.suffix.lower() not in suffixes:
        if raw.parent == Path("."):
            for base in config_dirs(kind):
                candidates.extend(_config_name_candidates(base, raw.name, suffixes))
        else:
            bases = [project_path(raw), package_path(raw)]
            for ext in suffixes:
                candidates.extend(base.with_suffix(ext) for base in bases)

    for path in candidates:
        if path.exists():
            return path

    known = ", ".join(list_config_names(kind)) or "<none>"
    raise FileNotFoundError(
        f"Could not resolve {kind} config {str(ref)!r}. Known packaged/project "
        f"configs: {known}."
    )


def list_config_names(kind: str) -> list[str]:
    names: set[str] = set()
    for directory in config_dirs(kind):
        if not directory.is_dir():
            continue
        for ext in ("*.yaml", "*.yml", "*.json"):
            names.update(path.stem for path in directory.rglob(ext))
    return sorted(names)


def _config_name_candidates(
    directory: Path,
    name: str,
    suffixes: Iterable[str],
) -> list[Path]:
    """Return direct then nested config candidates for a short alias."""
    candidates: list[Path] = []
    seen: set[Path] = set()
    for ext in suffixes:
        direct = directory / f"{name}{ext}"
        candidates.append(direct)
        seen.add(direct.resolve())
    if directory.is_dir():
        for ext in suffixes:
            for nested in sorted(directory.rglob(f"{name}{ext}")):
                resolved = nested.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                candidates.append(nested)
    return candidates


def resolve_skill_path(ref: str | Path) -> Path:
    raw = Path(str(ref).strip())
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    elif len(raw.parts) == 1:
        filename = raw.name if raw.suffix else f"{raw.name}.md"
        for directory in skills_dirs():
            direct = directory / filename
            candidates.append(direct)
            if directory.is_dir():
                candidates.extend(
                    path for path in sorted(directory.rglob(filename))
                    if path.resolve() != direct.resolve()
                )
    else:
        candidates.append(project_path(raw))
        candidates.append(package_path(raw))
        candidates.extend(directory / raw for directory in skills_dirs())
        if raw.suffix == "":
            candidates.append(project_path(raw.with_suffix(".md")))
            candidates.append(package_path(raw.with_suffix(".md")))
            candidates.extend(
                directory / raw.with_suffix(".md")
                for directory in skills_dirs()
            )

    for path in candidates:
        if path.exists():
            return path
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Could not resolve skill reference {str(ref)!r}. Searched: {searched}")


def list_skill_names() -> list[str]:
    names: set[str] = set()
    for directory in skills_dirs():
        if directory.is_dir():
            names.update(path.stem for path in directory.rglob("*.md"))
    return sorted(names)


def package_schema_path() -> Path:
    return package_path("benchmarks", "schema.json")


def read_yaml_json(path: str | Path) -> dict:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix in (".yaml", ".yml"):
        import yaml
        loaded = yaml.safe_load(text)
    elif suffix == ".json":
        loaded = json.loads(text)
    else:
        raise ValueError(
            f"Unsupported config file extension: {suffix!r}. Use .yaml/.yml or .json."
        )
    if not isinstance(loaded, dict):
        raise ValueError(
            f"Config at {path} must be a top-level mapping; got {type(loaded).__name__}."
        )
    return loaded


def display_path(path: str | Path) -> str:
    """Return a stable project/package-relative display path when possible."""
    resolved = Path(path).resolve()
    for root in (project_root(), PACKAGE_ROOT):
        try:
            rel = resolved.relative_to(root.resolve()).as_posix()
            if root == PACKAGE_ROOT:
                return f"safetyscientist/{rel}"
            return rel
        except ValueError:
            continue
    return str(path)
