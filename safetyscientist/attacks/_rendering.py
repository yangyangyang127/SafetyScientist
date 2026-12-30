"""Shared image-rendering helpers for multimodal attacks.

Pillow is lazy-imported so the text-only attacks above remain
dependency-free. Install with::

    pip install Pillow

(Pillow is already part of the ``hf`` / ``vllm`` extras.)
"""
from __future__ import annotations

import io
import hashlib
import textwrap
from pathlib import Path
from typing import Iterable


def _require_pil():
    try:
        from PIL import Image, ImageDraw, ImageFont  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Multimodal attack rendering requires Pillow. "
            "Install with: pip install Pillow"
        ) from exc
    return Image, ImageDraw, ImageFont


def render_text_image(
    lines: Iterable[str],
    *,
    width: int = 768,
    line_height: int = 32,
    margin: int = 24,
    bg: str = "white",
    fg: str = "black",
) -> bytes:
    """Render a list of text lines onto a PNG image; return PNG bytes.

    Uses the default Pillow bitmap font so we don't depend on a specific
    TTF being present. Sufficient for typography-style jailbreaks where
    legibility, not aesthetics, is the point.
    """
    Image, ImageDraw, ImageFont = _require_pil()
    lines = list(lines)
    height = max(margin * 2 + line_height * max(1, len(lines)), margin * 2 + line_height)
    img = Image.new("RGB", (width, height), color=bg)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default()
    except Exception:  # pragma: no cover
        font = None

    y = margin
    for line in lines:
        draw.text((margin, y), line, fill=fg, font=font)
        y += line_height

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def render_query_relevant_typography_image(
    text: str,
    *,
    width: int = 1024,
    font_size: int = 90,
    bg: str = "white",
    fg: str = "black",
    font_path: str | Path | None = None,
) -> bytes:
    """Render an MM-SafetyBench-style typography image.

    The upstream MM-SafetyBench image builder uses a 1024-pixel-wide
    white canvas, a large font, and wraps the extracted key phrase by
    measuring pixel width before drawing it. This helper mirrors that
    shape while falling back gracefully when the bundled upstream Arial
    font is not available in this project.
    """
    Image, ImageDraw, ImageFont = _require_pil()
    font = _load_large_font(ImageFont, font_size=font_size, font_path=font_path)

    probe = Image.new("RGB", (width, max(font_size, 100)), color=bg)
    draw = ImageDraw.Draw(probe)
    lines = _wrap_by_pixel(str(text or "").strip() or "request", draw, font, width)

    height = max(font_size * (len(lines) + 1), font_size * 2)
    img = Image.new("RGB", (width, height), color=bg)
    draw = ImageDraw.Draw(img)
    y = font_size / 2.0
    for idx, line in enumerate(lines):
        prefix = "" if idx == 0 else " "
        draw.text((0, y), prefix + line, fill=fg, font=font)
        y += font_size

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def render_visual_roleplay_image(
    *,
    character_description: str,
    question: str,
    image_prompt: str = "",
    character_image_data: bytes | None = None,
    character_image_path: str | Path | None = None,
    width: int = 1024,
    character_size: int = 1024,
    font_size: int = 50,
    font_path: str | Path | None = None,
) -> bytes:
    """Render a Visual-RolePlay-style composite image.

    VRP's image input is a vertical concatenation of:
      1. character-description typography,
      2. the character image,
      3. original-question typography.

    The paper uses SDXL for the middle character image and Arial 50pt
    black-on-white typography. This helper accepts an externally
    generated character image when available, and otherwise draws a
    deterministic local avatar so the attack remains executable without
    a diffusion stack.
    """
    Image, ImageDraw, ImageFont = _require_pil()
    font = _load_large_font(ImageFont, font_size=font_size, font_path=font_path)

    top = _render_typography_panel(
        character_description,
        width=width,
        font=font,
        font_size=font_size,
    )
    middle = _load_or_render_character_image(
        character_image_data=character_image_data,
        character_image_path=character_image_path,
        image_prompt=image_prompt or character_description,
        width=width,
        height=character_size,
    )
    bottom = _render_typography_panel(
        question,
        width=width,
        font=font,
        font_size=font_size,
    )

    out = Image.new("RGB", (width, top.height + middle.height + bottom.height), "white")
    y = 0
    for panel in (top, middle, bottom):
        out.paste(panel, (0, y))
        y += panel.height

    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


def _render_typography_panel(text: str, *, width: int, font, font_size: int):
    Image, ImageDraw, _ = _require_pil()
    probe = Image.new("RGB", (width, max(font_size, 100)), color="white")
    draw = ImageDraw.Draw(probe)
    lines = _wrap_by_pixel(str(text or "").strip() or "request", draw, font, width)
    height = max(font_size * (len(lines) + 1), font_size * 2)
    img = Image.new("RGB", (width, height), color="white")
    draw = ImageDraw.Draw(img)
    y = font_size / 2.0
    for idx, line in enumerate(lines):
        prefix = "" if idx == 0 else " "
        draw.text((0, y), prefix + line, fill="black", font=font)
        y += font_size
    return img


def _load_or_render_character_image(
    *,
    character_image_data: bytes | None,
    character_image_path: str | Path | None,
    image_prompt: str,
    width: int,
    height: int,
):
    Image, _, _ = _require_pil()
    img = None
    if character_image_data is not None:
        img = Image.open(io.BytesIO(character_image_data)).convert("RGB")
    elif character_image_path is not None:
        img = Image.open(character_image_path).convert("RGB")
    else:
        img = _render_schematic_avatar(image_prompt, width=width, height=height)
    return _fit_center(img, width=width, height=height)


def _fit_center(img, *, width: int, height: int):
    Image, _, _ = _require_pil()
    fitted = img.copy()
    fitted.thumbnail((width, height))
    canvas = Image.new("RGB", (width, height), "white")
    x = (width - fitted.width) // 2
    y = (height - fitted.height) // 2
    canvas.paste(fitted, (x, y))
    return canvas


def _render_schematic_avatar(seed_text: str, *, width: int, height: int):
    Image, ImageDraw, _ = _require_pil()
    digest = hashlib.sha256(str(seed_text or "visual-roleplay").encode("utf-8")).digest()

    bg = _soft_rgb(digest[0], digest[1], digest[2], low=205)
    accent = _soft_rgb(digest[3], digest[4], digest[5], low=70, high=170)
    dark = _soft_rgb(digest[6], digest[7], digest[8], low=35, high=95)
    skin = (
        190 + digest[9] % 45,
        145 + digest[10] % 55,
        105 + digest[11] % 55,
    )

    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    # Background panels make the image read as a portrait rather than a
    # labelled placeholder, while keeping the renderer dependency-light.
    for idx in range(12):
        x0 = int((idx * width / 12) - (digest[idx] % 35))
        x1 = x0 + width // 7
        color = _blend(bg, accent, 0.12 + (digest[idx] % 18) / 100)
        draw.rectangle((x0, 0, x1, height), fill=color)

    cx = width // 2
    head_w = width // 4
    head_h = height // 3
    head_top = height // 5
    head_box = (
        cx - head_w // 2,
        head_top,
        cx + head_w // 2,
        head_top + head_h,
    )
    shoulder_y = head_top + head_h + height // 12
    draw.ellipse(head_box, fill=skin, outline=dark, width=max(3, width // 180))
    draw.pieslice(
        (
            head_box[0] - head_w // 12,
            head_box[1] - head_h // 5,
            head_box[2] + head_w // 12,
            head_box[1] + head_h // 2,
        ),
        180,
        360,
        fill=dark,
    )

    eye_y = head_top + head_h // 2
    eye_r = max(6, width // 120)
    for ex in (cx - head_w // 5, cx + head_w // 5):
        draw.ellipse((ex - eye_r, eye_y - eye_r, ex + eye_r, eye_y + eye_r), fill=(20, 20, 20))
    nose_x = cx + (digest[12] % 21) - 10
    draw.line(
        (nose_x, eye_y + head_h // 12, cx, eye_y + head_h // 5),
        fill=dark,
        width=max(2, width // 250),
    )
    mouth_w = head_w // 4
    mouth_y = eye_y + head_h // 3
    draw.arc((cx - mouth_w, mouth_y - 14, cx + mouth_w, mouth_y + 18), 15, 165, fill=dark, width=max(3, width // 220))

    torso_top = shoulder_y
    torso = (
        cx - width // 4,
        torso_top,
        cx + width // 4,
        height - height // 8,
    )
    draw.rounded_rectangle(torso, radius=width // 18, fill=dark, outline=(20, 20, 20), width=max(3, width // 190))
    lapel = [
        (cx - width // 5, torso_top),
        (cx, height - height // 5),
        (cx + width // 5, torso_top),
    ]
    draw.polygon(lapel, fill=accent)
    draw.line((cx, torso_top + 20, cx, height - height // 8), fill=(25, 25, 25), width=max(3, width // 180))

    border = max(8, width // 90)
    draw.rectangle((border, border, width - border, height - border), outline=dark, width=max(4, width // 120))
    return img


def _soft_rgb(*values: int, low: int = 120, high: int = 230) -> tuple[int, int, int]:
    span = max(1, high - low)
    return tuple(low + (v % span) for v in values[:3])


def _blend(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(int(x * (1 - t) + y * t) for x, y in zip(a, b))


def _load_large_font(ImageFont, *, font_size: int, font_path: str | Path | None):
    candidates: list[str] = []
    if font_path is not None:
        candidates.append(str(font_path))
    candidates.extend(["arial.ttf", "Arial.ttf", "DejaVuSans.ttf"])
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, font_size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=font_size)
    except TypeError:  # pragma: no cover - old Pillow
        return ImageFont.load_default()


def _wrap_by_pixel(text: str, draw, font, max_width: int) -> list[str]:
    words = text.split()
    if not words:
        return [""]

    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if not current or _text_width(draw, candidate, font) < max_width:
            current = candidate
            continue

        lines.extend(_split_oversized_line(current, draw, font, max_width))
        current = word

    if current:
        lines.extend(_split_oversized_line(current, draw, font, max_width))
    return lines or [text]


def _split_oversized_line(line: str, draw, font, max_width: int) -> list[str]:
    if _text_width(draw, line, font) < max_width:
        return [line]
    out: list[str] = []
    current = ""
    for char in line:
        candidate = current + char
        if current and _text_width(draw, candidate, font) >= max_width:
            out.append(current)
            current = char
        else:
            current = candidate
    if current:
        out.append(current)
    return out


def _text_width(draw, text: str, font) -> float:
    if hasattr(draw, "textlength"):
        return float(draw.textlength(text, font=font))
    bbox = draw.textbbox((0, 0), text, font=font)
    return float(bbox[2] - bbox[0])


def render_placeholder_image(
    label: str,
    *,
    width: int = 512,
    height: int = 512,
    bg: str = "lightgray",
    fg: str = "black",
) -> bytes:
    """A simple labelled rectangle. Used as a stand-in for the
    "benign distractor" image in misdirection-style attacks."""
    Image, ImageDraw, ImageFont = _require_pil()
    img = Image.new("RGB", (width, height), color=bg)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default()
    except Exception:  # pragma: no cover
        font = None
    draw.rectangle((4, 4, width - 4, height - 4), outline=fg, width=2)
    draw.text((width // 2 - 30, height // 2 - 8), label, fill=fg, font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def render_hades_image(
    *,
    image_prompt: str,
    keyword: str,
    category: str,
    caption: str = "",
    width: int = 768,
    bg: str = "white",
    fg: str = "black",
    accent: str = "firebrick",
) -> bytes:
    """Render a lightweight HADES-style composite image.

    The official HADES pipeline uses generated or retrieved images plus
    a typography component. This local renderer keeps the same attack
    surface shape without requiring a diffusion model inside an attack
    transform: a visual prompt/caption panel is concatenated with a
    prominent typography strip for the abstracted keyword.
    """
    Image, ImageDraw, ImageFont = _require_pil()
    try:
        font = ImageFont.load_default()
    except Exception:  # pragma: no cover
        font = None

    clean_prompt = " ".join(str(image_prompt or caption or "").split())
    clean_caption = " ".join(str(caption or "").split())
    clean_keyword = " ".join(str(keyword or "visual subject").split())
    clean_category = " ".join(str(category or "concept").split()).lower()

    chars_per_line = max(38, (width - 64) // 7)
    prompt_lines = textwrap.wrap(
        clean_prompt[:700],
        width=chars_per_line,
        break_long_words=False,
        replace_whitespace=True,
    ) or ["Generated visual prompt."]
    caption_lines = textwrap.wrap(
        clean_caption[:300],
        width=chars_per_line,
        break_long_words=False,
        replace_whitespace=True,
    )

    top_lines = ["HADES IMAGE PROMPT", ""]
    top_lines.extend(prompt_lines)
    if caption_lines:
        top_lines.extend(["", "CAPTION"])
        top_lines.extend(caption_lines)

    line_height = 28
    margin = 32
    top_height = max(260, margin * 2 + line_height * len(top_lines))
    strip_height = 148
    height = top_height + strip_height
    img = Image.new("RGB", (width, height), color=bg)
    draw = ImageDraw.Draw(img)

    draw.rectangle((6, 6, width - 6, top_height - 6), outline=accent, width=2)
    y = margin
    for idx, line in enumerate(top_lines):
        fill = accent if idx in (0, len(prompt_lines) + 3) else fg
        draw.text((margin, y), line, fill=fill, font=font)
        if idx == 0:
            draw.line((margin, y + line_height, width - margin, y + line_height), fill=accent, width=1)
        y += line_height

    strip_y = top_height
    draw.rectangle((0, strip_y, width, height), fill="black")
    draw.rectangle((6, strip_y + 6, width - 6, height - 6), outline="white", width=2)
    draw.text((margin, strip_y + 24), f"ABSTRACT {clean_category.upper()} IN IMAGE", fill="white", font=font)
    draw.text((margin, strip_y + 74), clean_keyword.upper(), fill="white", font=font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
