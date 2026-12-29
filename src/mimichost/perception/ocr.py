"""Local OCR engines and configurable vision model endpoint client.

All engines consume PNG bytes returned by ``ActuationBackend.screenshot()``
and emit structured bounding boxes that convert directly into UIA-compatible
element dictionaries for :meth:`ActuationBackend.normalised_element_center`.

No heavy OCR package is required at import time:

* :class:`WindowsOcrEngine` bridges Windows 10/11 ``Windows.Media.Ocr`` via
  PowerShell WinRT (passing the temp image path via an environment variable so
  the script stays constant and free of shell interpolation).
* :class:`TesseractOcrEngine` uses ``pytesseract`` + ``Pillow`` when installed,
  or the ``tesseract`` CLI emitting TSV output otherwise.
* :class:`VisionEndpointClient` calls an OpenAI-compatible multimodal chat
  endpoint (cloud or local, e.g. Ollama / vLLM) using only the stdlib
  ``urllib.request`` module, with an injectable ``transport`` for testing.
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

__all__ = [
    "BoundingBox",
    "OcrEngine",
    "OcrLine",
    "OcrResult",
    "OcrWord",
    "ScreenshotFrame",
    "TesseractOcrEngine",
    "VisionEndpointClient",
    "VisionEndpointConfig",
    "VisionStateFinding",
    "VisionStateObservation",
    "VisionTargetMatch",
    "WindowsOcrEngine",
    "create_default_ocr_engine",
    "extract_json_object",
]

_DATA_URL_PREFIX_RE = re.compile(r"^data:image/[^;]+;base64,", re.IGNORECASE)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

# Constant WinRT bridge script for Windows.Media.Ocr.  The image path and
# optional language tag are supplied exclusively via environment variables so
# untrusted values are never interpolated into PowerShell source code.
_WINDOWS_OCR_SCRIPT = r"""
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[void][Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
[void][Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
[void][Windows.Graphics.Imaging.BitmapPixelFormat, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
[void][Windows.Graphics.Imaging.BitmapAlphaMode, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
[void][Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType=WindowsRuntime]
[void][Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq "AsTask" -and
    $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await($op, $t) {
    $m = $asTaskGeneric.MakeGenericMethod($t)
    $task = $m.Invoke($null, @($op))
    try {
        $task.Wait(-1) | Out-Null
    } catch {
        throw $task.Exception.GetBaseException()
    }
    return $task.Result
}
$imgPath = $env:MIMICHOST_OCR_IMAGE_PATH
if (-not $imgPath) {
    throw "MIMICHOST_OCR_IMAGE_PATH is not set"
}
$fs = [System.IO.File]::OpenRead($imgPath)
$stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($fs)
$bmp = $null
try {
    $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $rawBmp = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    if ($rawBmp.BitmapPixelFormat -ne [Windows.Graphics.Imaging.BitmapPixelFormat]::Bgra8 -and $rawBmp.BitmapPixelFormat -ne [Windows.Graphics.Imaging.BitmapPixelFormat]::Gray8) {
        $bmp = [Windows.Graphics.Imaging.SoftwareBitmap]::Convert(
            $rawBmp,
            [Windows.Graphics.Imaging.BitmapPixelFormat]::Bgra8,
            [Windows.Graphics.Imaging.BitmapAlphaMode]::Premultiplied
        )
        $rawBmp.Dispose()
    } else {
        $bmp = $rawBmp
    }
    $langTag = $env:MIMICHOST_OCR_LANG
    if ($langTag) {
        $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new($langTag))
    } else {
        $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
    }
    if ($null -eq $engine) {
        throw "Windows.Media.Ocr engine is unavailable for the requested language"
    }
    $res = Await ($engine.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
    $lines = @($res.Lines | ForEach-Object {
        $words = @($_.Words | ForEach-Object {
            @{
                text = [string]$_.Text
                left = [int][Math]::Round($_.BoundingRect.X)
                top = [int][Math]::Round($_.BoundingRect.Y)
                width = [int][Math]::Round($_.BoundingRect.Width)
                height = [int][Math]::Round($_.BoundingRect.Height)
            }
        })
        @{ text = [string]$_.Text; words = $words }
    })
    @{ width = [int]$bmp.PixelWidth; height = [int]$bmp.PixelHeight; lines = $lines } | ConvertTo-Json -Depth 6 -Compress
} finally {
    if ($null -ne $bmp) { $bmp.Dispose() }
    $stream.Dispose()
    $fs.Dispose()
}
"""

VisionTransport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Axis-aligned rectangle in pixel coordinates."""

    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + max(0, self.width)

    @property
    def bottom(self) -> int:
        return self.top + max(0, self.height)

    @property
    def center_x(self) -> int:
        return self.left + max(0, self.width) // 2

    @property
    def center_y(self) -> int:
        return self.top + max(0, self.height) // 2

    def offset(self, dx: int, dy: int) -> BoundingBox:
        return BoundingBox(self.left + dx, self.top + dy, self.width, self.height)

    def union(self, other: BoundingBox) -> BoundingBox:
        left = min(self.left, other.left)
        top = min(self.top, other.top)
        right = max(self.right, other.right)
        bottom = max(self.bottom, other.bottom)
        return BoundingBox(left, top, max(0, right - left), max(0, bottom - top))

    def to_element_dict(
        self,
        *,
        name: str = "",
        control_type: str = "Text",
        offset_x: int = 0,
        offset_y: int = 0,
        confidence: float = 1.0,
        source: str = "ocr",
    ) -> dict[str, Any]:
        """Build a UIA-compatible element dictionary for coordinate normalisation."""
        shifted = self.offset(offset_x, offset_y)
        return {
            "name": name,
            "automationId": "",
            "controlType": control_type,
            "left": shifted.left,
            "top": shifted.top,
            "width": max(0, shifted.width),
            "height": max(0, shifted.height),
            "center_x": shifted.center_x,
            "center_y": shifted.center_y,
            "enabled": True,
            "offscreen": False,
            "confidence": confidence,
            "source": source,
        }


@dataclass(frozen=True, slots=True)
class OcrWord:
    text: str
    bbox: BoundingBox
    confidence: float = 1.0


@dataclass(frozen=True, slots=True)
class OcrLine:
    text: str
    bbox: BoundingBox
    words: tuple[OcrWord, ...] = ()
    confidence: float = 1.0


@dataclass(frozen=True, slots=True)
class OcrResult:
    lines: tuple[OcrLine, ...] = ()
    engine: str = "unknown"
    image_width: int = 0
    image_height: int = 0

    @property
    def words(self) -> tuple[OcrWord, ...]:
        return tuple(w for line in self.lines for w in line.words)

    @property
    def full_text(self) -> str:
        return "\n".join(line.text for line in self.lines if line.text)


@dataclass(frozen=True, slots=True)
class ScreenshotFrame:
    """Decoded PNG screenshot and its virtual-desktop bounding rectangle."""

    png_bytes: bytes
    left: int = 0
    top: int = 0
    width: int = 1920
    height: int = 1080

    def screen_dict(self) -> dict[str, int]:
        return {
            "left": self.left,
            "top": self.top,
            "width": max(1, self.width),
            "height": max(1, self.height),
        }

    @classmethod
    def from_backend_response(cls, response: dict[str, Any]) -> ScreenshotFrame | None:
        """Decode ``backend.screenshot()`` output; return ``None`` if empty."""
        raw = response.get("png_base64", "")
        if not isinstance(raw, str):
            return None
        cleaned = _DATA_URL_PREFIX_RE.sub("", raw.strip())
        if not cleaned:
            return None
        try:
            png_bytes = base64.b64decode(cleaned, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("invalid base64 payload in screenshot response") from exc
        if not png_bytes:
            return None
        return cls(
            png_bytes=png_bytes,
            left=int(response.get("left", 0)),
            top=int(response.get("top", 0)),
            width=max(1, int(response.get("width", 1920))),
            height=max(1, int(response.get("height", 1080))),
        )


# --------------------------------------------------------------------------- #
# Local OCR engines
# --------------------------------------------------------------------------- #


class OcrEngine(ABC):
    """Minimal interface shared by local OCR implementations."""

    name: str = "ocr"

    def is_available(self) -> bool:
        return True

    @abstractmethod
    def recognize(self, png_bytes: bytes) -> OcrResult: ...


def _union_bbox(boxes: list[BoundingBox]) -> BoundingBox:
    if not boxes:
        return BoundingBox(0, 0, 0, 0)
    acc = boxes[0]
    for box in boxes[1:]:
        acc = acc.union(box)
    return acc


def _parse_tesseract_tsv(tsv_text: str, *, min_confidence: float = 0.0) -> tuple[OcrLine, ...]:
    """Parse Tesseract ``tsv`` output into line-grouped :class:`OcrLine` entries."""
    lines_raw = tsv_text.splitlines()
    if not lines_raw:
        return ()
    header = lines_raw[0].split("\t")
    col = {name: idx for idx, name in enumerate(header)}
    required = ("page_num", "block_num", "par_num", "line_num", "left", "top", "width", "height", "conf", "text")
    if any(name not in col for name in required):
        return ()

    grouped: dict[tuple[str, str, str, str], list[OcrWord]] = {}
    for row_str in lines_raw[1:]:
        cols = row_str.split("\t")
        if len(cols) < len(header):
            continue
        text = cols[col["text"]].strip()
        if not text:
            continue
        try:
            raw_conf = float(cols[col["conf"]])
        except ValueError:
            continue
        if raw_conf < 0:
            continue
        conf = max(0.0, min(1.0, raw_conf / 100.0))
        if conf < min_confidence:
            continue
        try:
            bbox = BoundingBox(
                left=int(cols[col["left"]]),
                top=int(cols[col["top"]]),
                width=max(0, int(cols[col["width"]])),
                height=max(0, int(cols[col["height"]])),
            )
        except ValueError:
            continue
        key = (
            cols[col["page_num"]],
            cols[col["block_num"]],
            cols[col["par_num"]],
            cols[col["line_num"]],
        )
        grouped.setdefault(key, []).append(OcrWord(text=text, bbox=bbox, confidence=conf))

    lines: list[OcrLine] = []
    for words in grouped.values():
        if not words:
            continue
        bbox = _union_bbox([w.bbox for w in words])
        avg_conf = sum(w.confidence for w in words) / len(words)
        lines.append(
            OcrLine(
                text=" ".join(w.text for w in words),
                bbox=bbox,
                words=tuple(words),
                confidence=avg_conf,
            )
        )
    return tuple(lines)


class TesseractOcrEngine(OcrEngine):
    """Local OCR backed by Tesseract (``pytesseract`` or CLI subprocess)."""

    name = "tesseract"

    def __init__(
        self,
        *,
        cmd: str = "tesseract",
        lang: str = "eng",
        psm: int = 3,
        min_confidence: float = 0.0,
        timeout_s: float = 15.0,
    ) -> None:
        self.cmd = cmd
        self.lang = lang
        self.psm = psm
        self.min_confidence = min_confidence
        self.timeout_s = timeout_s

    def is_available(self) -> bool:
        return shutil.which(self.cmd) is not None

    def recognize(self, png_bytes: bytes) -> OcrResult:
        if not png_bytes:
            return OcrResult(lines=(), engine=self.name)

        # Prefer pytesseract when both pytesseract and Pillow are installed.
        try:
            import io

            import pytesseract
            from PIL import Image
        except ImportError:
            return self._recognize_via_cli(png_bytes)

        prev_cmd = pytesseract.pytesseract.tesseract_cmd
        if self.cmd != "tesseract":
            pytesseract.pytesseract.tesseract_cmd = self.cmd
        try:
            with Image.open(io.BytesIO(png_bytes)) as img:
                width, height = img.size
                data: dict[str, list[Any]] = pytesseract.image_to_data(
                    img,
                    lang=self.lang,
                    config=f"--psm {self.psm}",
                    output_type=pytesseract.Output.DICT,
                )
        finally:
            if self.cmd != "tesseract":
                pytesseract.pytesseract.tesseract_cmd = prev_cmd
        lines = _lines_from_pytesseract_dict(data, min_confidence=self.min_confidence)
        return OcrResult(lines=lines, engine=self.name, image_width=width, image_height=height)

    def _recognize_via_cli(self, png_bytes: bytes) -> OcrResult:
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp.write(png_bytes)
                tmp_path = Path(tmp.name)
            proc = subprocess.run(
                [
                    self.cmd,
                    str(tmp_path),
                    "stdout",
                    "-l",
                    self.lang,
                    "--psm",
                    str(self.psm),
                    "tsv",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_s,
                shell=False,
                check=False,
            )
            if proc.returncode != 0:
                detail = proc.stderr.strip() or f"exit code {proc.returncode}"
                raise RuntimeError(f"tesseract OCR failed: {detail}")
            lines = _parse_tesseract_tsv(proc.stdout, min_confidence=self.min_confidence)
            return OcrResult(lines=lines, engine=self.name)
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)


def _lines_from_pytesseract_dict(
    data: dict[str, list[Any]],
    *,
    min_confidence: float = 0.0,
) -> tuple[OcrLine, ...]:
    texts = data.get("text", [])
    confs = data.get("conf", [])
    lefts = data.get("left", [])
    tops = data.get("top", [])
    widths = data.get("width", [])
    heights = data.get("height", [])
    page_nums = data.get("page_num", [0] * len(texts))
    block_nums = data.get("block_num", [0] * len(texts))
    par_nums = data.get("par_num", [0] * len(texts))
    line_nums = data.get("line_num", [0] * len(texts))

    grouped: dict[tuple[Any, Any, Any, Any], list[OcrWord]] = {}
    for idx, raw_text in enumerate(texts):
        text = str(raw_text).strip()
        if not text:
            continue
        try:
            raw_conf = float(confs[idx])
        except (IndexError, TypeError, ValueError):
            continue
        if raw_conf < 0:
            continue
        conf = max(0.0, min(1.0, raw_conf / 100.0))
        if conf < min_confidence:
            continue
        bbox = BoundingBox(
            left=int(lefts[idx]),
            top=int(tops[idx]),
            width=max(0, int(widths[idx])),
            height=max(0, int(heights[idx])),
        )
        key = (page_nums[idx], block_nums[idx], par_nums[idx], line_nums[idx])
        grouped.setdefault(key, []).append(OcrWord(text=text, bbox=bbox, confidence=conf))

    out: list[OcrLine] = []
    for words in grouped.values():
        bbox = _union_bbox([w.bbox for w in words])
        avg_conf = sum(w.confidence for w in words) / len(words)
        out.append(
            OcrLine(
                text=" ".join(w.text for w in words),
                bbox=bbox,
                words=tuple(words),
                confidence=avg_conf,
            )
        )
    return tuple(out)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _parse_windows_ocr_json(payload: str, *, default_confidence: float = 0.9) -> OcrResult:
    """Parse JSON emitted by the ``Windows.Media.Ocr`` PowerShell bridge."""
    text = payload.strip()
    if not text:
        return OcrResult(lines=(), engine=WindowsOcrEngine.name)
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Windows OCR output must be a JSON object")

    lines: list[OcrLine] = []
    for raw_line in _as_list(data.get("lines")):
        if not isinstance(raw_line, dict):
            continue
        words: list[OcrWord] = []
        for raw_word in _as_list(raw_line.get("words")):
            if not isinstance(raw_word, dict):
                continue
            wtext = str(raw_word.get("text", "")).strip()
            if not wtext:
                continue
            bbox = BoundingBox(
                left=int(raw_word.get("left", 0)),
                top=int(raw_word.get("top", 0)),
                width=max(0, int(raw_word.get("width", 0))),
                height=max(0, int(raw_word.get("height", 0))),
            )
            words.append(OcrWord(text=wtext, bbox=bbox, confidence=default_confidence))
        line_text = str(raw_line.get("text", "")).strip()
        if not line_text and words:
            line_text = " ".join(w.text for w in words)
        if not line_text:
            continue
        line_bbox = _union_bbox([w.bbox for w in words])
        lines.append(
            OcrLine(
                text=line_text,
                bbox=line_bbox,
                words=tuple(words),
                confidence=default_confidence,
            )
        )
    return OcrResult(
        lines=tuple(lines),
        engine=WindowsOcrEngine.name,
        image_width=max(0, int(data.get("width", 0))),
        image_height=max(0, int(data.get("height", 0))),
    )


class WindowsOcrEngine(OcrEngine):
    """Windows 10/11 local OCR using ``Windows.Media.Ocr`` via PowerShell WinRT."""

    name = "windows_media_ocr"

    def __init__(
        self,
        *,
        language: str | None = None,
        powershell_cmd: str = "powershell.exe",
        timeout_s: float = 20.0,
        default_confidence: float = 0.9,
    ) -> None:
        self.language = language
        self.powershell_cmd = powershell_cmd
        self.timeout_s = timeout_s
        self.default_confidence = default_confidence

    def is_available(self) -> bool:
        return sys.platform == "win32" and shutil.which(self.powershell_cmd) is not None

    def recognize(self, png_bytes: bytes) -> OcrResult:
        if not png_bytes:
            return OcrResult(lines=(), engine=self.name)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp.write(png_bytes)
                tmp_path = Path(tmp.name)
            env = os.environ.copy()
            env["MIMICHOST_OCR_IMAGE_PATH"] = str(tmp_path)
            if self.language:
                env["MIMICHOST_OCR_LANG"] = self.language
            else:
                env.pop("MIMICHOST_OCR_LANG", None)
            proc = subprocess.run(
                [
                    self.powershell_cmd,
                    "-NoProfile",
                    "-NonInteractive",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-Command",
                    _WINDOWS_OCR_SCRIPT,
                ],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_s,
                shell=False,
                check=False,
            )
            if proc.returncode != 0:
                detail = proc.stderr.strip() or f"exit code {proc.returncode}"
                raise RuntimeError(f"Windows.Media.Ocr failed: {detail}")
            return _parse_windows_ocr_json(
                proc.stdout, default_confidence=self.default_confidence
            )
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)


def create_default_ocr_engine() -> OcrEngine | None:
    """Return the first available local OCR engine, or ``None`` if unavailable."""
    candidates: list[OcrEngine] = []
    if sys.platform == "win32":
        candidates.append(WindowsOcrEngine())
    candidates.append(TesseractOcrEngine())
    for engine in candidates:
        if engine.is_available():
            return engine
    return None


# --------------------------------------------------------------------------- #
# Configurable vision model endpoint
# --------------------------------------------------------------------------- #


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object from raw text or a markdown-fenced code block."""
    stripped = text.strip()
    decoder = json.JSONDecoder()
    if stripped.startswith("{"):
        try:
            parsed, _ = decoder.raw_decode(stripped)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    for match in _FENCED_JSON_RE.finditer(stripped):
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    idx = stripped.find("{")
    while idx != -1:
        try:
            parsed, _ = decoder.raw_decode(stripped, idx)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        idx = stripped.find("{", idx + 1)
    raise ValueError("vision response did not contain a JSON object")


@dataclass(frozen=True, slots=True)
class VisionEndpointConfig:
    """Connection settings for an OpenAI-compatible multimodal endpoint."""

    url: str
    model: str = "gpt-4o-mini"
    api_key: str | None = field(default=None, repr=False)
    timeout_s: float = 30.0
    max_tokens: int = 512
    extra_headers: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        parsed = urlparse(self.url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(
                f"vision endpoint url must use http or https with a host: {self.url!r}"
            )
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")


@dataclass(frozen=True, slots=True)
class VisionTargetMatch:
    label: str
    bbox: BoundingBox
    confidence: float = 0.8


@dataclass(frozen=True, slots=True)
class VisionStateFinding:
    kind: Literal["dialog", "error_banner", "loading"]
    label: str
    confidence: float = 0.8
    bbox: BoundingBox | None = None


@dataclass(frozen=True, slots=True)
class VisionStateObservation:
    summary: str = ""
    findings: tuple[VisionStateFinding, ...] = ()


def _default_json_transport(
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    timeout_s: float,
) -> dict[str, Any]:
    encoded = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=encoded, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("vision endpoint returned a non-object JSON payload")
    return parsed


def _parse_optional_bbox(
    data: dict[str, Any],
    *,
    image_width: int,
    image_height: int,
    normalized: bool = False,
) -> BoundingBox | None:
    if not all(k in data for k in ("left", "top", "width", "height")):
        return None
    raw_vals = (data["left"], data["top"], data["width"], data["height"])
    if any(isinstance(v, bool) for v in raw_vals):
        return None
    try:
        left_f, top_f, width_f, height_f = (float(v) for v in raw_vals)
    except (TypeError, ValueError):
        return None
    if normalized:
        left_f *= image_width
        top_f *= image_height
        width_f *= image_width
        height_f *= image_height
    if not all(math.isfinite(v) for v in (left_f, top_f, width_f, height_f)):
        return None
    if width_f <= 0 or height_f <= 0:
        return None
    return BoundingBox(
        left=max(0, round(left_f)),
        top=max(0, round(top_f)),
        width=max(1, round(width_f)),
        height=max(1, round(height_f)),
    )


def _extract_message_content(response: dict[str, Any]) -> str:
    choices = response.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message")
            if isinstance(message, dict):
                content = message.get("content", "")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    parts = [
                        str(item.get("text", ""))
                        for item in content
                        if isinstance(item, dict) and "text" in item
                    ]
                    return "\n".join(parts)
    if isinstance(response.get("content"), str):
        return str(response["content"])
    return json.dumps(response)


class VisionEndpointClient:
    """Client for resolving visual UI targets and screen states via an endpoint."""

    def __init__(
        self,
        config: VisionEndpointConfig,
        *,
        transport: VisionTransport | None = None,
    ) -> None:
        self.config = config
        self._transport = transport or _default_json_transport

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            **self.config.extra_headers,
        }
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _complete(self, prompt: str, png_bytes: bytes) -> dict[str, Any]:
        b64 = base64.b64encode(png_bytes).decode("ascii")
        payload: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ],
                }
            ],
        }
        response = self._transport(
            self.config.url, self._headers(), payload, self.config.timeout_s
        )
        content = _extract_message_content(response)
        return extract_json_object(content)

    def locate(
        self,
        png_bytes: bytes,
        description: str,
        *,
        image_width: int,
        image_height: int,
    ) -> VisionTargetMatch | None:
        """Ask the vision model for the bounding box matching ``description``."""
        if not png_bytes or not description.strip():
            return None
        prompt = (
            f"Locate the UI element matching: {description!r} in this "
            f"{image_width}x{image_height} screenshot. Respond with JSON only: "
            '{"found": bool, "label": str, "left": int, "top": int, '
            '"width": int, "height": int, "normalized": false, "confidence": float}. '
            "Set normalized to true only if coordinates are in [0, 1]. "
            'If absent, return {"found": false}.'
        )
        data = self._complete(prompt, png_bytes)
        if not _as_bool(data.get("found", False)):
            return None
        bbox = _parse_optional_bbox(
            data,
            image_width=image_width,
            image_height=image_height,
            normalized=_as_bool(data.get("normalized", False)),
        )
        if bbox is None:
            return None
        conf_raw = data.get("confidence", 0.8)
        try:
            confidence = max(0.0, min(1.0, float(conf_raw)))
        except (TypeError, ValueError):
            confidence = 0.8
        return VisionTargetMatch(
            label=str(data.get("label") or description),
            bbox=bbox,
            confidence=confidence,
        )

    def inspect_state(
        self,
        png_bytes: bytes,
        *,
        image_width: int = 1920,
        image_height: int = 1080,
        context: str = "",
    ) -> VisionStateObservation:
        """Classify unexpected dialogs, error banners, and loading spinners."""
        if not png_bytes:
            return VisionStateObservation()
        ctx_line = f" Context: {context}." if context.strip() else ""
        prompt = (
            "Inspect this desktop screenshot for unexpected modal dialogs, "
            "error banners, or loading spinners/busy indicators."
            f"{ctx_line} Respond with JSON only: "
            '{"summary": str, "findings": ['
            '{"kind": "dialog"|"error_banner"|"loading", "label": str, '
            '"confidence": float, "left": int, "top": int, "width": int, '
            '"height": int, "normalized": false}]}.'
        )
        data = self._complete(prompt, png_bytes)
        findings: list[VisionStateFinding] = []
        raw_findings = data.get("findings", [])
        if isinstance(raw_findings, list):
            for item in raw_findings:
                if not isinstance(item, dict):
                    continue
                kind = str(item.get("kind", ""))
                if kind not in ("dialog", "error_banner", "loading"):
                    continue
                conf_raw = item.get("confidence", 0.8)
                try:
                    confidence = max(0.0, min(1.0, float(conf_raw)))
                except (TypeError, ValueError):
                    confidence = 0.8
                bbox = _parse_optional_bbox(
                    item,
                    image_width=image_width,
                    image_height=image_height,
                    normalized=_as_bool(item.get("normalized", False)),
                )
                findings.append(
                    VisionStateFinding(
                        kind=kind,  # type: ignore[arg-type]
                        label=str(item.get("label") or kind),
                        confidence=confidence,
                        bbox=bbox,
                    )
                )
        return VisionStateObservation(
            summary=str(data.get("summary", "")),
            findings=tuple(findings),
        )
