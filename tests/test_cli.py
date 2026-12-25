"""CLI validation tests."""

from __future__ import annotations

import pytest
import typer

from mimichost.cli import _load_persona


def test_load_persona_rejects_unknown_id() -> None:
    with pytest.raises(typer.BadParameter, match="unknown persona"):
        _load_persona("DOES-NOT-EXIST", 20260101)
