"""Smoke tests: the OpenUltron base imports, wakes and reads keys without mic,
network or a real API key."""

from __future__ import annotations

import importlib

import pytest


@pytest.mark.parametrize("module", ["ultron", "ultron.launcher", "ultron.ultron_desktop"])
def test_imports(module):
    assert importlib.import_module(module) is not None


@pytest.mark.parametrize("heard", ["hey ultron, what time is it", "ultrón", "Ultron"])
def test_wake_any_detects(heard):
    from ultron.ultron_desktop import _WAKE_ANY

    assert _WAKE_ANY.search(heard)


@pytest.mark.parametrize("heard", ["turn on the light", ""])
def test_wake_any_ignores(heard):
    from ultron.ultron_desktop import _WAKE_ANY

    assert not _WAKE_ANY.search(heard)


def test_providers_include_nvidia():
    from ultron import first_run

    assert "nvidia" in first_run.providers()


def test_read_keys_reads_fake_file(tmp_path):
    from ultron import first_run

    f = tmp_path / "cloud-keys.env"
    f.write_text(
        '# comment\nNVIDIA_API_KEY="fake-key-123"\nOTHER=abc\n\nbroken line\n',
        encoding="utf-8",
    )
    assert first_run.read_keys(f) == {"NVIDIA_API_KEY": "fake-key-123", "OTHER": "abc"}


def test_read_keys_missing_file(tmp_path):
    from ultron import first_run

    assert first_run.read_keys(tmp_path / "nope.env") == {}
