"""Provider auto-selection, especially the DirectML exclusion (issue #2)."""
from __future__ import annotations

import warnings

import pytest

from demucs_onnx import providers as prov


@pytest.fixture
def host(monkeypatch):
    """Fake the OS, CPU arch and the EPs onnxruntime reports."""

    def _set(system: str, machine: str, available: list[str]) -> None:
        monkeypatch.setattr(prov.platform, "system", lambda: system)
        monkeypatch.setattr(prov.platform, "machine", lambda: machine)
        monkeypatch.setattr(prov, "_available_providers", lambda: tuple(available))
        monkeypatch.setattr(prov, "in_browser", lambda: False)
        monkeypatch.setattr(prov, "_WARNED_DML", False)
        monkeypatch.setattr(prov, "_WARNED_NO_GPU", False)

    return _set


def test_windows_prefers_cuda_over_dml(host):
    host("Windows", "AMD64", ["DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert prov.auto_select_providers() == ["CUDAExecutionProvider", "CPUExecutionProvider"]


def test_windows_dml_only_falls_back_to_cpu_and_warns_once(host):
    host("Windows", "AMD64", ["DmlExecutionProvider", "CPUExecutionProvider"])
    with pytest.warns(RuntimeWarning, match="DirectML"):
        assert prov.auto_select_providers() == ["CPUExecutionProvider"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert prov.resolve_providers("auto") == ["CPUExecutionProvider"]


def test_windows_cpu_only_is_silent(host):
    host("Windows", "AMD64", ["CPUExecutionProvider"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert prov.auto_select_providers() == ["CPUExecutionProvider"]


@pytest.mark.parametrize("spec", ["dml", "DmlExecutionProvider", ["dml", "cpu"]])
def test_forcing_dml_still_works_but_warns(host, spec):
    host("Windows", "AMD64", ["DmlExecutionProvider", "CPUExecutionProvider"])
    with pytest.warns(RuntimeWarning, match="issues/2"):
        result = prov.resolve_providers(spec)
    assert result[0] == "DmlExecutionProvider"


def test_other_platforms_unchanged(host):
    host("Darwin", "arm64", ["CoreMLExecutionProvider", "CPUExecutionProvider"])
    assert prov.auto_select_providers() == ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    host("Linux", "x86_64", ["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert prov.auto_select_providers() == ["CUDAExecutionProvider", "CPUExecutionProvider"]


def test_aliases_and_dedupe(host):
    host("Linux", "x86_64", ["CPUExecutionProvider"])
    assert prov.resolve_providers("cuda") == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert prov.resolve_providers(["cuda", "cpu"]) == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert prov.resolve_providers("CUDAExecutionProvider") == ["CUDAExecutionProvider"]
