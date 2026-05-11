import pytest
from pathlib import Path

from personalization.config import build_cfg, EXPERIMENT_PRESETS, KEPT_METHODS, METHOD_DESCRIPTIVE_NAMES
from personalization.methods import METHOD_REGISTRY


def test_presets_and_kept_methods(tmp_path):
    expected = {"main_contiguous_perclass", "random_total", "natural_total"}
    assert set(EXPERIMENT_PRESETS) == expected
    for preset in sorted(expected):
        cfg = build_cfg(experiment_preset=preset, data_root=str(tmp_path / "data"),
                        output_root=str(tmp_path), create_dirs=False)
        assert cfg["K_MAX_SUPPORT"] == max(cfg["K_VALUES"])
        assert set(cfg["CPU_METHODS"]) == set(KEPT_METHODS)
        if preset == "main_contiguous_perclass":
            assert cfg["SAMPLING_MODE"] == "contiguous"
            assert cfg["K_MODE"] == "per_class"
        elif preset == "random_total":
            assert cfg["SAMPLING_MODE"] == "random"
            assert cfg["K_MODE"] == "total"
        elif preset == "natural_total":
            assert cfg["SAMPLING_MODE"] == "natural"
            assert cfg["K_MODE"] == "total"


def test_method_registry_only_exposes_kept_methods():
    assert set(METHOD_REGISTRY) == set(KEPT_METHODS)


def test_k_zero_rejected(tmp_path):
    with pytest.raises(ValueError):
        build_cfg(data_root=str(tmp_path / "data"), output_root=str(tmp_path),
                  overrides={"K_VALUES": [0, 1], "K_MAX_SUPPORT": 1}, create_dirs=False)


def test_method_descriptive_names_cover_kept_methods():
    assert set(METHOD_DESCRIPTIVE_NAMES) == set(KEPT_METHODS)
    for method, name in METHOD_DESCRIPTIVE_NAMES.items():
        assert method in KEPT_METHODS
        assert isinstance(name, str) and name
