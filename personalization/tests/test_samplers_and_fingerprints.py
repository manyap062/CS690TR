import numpy as np

from personalization.samplers import extract_support_for_K, budget_axis_label
from personalization.runners import method_config_fingerprint
from personalization.config import build_cfg


def fake_cache():
    y = np.array([0, 0, 0, 1, 1, 1])
    X = np.arange(6 * 2, dtype=float).reshape(6, 2)
    return {
        "sub_classes": [0, 1],
        "pool_local_map": {0: np.array([0, 1, 2]), 1: np.array([3, 4, 5])},
        "pool_X_z": X,
        "pool_X_l2": X,
        "pool_y": y,
        "pool_global_idx": np.arange(10, 16),
    }


def test_total_mode_extracts_exact_prefix(tmp_path):
    cfg = build_cfg("random_total", data_root=str(tmp_path / "data"), output_root=str(tmp_path), create_dirs=False)
    idx, _, _, y = extract_support_for_K(fake_cache(), 3, cfg)
    assert idx.tolist() == [10, 11, 12]
    assert len(y) == 3
    assert budget_axis_label(cfg) == "K total support windows"


def test_per_class_mode_extracts_k_per_class(tmp_path):
    cfg = build_cfg("main_contiguous_perclass", data_root=str(tmp_path / "data"), output_root=str(tmp_path), create_dirs=False)
    idx, _, _, y = extract_support_for_K(fake_cache(), 2, cfg)
    assert idx.tolist() == [10, 11, 13, 14]
    assert y.tolist() == [0, 0, 1, 1]


def test_method_fingerprints_include_kept_methods(tmp_path):
    cfg = build_cfg(data_root=str(tmp_path / "data"), output_root=str(tmp_path), create_dirs=False)
    for method in ["B0", "M2", "M3", "M4", "M5", "M6"]:
        fp = method_config_fingerprint(method, cfg)
        assert isinstance(fp, dict)
    assert "M2_LAMBDAS" in method_config_fingerprint("M2", cfg)
    assert "M5_K_NEIGHBORS" in method_config_fingerprint("M5", cfg)
