
import os, gzip, pickle
from pathlib import Path

def save_pickle(obj, path, compress=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        if compress:
            with gzip.open(tmp, "wb") as f:
                pickle.dump(obj, f, protocol=4)
        else:
            with open(tmp, "wb") as f:
                pickle.dump(obj, f, protocol=4)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

def load_pickle(path):
    if str(path).endswith(".gz"):
        with gzip.open(path, "rb") as f:
            return pickle.load(f)
    with open(path, "rb") as f:
        return pickle.load(f)

_pkl_save = save_pickle
_pkl_load = load_pickle

def get_dir_size(path):
    total = 0
    if not path or not os.path.exists(path):
        return 0
    for root, _, files in os.walk(path):
        for name in files:
            fp = os.path.join(root, name)
            try: total += os.path.getsize(fp)
            except OSError: pass
    return total

def _format_bytes(n):
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024

def print_dir_size(path, label=None):
    size = get_dir_size(path)
    print(f"{label or path:<28} {_format_bytes(size):>10}  {path}")
    return size

def report_experiment_disk_usage(cfg):
    print("--- EXPERIMENT DISK USAGE ---")
    keys = ["OUTPUT_DIR", "CACHE_DIR", "B0_CACHE_DIR", "RAW_DIR", "FIG_DIR", "TABLE_DIR"]
    out = {}
    for k in keys:
        path = cfg.get(k)
        if path:
            out[k] = print_dir_size(path, k)
    print("[NOTE] Cache files may be large because each (pid, seed) cache stores LOSO training arrays.")
    return out
