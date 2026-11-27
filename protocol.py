"""Shared benchmark inventory, study settings and result storage."""
from contextlib import contextmanager
import csv
from hashlib import sha256
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BENCHMARKS = ROOT / "Benchmarks"
ORDERS = (5, 10, 20, 30, 50, 70, 80, 100)
TRAINING_POOL_HASH = "5d3560be9ef58b51e1e485b19985b2e2ad5aa7f47b5a95f15f14528cc386f5b5"


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def benchmark_files(pool, stems=None):
    manifest = json.loads((BENCHMARKS / "manifest.json").read_text(encoding="utf-8"))
    expected = sorted(key for key in manifest if key.startswith(pool + "/"))
    count = 60 if pool == "pdp_200" else 30
    if len(expected) != count:
        raise ValueError(f"Incomplete {pool} manifest")
    files = [BENCHMARKS / key for key in expected]
    if stems:
        wanted = {s.lower() for s in stems}
        files = [p for p in files if p.stem.lower() in wanted]
        missing = wanted - {p.stem.lower() for p in files}
        if missing:
            raise ValueError(f"Unknown {pool} instances: {', '.join(sorted(missing))}")
    for path in files:
        if file_hash(path) != manifest[f"{pool}/{path.name}"]:
            raise ValueError(f"Benchmark checksum mismatch for {pool}/{path.name}")
    return files


def search_settings(blocks=7, iters=200):
    return dict(epochs=blocks, iter_times=iters, max_no_improve_iter=7,
                tolerance_rate=0.05, sa_T0=2.0, sa_Tmin=0.1, num_rate_bins=10,
                num_temp_bins=10, temp_low=0.1, temp_high=2.0,
                debug_order_check=True, verbose=False)


def configure_cpu():
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def code_digest():
    """Hash the algorithm and entry points, independently of their installation path."""
    hasher = sha256()
    paths = list(ROOT.glob("*.py"))
    for name in ("ALNS", "DR", "Ins", "exact"):
        paths.extend((ROOT / name).rglob("*.py"))
    for path in sorted(paths, key=lambda p: p.relative_to(ROOT).as_posix()):
        hasher.update(path.relative_to(ROOT).as_posix().encode() + b"\0" + path.read_bytes())
    return hasher.hexdigest()


@contextmanager
def run_directory(path, settings):
    """Lock a run, verify its specification, and release the lock on exit."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            if lock.tell() == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = path / "settings.json"
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8")) != settings:
                raise ValueError("Existing run uses different settings. Select another output directory.")
        elif any(p.name != ".lock" for p in path.iterdir()):
            raise ValueError("Select an empty output directory for this run.")
        else:
            write_json(manifest, settings)
        yield


def previous_result(path):
    if path.is_file():
        record = json.loads(path.read_text(encoding="utf-8"))
        trace_hash = record.get("trajectory_sha256")
        trace = path.with_suffix(".csv")
        if trace_hash is None or (trace.is_file() and file_hash(trace) == trace_hash):
            return record
    return None


def save_result(path, result, rows):
    if rows:
        trajectory = path.with_suffix(".csv")
        write_csv(trajectory, rows)
        result["trajectory_sha256"] = file_hash(trajectory)
    write_json(path, result)
