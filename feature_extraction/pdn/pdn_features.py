#!/usr/bin/env python3
"""PDN feature extraction and M1 masking from DEF SPECIALNETS.

Subcommands:
  extract  — rasterize M1 FOLLOWPIN / M6|M8|TM2 STRIPE
  mask     — mask upper STRIPE features with M1 FOLLOWPIN

Examples:
  python pdn_features.py extract --feature m1 --src ./data/DEF_extracted/DEF
  python pdn_features.py mask --feature m6 --stripe-dir ... --m1-dir ...
"""

from __future__ import annotations

import argparse
import bisect
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

POINT_RE = re.compile(r"\(\s*([*\d]+)\s+([*\d]+)(?:\s+\d+)?\s*\)")
M1_FOLLOWPIN = re.compile(r"\b(ROUTED|NEW)\s+M1\b.*\bSHAPE\s+FOLLOWPIN\b")


# ---------------------------------------------------------------------------
# Extraction configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FeatureSpec:
    key: str
    def_layer: str
    shape: str
    feature_name: str
    default_dst: Path
    description: str
    strip_design_suffix: bool = False
    default_width: int = 200
    allow_zero_width: bool = False
    allow_single_point: bool = False


FEATURE_SPECS: dict[str, FeatureSpec] = {
    "m1": FeatureSpec(
        key="m1",
        def_layer="M1",
        shape="FOLLOWPIN",
        feature_name="M1_followpin",
        default_dst=Path("./data/m1_features_decompressed"),
        description="M1 FOLLOWPIN rail density",
        allow_zero_width=True,
        allow_single_point=True,
    ),
    "m6": FeatureSpec(
        key="m6",
        def_layer="M6",
        shape="STRIPE",
        feature_name="M6_stripe",
        default_dst=Path("./data/m6_features_decompressed"),
        description="M6 STRIPE rail density",
        strip_design_suffix=True,
    ),
    "m8": FeatureSpec(
        key="m8",
        def_layer="M8",
        shape="STRIPE",
        feature_name="M8_stripe",
        default_dst=Path("./data/m8_features_decompressed"),
        description="M8 STRIPE rail density",
    ),
    "tm2": FeatureSpec(
        key="tm2",
        def_layer="M7",
        shape="STRIPE",
        feature_name="TM2_stripe",
        default_dst=Path("./data/tm2_features_decompressed"),
        description="TM2 (M7 STRIPE) rail density for N14",
        strip_design_suffix=True,
    ),
}


# ---------------------------------------------------------------------------
# DEF parsing and rasterization
# ---------------------------------------------------------------------------

def followpin_re(layer: str) -> re.Pattern[str]:
    return re.compile(rf"\b(ROUTED|NEW)\s+{re.escape(layer)}\b.*\bSHAPE\s+FOLLOWPIN\b")


def stripe_re(layer: str) -> re.Pattern[str]:
    return re.compile(rf"\b(ROUTED|NEW)\s+{re.escape(layer)}\b.*\bSHAPE\s+STRIPE\b")


def route_pattern(spec: FeatureSpec) -> re.Pattern[str]:
    if spec.shape == "FOLLOWPIN":
        return followpin_re(spec.def_layer) if spec.def_layer != "M1" else M1_FOLLOWPIN
    return stripe_re(spec.def_layer)


def design_name(def_path: Path) -> str:
    stem = def_path.stem
    for suffix in ("_detailedroute", "_place"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def output_stem(def_path: Path, spec: FeatureSpec) -> str:
    return design_name(def_path) if spec.strip_design_suffix else def_path.stem


def my_range(start, end):
    if start == end:
        return [start]
    return range(start, end)


def parse_gcell_grid(lines):
    gcell_size = [-1, -1]
    gcell_x, gcell_y = [], []
    gcellx, gcelly = [], []
    read_gcell = False

    for line in lines:
        s = line.strip()
        if s.startswith("GCELLGRID"):
            read_gcell = True
        elif s.startswith("VIAS"):
            read_gcell = False
            if len(gcellx) <= 2:
                raise ValueError("failed to parse GCELLGRID")
            if int(gcellx[0][0]) < int(gcellx[-1][0]):
                gcellx.reverse()
                gcelly.reverse()

            top = gcelly.pop()
            for _ in range(top[1] - 1):
                gcell_y.append(top[0] + (_ + 1) * top[2])
            for _ in range(len(gcelly)):
                top = gcelly.pop()
                for _ in range(top[1]):
                    gcell_y.append(gcell_y[-1] + top[2])
            gcell_y = np.array(gcell_y)

            top = gcellx.pop()
            for _ in range(top[1] - 1):
                gcell_x.append(top[0] + (_ + 1) * top[2])
            for _ in range(len(gcellx)):
                top = gcellx.pop()
                for _ in range(top[1]):
                    gcell_x.append(gcell_x[-1] + top[2])
            gcell_x = np.array(gcell_x)
            break

        if not read_gcell or not s.startswith("GCELLGRID"):
            continue
        parts = line.split()
        if len(parts) != 8:
            continue
        gcell = [int(parts[2]), int(parts[4]), int(parts[6])]
        if "Y" in line:
            gcell_size[1] += int(parts[4])
            gcelly.append(gcell)
        elif "X" in line:
            gcell_size[0] += int(parts[4])
            gcellx.append(gcell)

    if gcell_size[0] <= 0 or gcell_size[1] <= 0:
        raise ValueError("no valid GCELLGRID found")
    return gcell_size, gcell_x, gcell_y


def parse_route_points(line: str, spec: FeatureSpec):
    if spec.shape == "FOLLOWPIN":
        width_m = re.search(r"\b(?:M\d+|TM\d+)\s+(\d+)\b", line)
    else:
        width_m = re.search(rf"\b{re.escape(spec.def_layer)}\s+(\d+)\b", line)

    width = int(width_m.group(1)) if width_m else spec.default_width
    if width <= 0:
        if spec.allow_zero_width:
            width = spec.default_width
        else:
            return width, []

    points = []
    for xs, ys in POINT_RE.findall(line):
        x = None if xs == "*" else int(xs)
        y = None if ys == "*" else int(ys)
        if x is None and y is None:
            continue
        if points:
            px, py = points[-1]
            if x is None:
                x = px
            if y is None:
                y = py
        else:
            if x is None or y is None:
                continue
        points.append((x, y))
    return width, points


def add_overlap(density, gcell_x, gcell_y, x_left, y_lower, x_right, y_upper, weight=1.0):
    if x_left > x_right:
        x_left, x_right = x_right, x_left
    if y_lower > y_upper:
        y_lower, y_upper = y_upper, y_lower

    gcell_left = bisect.bisect_left(gcell_x, x_left)
    gcell_lower = bisect.bisect_left(gcell_y, y_lower)
    gcell_right = bisect.bisect_left(gcell_x, x_right)
    gcell_upper = bisect.bisect_left(gcell_y, y_upper)

    for idx, val in enumerate([gcell_left, gcell_lower, gcell_right, gcell_upper]):
        if val == len(gcell_x if idx in (0, 2) else gcell_y):
            if idx == 0:
                gcell_left -= 1
            elif idx == 1:
                gcell_lower -= 1
            elif idx == 2:
                gcell_right -= 1
            else:
                gcell_upper -= 1

    if x_left == gcell_x[gcell_left - 1]:
        gcell_left = gcell_right
    if y_lower == gcell_y[gcell_lower - 1]:
        gcell_lower = gcell_upper

    for j in my_range(gcell_left, gcell_right):
        for k in my_range(gcell_lower, gcell_upper):
            left = -10 if j == 0 else gcell_x[j - 1]
            lower = -10 if k == 0 else gcell_y[k - 1]
            right = gcell_x[j]
            upper = gcell_y[k]
            cell_area = (right - left) * (upper - lower)
            if cell_area <= 0:
                continue
            overlap = (
                (min(right, x_right) - max(left, x_left))
                * (min(upper, y_upper) - max(lower, y_lower))
            ) / cell_area
            density[j, k] += overlap * weight
    return density


def add_segment(density, gcell_x, gcell_y, x1, y1, x2, y2, width):
    half = width / 2.0
    if abs(x2 - x1) >= abs(y2 - y1):
        return add_overlap(
            density, gcell_x, gcell_y,
            min(x1, x2) - half, y1 - half,
            max(x1, x2) + half, y1 + half,
            weight=width,
        )
    return add_overlap(
        density, gcell_x, gcell_y,
        x1 - half, min(y1, y2) - half,
        x1 + half, max(y1, y2) + half,
        weight=width,
    )


def rasterize_pdn(lines, gcell_size, gcell_x, gcell_y, spec: FeatureSpec):
    density = np.zeros(gcell_size, dtype=np.float64)
    in_special = False
    pattern = route_pattern(spec)

    for line in lines:
        s = line.strip()
        if s.startswith("SPECIALNETS "):
            in_special = True
            continue
        if s == "END SPECIALNETS":
            break
        if not in_special or not pattern.search(line):
            continue

        width, points = parse_route_points(line, spec)
        if not points:
            continue

        if spec.shape == "STRIPE":
            if width <= 0 or len(points) < 2:
                continue
            for i in range(len(points) - 1):
                x1, y1 = points[i]
                x2, y2 = points[i + 1]
                add_segment(density, gcell_x, gcell_y, x1, y1, x2, y2, width)
            continue

        if len(points) == 1:
            if spec.allow_single_point:
                x, y = points[0]
                half = width / 2.0
                add_overlap(
                    density, gcell_x, gcell_y,
                    x - half, y - half, x + half, y + half,
                    weight=width,
                )
            continue

        for i in range(len(points) - 1):
            x1, y1 = points[i]
            x2, y2 = points[i + 1]
            add_segment(density, gcell_x, gcell_y, x1, y1, x2, y2, width)

    return density


def rasterize_followpin(lines, gcell_size, gcell_x, gcell_y, layer: str = "M1"):
    spec = FEATURE_SPECS["m1"] if layer == "M1" else FeatureSpec(
        key=f"followpin_{layer}",
        def_layer=layer,
        shape="FOLLOWPIN",
        feature_name=f"{layer}_followpin",
        default_dst=Path("."),
        description=f"{layer} FOLLOWPIN",
        allow_zero_width=True,
        allow_single_point=True,
    )
    return rasterize_pdn(lines, gcell_size, gcell_x, gcell_y, spec)


def rasterize_m1_followpin(lines, gcell_size, gcell_x, gcell_y):
    return rasterize_pdn(lines, gcell_size, gcell_x, gcell_y, FEATURE_SPECS["m1"])


def rasterize_m6_stripe(lines, gcell_size, gcell_x, gcell_y):
    return rasterize_pdn(lines, gcell_size, gcell_x, gcell_y, FEATURE_SPECS["m6"])


def rasterize_m8_stripe(lines, gcell_size, gcell_x, gcell_y):
    return rasterize_pdn(lines, gcell_size, gcell_x, gcell_y, FEATURE_SPECS["m8"])


def rasterize_tm2_stripe(lines, gcell_size, gcell_x, gcell_y):
    return rasterize_pdn(lines, gcell_size, gcell_x, gcell_y, FEATURE_SPECS["tm2"])


def save_feature(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.save(f, data)


def load_feature(path: Path) -> np.ndarray:
    arr = np.load(path, allow_pickle=False)
    return np.squeeze(arr).astype(np.float32)


def extract_from_def(
    def_path: Path,
    out_root: Path,
    spec: FeatureSpec,
    feature_name: str | None = None,
) -> Path:
    lines = def_path.read_text(encoding="utf-8", errors="replace").splitlines()
    gcell_size, gcell_x, gcell_y = parse_gcell_grid(lines)
    density = rasterize_pdn(lines, gcell_size, gcell_x, gcell_y, spec)

    name = feature_name or spec.feature_name
    out_path = out_root / name / output_stem(def_path, spec)
    save_feature(out_path, density)
    return out_path


def extract_m1_from_def(def_path: Path, out_root: Path, feature_name: str = "M1_followpin") -> Path:
    return extract_from_def(def_path, out_root, FEATURE_SPECS["m1"], feature_name)


def extract_m6_stripe_from_def(def_path: Path, out_root: Path, feature_name: str = "M6_stripe") -> Path:
    return extract_from_def(def_path, out_root, FEATURE_SPECS["m6"], feature_name)


def extract_m8_stripe_from_def(def_path: Path, out_root: Path, feature_name: str = "M8_stripe") -> Path:
    return extract_from_def(def_path, out_root, FEATURE_SPECS["m8"], feature_name)


def extract_tm2_stripe_from_def(
    def_path: Path, out_root: Path, feature_name: str = "TM2_stripe"
) -> Path:
    return extract_from_def(def_path, out_root, FEATURE_SPECS["tm2"], feature_name)


def collect_def_files(src: Path, pattern: str) -> list[Path]:
    if src.is_file():
        return [src]
    files = sorted(src.glob(pattern))
    if not files:
        files = sorted(src.rglob(pattern))
    return files


def _extract_worker(args):
    def_path, out_root, spec_key, feature_name = args
    spec = FEATURE_SPECS[spec_key]
    try:
        out = extract_from_def(Path(def_path), Path(out_root), spec, feature_name)
        return def_path, "ok", out.name
    except Exception as exc:
        return def_path, f"fail: {exc}", ""


def run_extract_batch(
    spec: FeatureSpec,
    src: Path,
    dst: Path,
    feature_name: str,
    jobs: int,
    limit: int,
    pattern: str = "*.def",
):
    def_files = collect_def_files(src, pattern)
    if limit:
        def_files = def_files[:limit]

    feature_dir = dst / feature_name
    todo, skipped = [], 0
    for f in def_files:
        out_path = feature_dir / output_stem(f, spec)
        if out_path.exists():
            skipped += 1
            continue
        todo.append((str(f), str(dst), spec.key, feature_name))

    print(f"task: extract  feature: {spec.key} ({spec.description})")
    print(f"src: {src} pattern={pattern} ({len(def_files)} def files)")
    print(f"dst: {feature_dir}/<design>")
    print(f"todo: {len(todo)}, skipped: {skipped}, workers: {jobs}")

    if not todo:
        print("nothing to do.")
        return

    ok = fail = 0
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(_extract_worker, item) for item in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            path, status, _ = fut.result()
            if status == "ok":
                ok += 1
            else:
                fail += 1
                print(f"[FAIL] {path}: {status}")
            if i % 100 == 0 or i == len(todo):
                print(f"progress: {i}/{len(todo)} (ok={ok}, fail={fail})")

    print(f"done: ok={ok}, fail={fail}, skip={skipped}")


# ---------------------------------------------------------------------------
# M1 masking
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MaskSpec:
    key: str
    label: str
    stripe_feature_name: str
    default_stripe_dir: Path
    default_out_dir: Path
    rasterize_stripe: Callable
    extract_hint: str


MASK_SPECS: dict[str, MaskSpec] = {
    "m6": MaskSpec(
        key="m6",
        label="M6",
        stripe_feature_name="M6_stripe",
        default_stripe_dir=Path("./data/m6_features_decompressed/M6_stripe"),
        default_out_dir=Path("./data/m6_features_decompressed/M6_stripe_m1mask"),
        rasterize_stripe=rasterize_m6_stripe,
        extract_hint="pdn_features.py extract --feature m6",
    ),
    "m8": MaskSpec(
        key="m8",
        label="M8",
        stripe_feature_name="M8_stripe",
        default_stripe_dir=Path("./data/m8_features_decompressed/M8_stripe"),
        default_out_dir=Path("./data/m8_features_decompressed/M8_stripe_m1mask"),
        rasterize_stripe=rasterize_m8_stripe,
        extract_hint="pdn_features.py extract --feature m8",
    ),
    "tm2": MaskSpec(
        key="tm2",
        label="TM2",
        stripe_feature_name="TM2_stripe",
        default_stripe_dir=Path("./data/tm2_features_decompressed/TM2_stripe"),
        default_out_dir=Path("./data/tm2_features_decompressed/TM2_stripe_m1mask"),
        rasterize_stripe=rasterize_tm2_stripe,
        extract_hint="pdn_features.py extract --feature tm2",
    ),
}


def mask_by_m1(upper: np.ndarray, m1: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    upper = np.asarray(upper, dtype=np.float32)
    m1 = np.asarray(m1, dtype=np.float32)
    if upper.shape != m1.shape:
        raise ValueError(f"shape mismatch: upper={upper.shape} m1={m1.shape}")
    mask = m1 > threshold
    return (upper * mask).astype(np.float32)


def mask_m6_by_m1(m6: np.ndarray, m1: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    return mask_by_m1(m6, m1, threshold)


def mask_m8_by_m1(m8: np.ndarray, m1: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    return mask_by_m1(m8, m1, threshold)


def mask_tm2_by_m1(tm2: np.ndarray, m1: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    return mask_by_m1(tm2, m1, threshold)


def _coverage_stats(upper: np.ndarray, masked: np.ndarray, spec: MaskSpec) -> dict:
    upper_cov = float((upper > 0).mean())
    cross_cov = float((masked > 0).mean())
    cov_keys = {"m6": "m6_cov", "m8": "m8_cov", "tm2": "tm2_cov"}
    return {
        cov_keys[spec.key]: upper_cov,
        "cross_cov": cross_cov,
        "retain_frac": cross_cov / upper_cov if upper_cov > 0 else 0.0,
    }


def mask_from_files(
    stripe_path: Path,
    m1_path: Path,
    out_path: Path,
    threshold: float,
    spec: MaskSpec,
) -> dict:
    upper = load_feature(stripe_path)
    m1 = load_feature(m1_path)
    masked = mask_by_m1(upper, m1, threshold)
    save_feature(out_path, masked)
    return _coverage_stats(upper, masked, spec)


def mask_from_def(
    def_path: Path,
    out_path: Path,
    threshold: float,
    spec: MaskSpec,
) -> dict:
    lines = def_path.read_text(encoding="utf-8", errors="replace").splitlines()
    gcell_size, gcell_x, gcell_y = parse_gcell_grid(lines)
    upper = spec.rasterize_stripe(lines, gcell_size, gcell_x, gcell_y).astype(np.float32)
    m1 = rasterize_m1_followpin(lines, gcell_size, gcell_x, gcell_y).astype(np.float32)
    masked = mask_by_m1(upper, m1, threshold)
    save_feature(out_path, masked)
    return _coverage_stats(upper, masked, spec)


def feature_key(path: Path) -> str:
    return path.stem if path.suffix == ".npy" else path.name


def collect_stems(stripe_dir: Path, m1_dir: Path | None, def_dir: Path | None) -> list[str]:
    if def_dir is not None:
        return sorted(p.stem for p in def_dir.glob("*.def"))
    stripe_files = sorted(stripe_dir.iterdir()) if stripe_dir.is_dir() else []
    stems = [feature_key(p) for p in stripe_files if p.is_file()]
    if m1_dir is not None and m1_dir.is_dir():
        m1_stems = {feature_key(p) for p in m1_dir.iterdir() if p.is_file()}
        stems = [s for s in stems if s in m1_stems]
    return stems


def resolve_feature_path(p: Path) -> Path:
    if p.suffix == ".npy":
        return p
    npy = p.with_suffix(".npy")
    return npy if npy.exists() else p


def _mask_worker_files(args):
    stem, stripe_dir, m1_dir, out_dir, threshold, spec_key = args
    spec = MASK_SPECS[spec_key]
    stripe_path = stripe_dir / stem
    m1_path = m1_dir / stem
    out_path = out_dir / stem
    if not stripe_path.exists():
        return stem, f"missing_{spec.key}", {}
    if not m1_path.exists():
        return stem, "missing_m1", {}
    if out_path.exists():
        return stem, "skip", {}
    try:
        stats = mask_from_files(stripe_path, m1_path, out_path, threshold, spec)
        return stem, "ok", stats
    except Exception as exc:
        return stem, f"fail: {exc}", {}


def _mask_worker_def(args):
    def_path, out_dir, threshold, spec_key = args
    spec = MASK_SPECS[spec_key]
    stem = def_path.stem
    out_path = out_dir / stem
    if out_path.exists():
        return stem, "skip", {}
    try:
        stats = mask_from_def(def_path, out_path, threshold, spec)
        return stem, "ok", stats
    except Exception as exc:
        return stem, f"fail: {exc}", {}


def run_mask_batch(
    spec: MaskSpec,
    stripe_dir: Path,
    m1_dir: Path,
    out_dir: Path,
    from_def: Path | None,
    threshold: float,
    jobs: int,
    limit: int,
    designs: list[str] | None,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    if from_def is not None:
        def_files = sorted(from_def.glob("*.def"))
        if designs:
            want = set(designs)
            def_files = [p for p in def_files if p.stem in want]
        if limit:
            def_files = def_files[:limit]
        todo = [p for p in def_files if not (out_dir / p.stem).exists()]
        print(f"task: mask  mode: DEF  {from_def}")
        print(f"out: {out_dir}  todo: {len(todo)} / {len(def_files)}")
        worker = _mask_worker_def
        tasks = [(p, out_dir, threshold, spec.key) for p in todo]
    else:
        if not stripe_dir.is_dir():
            raise SystemExit(
                f"{spec.label} directory not found: {stripe_dir}\n"
                f"run `{spec.extract_hint}` first, or pass --from-def"
            )
        if not m1_dir.is_dir():
            raise SystemExit(f"M1 directory not found: {m1_dir}")

        stems = designs or collect_stems(stripe_dir, m1_dir, None)
        if limit:
            stems = stems[:limit]
        todo = []
        for stem in stems:
            stripe_p = resolve_feature_path(stripe_dir / stem)
            m1_p = resolve_feature_path(m1_dir / stem)
            out_p = out_dir / stem
            if out_p.exists() or out_p.with_suffix(".npy").exists():
                continue
            if stripe_p.exists() and m1_p.exists():
                todo.append((stem, stripe_dir, m1_dir, out_dir, threshold, spec.key))
        print("task: mask  mode: feature directories")
        print(f"{spec.label}: {stripe_dir}  M1: {m1_dir}")
        print(f"out: {out_dir}  todo: {len(todo)}")
        worker = _mask_worker_files
        tasks = todo

    if not tasks:
        print("nothing to do.")
        return

    ok = fail = skip = 0
    retain_fracs = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futs = [pool.submit(worker, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            stem, status, stats = fut.result()
            if status == "ok":
                ok += 1
                if stats:
                    retain_fracs.append(stats.get("retain_frac", 0))
            elif status == "skip":
                skip += 1
            else:
                fail += 1
                if not status.startswith("missing"):
                    print(f"[{status}] {stem}")
            if i % 500 == 0 or i == len(tasks):
                print(f"progress {i}/{len(tasks)} ok={ok} fail={fail} skip={skip}")

    if retain_fracs:
        print(
            f"done ok={ok} fail={fail} skip={skip} | "
            f"{spec.label} retain ratio mean={np.mean(retain_fracs)*100:.2f}% "
            f"median={np.median(retain_fracs)*100:.2f}%"
        )
    else:
        print(f"done ok={ok} fail={fail} skip={skip}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _add_extract_args(parser: argparse.ArgumentParser, feature_key: str | None = None) -> None:
    choices = sorted(FEATURE_SPECS)
    parser.add_argument(
        "--feature",
        choices=choices,
        default=feature_key,
        required=feature_key is None,
        help="m1=M1 FOLLOWPIN, m6/m8=STRIPE, tm2=M7 STRIPE (N14)",
    )
    parser.add_argument("--src", type=Path, default=Path("./data/DEF_extracted/DEF"))
    parser.add_argument("--dst", type=Path, default=None, help="output root (default depends on --feature)")
    parser.add_argument("--pattern", default="*.def", help="glob relative to --src")
    parser.add_argument("--feature-name", default=None, help="feature subdirectory name")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="process only first N designs (0 = all)")


def _add_mask_args(parser: argparse.ArgumentParser, feature_key: str | None = None) -> None:
    choices = sorted(MASK_SPECS)
    parser.add_argument(
        "--feature",
        choices=choices,
        default=feature_key,
        required=feature_key is None,
        help="upper-layer type: m6, m8, tm2",
    )
    parser.add_argument("--stripe-dir", type=Path, default=None, help="upper STRIPE feature directory")
    parser.add_argument("--m6-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--m8-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--tm2-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--m1-dir",
        type=Path,
        default=Path("./data/m1_features_decompressed/M1_followpin"),
        help="M1_followpin feature directory",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="output directory")
    parser.add_argument("--from-def", type=Path, default=None, help="rasterize directly from DEF")
    parser.add_argument("--threshold", type=float, default=0.0, help="M1 mask threshold")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--designs", nargs="*", default=None, help="process only listed design stems")


def build_parser(feature_key: str | None = None, mode: str | None = None) -> argparse.ArgumentParser:
    """Build CLI parser. mode='extract'|'mask' for legacy single-purpose wrappers."""
    if mode == "extract":
        parser = argparse.ArgumentParser(
            description="Extract PDN grid features from DEF SPECIALNETS (M1/M6/M8/TM2)",
        )
        _add_extract_args(parser, feature_key=feature_key)
        return parser

    if mode == "mask":
        parser = argparse.ArgumentParser(
            description="Mask upper STRIPE features with M1 FOLLOWPIN (M6/M8/TM2)",
        )
        _add_mask_args(parser, feature_key=feature_key)
        return parser

    parser = argparse.ArgumentParser(
        description="PDN feature extraction and M1 masking (extract / mask)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="task", required=True)
    _add_extract_args(sub.add_parser("extract", help="rasterize M1/M6/M8/TM2 features"))
    _add_mask_args(sub.add_parser("mask", help="STRIPE x M1 masking"))
    return parser


def run_extract_args(args: argparse.Namespace) -> None:
    spec = FEATURE_SPECS[args.feature]
    run_extract_batch(
        spec=spec,
        src=args.src,
        dst=args.dst or spec.default_dst,
        feature_name=args.feature_name or spec.feature_name,
        jobs=args.jobs,
        limit=args.limit,
        pattern=args.pattern,
    )


def run_mask_args(args: argparse.Namespace) -> None:
    spec = MASK_SPECS[args.feature]
    legacy_dirs = {"m6": args.m6_dir, "m8": args.m8_dir, "tm2": args.tm2_dir}
    stripe_dir = args.stripe_dir or legacy_dirs.get(spec.key) or spec.default_stripe_dir
    run_mask_batch(
        spec=spec,
        stripe_dir=stripe_dir,
        m1_dir=args.m1_dir,
        out_dir=args.out_dir or spec.default_out_dir,
        from_def=args.from_def,
        threshold=args.threshold,
        jobs=args.jobs,
        limit=args.limit,
        designs=args.designs,
    )


def main_extract(argv: list[str] | None = None, feature_key: str | None = None) -> None:
    args = build_parser(feature_key=feature_key, mode="extract").parse_args(argv)
    run_extract_args(args)


def main_mask(argv: list[str] | None = None, feature_key: str | None = None) -> None:
    args = build_parser(feature_key=feature_key, mode="mask").parse_args(argv)
    run_mask_args(args)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.task == "extract":
        run_extract_args(args)
    else:
        run_mask_args(args)


if __name__ == "__main__":
    main(sys.argv[1:])
