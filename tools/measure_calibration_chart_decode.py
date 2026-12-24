#!/usr/bin/env python3
"""テストチャートと実画像のデコードコスト（open+load+RGB convert）を実測する。

ネットワークは使わない。比較したい実画像ディレクトリを引数で渡す。結果は JSON で
標準出力へ出す。テスト（pytest）からは呼ばれず、材料設計時の実測用ツール。
単位は ms_per_megapixel（ミリ秒／メガピクセル）。不存在・空・読取不能な入力は
黙って除外せずエラー終了する。
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _cpu_info() -> str | None:
    """CPU モデル名をベストエフォートで返す（Linux は /proc/cpuinfo）。"""
    try:
        proc = Path("/proc/cpuinfo")
        if proc.is_file():
            for line in proc.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        return None
    return platform.processor() or None


def _environment() -> dict:
    info: dict = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": _cpu_info(),
        "logical_cpus": os.cpu_count(),
    }
    try:
        from PIL import Image

        info["pillow"] = Image.__version__
    except Exception:  # noqa: BLE001 - environment label only
        info["pillow"] = None
    try:
        import numpy

        info["numpy"] = numpy.__version__
    except Exception:  # noqa: BLE001 - environment label only
        info["numpy"] = None
    return info


def _decode_once(path: Path) -> None:
    from PIL import Image

    with Image.open(path) as image:
        image.load()
        image.convert("RGB")


def _collect(directories: list[Path]) -> list[Path]:
    """対象画像を集める。不存在・空・読取不能は黙って除外せず ValueError。"""
    from PIL import Image

    files: list[Path] = []
    for directory in directories:
        if not directory.exists():
            raise ValueError(f"directory does not exist: {directory}")
        if not directory.is_dir():
            raise ValueError(f"not a directory: {directory}")
        try:
            candidates = sorted(directory.rglob("*"))
        except OSError as exc:
            raise ValueError(
                f"directory cannot be read: {directory} ({type(exc).__name__})"
            ) from exc
        for path in candidates:
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                try:
                    with Image.open(path) as image:
                        _ = image.size
                except Exception as exc:
                    raise ValueError(
                        f"image cannot be read: {path} ({type(exc).__name__})"
                    ) from exc
                files.append(path)
    return files


def _bench(paths: list[Path], repeats: int) -> dict:
    from PIL import Image

    for path in paths[:3]:
        try:
            _decode_once(path)
        except Exception:  # noqa: BLE001, S110 - warmup failures surface below
            pass
    samples: dict[Path, list[float]] = {path: [] for path in paths}
    for _ in range(max(1, repeats)):
        for path in paths:
            start = time.perf_counter()
            _decode_once(path)
            samples[path].append(time.perf_counter() - start)
    rows = []
    for path in paths:
        times = samples[path]
        with Image.open(path) as image:
            width, height = image.size
            fmt = image.format or "UNKNOWN"
        median = statistics.median(times)
        megapixels = max(1, width * height) / 1_000_000.0
        rows.append({
            "time_ms": median * 1000.0,
            "ms_per_megapixel": (median * 1000.0) / megapixels,
            "format": fmt,
            "width": width,
            "height": height,
            "bytes": path.stat().st_size,
        })
    by_format: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_format[row["format"]].append(row)
    resolutions: dict[str, int] = defaultdict(int)
    for row in rows:
        resolutions[f"{row['width']}x{row['height']}"] += 1
    total_pixels = sum(row["width"] * row["height"] for row in rows)
    total_time = sum(row["time_ms"] for row in rows)
    return {
        "count": len(rows),
        "total_bytes": sum(row["bytes"] for row in rows),
        "resolutions": dict(sorted(resolutions.items())),
        "mean_time_ms": total_time / len(rows) if rows else 0.0,
        "median_time_ms": statistics.median([row["time_ms"] for row in rows]) if rows else 0.0,
        "overall_ms_per_megapixel": (
            total_time / total_pixels * 1_000_000.0 if total_pixels else 0.0
        ),
        "median_ms_per_megapixel": (
            statistics.median([row["ms_per_megapixel"] for row in rows]) if rows else 0.0
        ),
        "mean_ms_per_megapixel": (
            statistics.mean([row["ms_per_megapixel"] for row in rows]) if rows else 0.0
        ),
        "by_format": {
            fmt: {
                "count": len(fmt_rows),
                "mean_time_ms": statistics.mean([r["time_ms"] for r in fmt_rows]),
                "median_ms_per_megapixel": statistics.median(
                    [r["ms_per_megapixel"] for r in fmt_rows]),
                "mean_ms_per_megapixel": statistics.mean(
                    [r["ms_per_megapixel"] for r in fmt_rows]),
                "mean_bytes": statistics.mean([r["bytes"] for r in fmt_rows]),
            }
            for fmt, fmt_rows in sorted(by_format.items())
        },
    }


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--charts-dir", required=True)
    parser.add_argument("--real-dir", action="append", required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args(argv)
    try:
        chart_files = _collect([Path(args.charts_dir)])
        if not chart_files:
            raise ValueError(f"no chart images found: {args.charts_dir}")
        real_files = _collect([Path(p) for p in args.real_dir])
        if not real_files:
            raise ValueError("no real images found in --real-dir")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    chart_stats = _bench(chart_files, args.repeats)
    real_stats = _bench(real_files, args.repeats)
    ratio_by_format = {}
    for fmt in sorted(set(chart_stats["by_format"]) & set(real_stats["by_format"])):
        chart = chart_stats["by_format"][fmt]
        real = real_stats["by_format"][fmt]
        ratio_by_format[fmt] = {
            "chart_count": chart["count"],
            "real_count": real["count"],
            "ratio_median_ms_per_megapixel": _ratio(
                chart["median_ms_per_megapixel"],
                real["median_ms_per_megapixel"]),
            "ratio_mean_ms_per_megapixel": _ratio(
                chart["mean_ms_per_megapixel"],
                real["mean_ms_per_megapixel"]),
            "ratio_mean_time_ms": _ratio(
                chart["mean_time_ms"], real["mean_time_ms"]),
        }
    print(json.dumps({
        "charts": chart_stats,
        "real": real_stats,
        "ratio_median_ms_per_megapixel": _ratio(
            chart_stats["median_ms_per_megapixel"],
            real_stats["median_ms_per_megapixel"]),
        "ratio_mean_ms_per_megapixel": _ratio(
            chart_stats["mean_ms_per_megapixel"],
            real_stats["mean_ms_per_megapixel"]),
        "ratio_by_format": ratio_by_format,
        "environment": _environment(),
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
