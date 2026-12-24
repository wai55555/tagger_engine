#!/usr/bin/env python3
"""テストチャートと実画像のデコードコスト（open+load+RGB convert）を実測する。

ネットワークは使わない。比较したい実画像ディレクトリを引数で渡す。結果は JSON で
標準出力へ出す。テスト（pytest）からは呼ばれず、材料設計時の実測用ツール。
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _decode_once(path: Path) -> None:
    from PIL import Image

    with Image.open(path) as image:
        image.load()
        image.convert("RGB")


def _collect(directories: list[Path]) -> list[Path]:
    files: list[Path] = []
    for directory in directories:
        if not directory.exists():
            continue
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                try:
                    from PIL import Image

                    with Image.open(path) as image:
                        _ = image.size
                except Exception:  # noqa: BLE001, S112 - unreadable files are skipped
                    continue
                files.append(path)
    return files


def _bench(paths: list[Path], repeats: int) -> dict:
    from PIL import Image

    for path in paths[:3]:
        try:
            _decode_once(path)
        except Exception:  # noqa: BLE001, S110 - warmup failures are ignored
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
        rows.append({
            "time_ms": median * 1000.0,
            "ms_per_megapixel": (median / max(1, width * height)) * 1_000_000.0,
            "format": fmt,
            "width": width,
            "height": height,
            "bytes": path.stat().st_size,
        })
    by_format: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_format[row["format"]].append(row)
    total_pixels = sum(row["width"] * row["height"] for row in rows)
    total_time = sum(row["time_ms"] for row in rows)
    return {
        "count": len(rows),
        "total_bytes": sum(row["bytes"] for row in rows),
        "mean_time_ms": total_time / len(rows) if rows else 0.0,
        "median_time_ms": statistics.median([row["time_ms"] for row in rows]) if rows else 0.0,
        "overall_ms_per_megapixel": (
            (total_time / 1000.0) / total_pixels * 1_000_000.0 if total_pixels else 0.0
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
                "mean_bytes": statistics.mean([r["bytes"] for r in fmt_rows]),
            }
            for fmt, fmt_rows in sorted(by_format.items())
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--charts-dir", required=True)
    parser.add_argument("--real-dir", action="append", required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args(argv)
    chart_files = _collect([Path(args.charts_dir)])
    real_files = _collect([Path(d) for d in args.real_dir])
    chart_stats = _bench(chart_files, args.repeats)
    real_stats = _bench(real_files, args.repeats)
    chart_median = chart_stats["median_ms_per_megapixel"]
    real_median = real_stats["median_ms_per_megapixel"]
    print(json.dumps({
        "charts": chart_stats,
        "real": real_stats,
        "ratio_median_ms_per_megapixel": (
            chart_median / real_median if real_median else None
        ),
        "ratio_mean_ms_per_megapixel": (
            chart_stats["mean_ms_per_megapixel"] / real_stats["mean_ms_per_megapixel"]
            if real_stats["mean_ms_per_megapixel"] else None
        ),
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
