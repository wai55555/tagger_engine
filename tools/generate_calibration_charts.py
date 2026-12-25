#!/usr/bin/env python3
"""較正用テストチャート群とマニフェストを生成する CLI。

出力先に JPEG/PNG/WebP のテストチャートと manifest.json を書き出す。生成は
決定論的で、同じ版・同じ仕様からは同じファイル内容とマニフェストを得る。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tagger_engine.calibration_material import (
    CHART_ALGORITHM_VERSION,
    default_chart_specs,
    generate_calibration_charts,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="output directory for charts")
    parser.add_argument(
        "--version", default=f"a{CHART_ALGORITHM_VERSION}",
        help=("material manifest version (default: a<chart algorithm version>, "
              "so a new algorithm version does not reuse an old cache directory)"))
    args = parser.parse_args(argv)
    material = generate_calibration_charts(Path(args.output), version=args.version)
    print(json.dumps({
        "output": str(material.base_dir),
        "manifest": str(material.manifest_path),
        "version": material.version,
        "provenance": material.provenance,
        "material_source": material.material_source,
        "spec_count": len(default_chart_specs()),
        "composition": material.manifest["composition"],
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
