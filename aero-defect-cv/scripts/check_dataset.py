"""Audit a YOLO-format dataset directory for structural, label, and leakage issues.

Usage:
    python scripts/check_dataset.py --config configs/defect_starter.yaml
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import re
import sys

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class SplitReport:
    """Summary statistics and anomalies for a single dataset split."""

    name: str
    image_count: int = 0
    label_count: int = 0
    missing_labels: list[str] = field(default_factory=list)
    orphan_labels: list[str] = field(default_factory=list)
    empty_labels: list[str] = field(default_factory=list)
    class_counts: Counter[int] = field(default_factory=Counter)
    unknown_classes: list[tuple[str, int]] = field(default_factory=list)
    format_counts: Counter[str] = field(default_factory=Counter)
    mixed_bbox_files: list[str] = field(default_factory=list)
    invalid_lines: list[tuple[str, int, str]] = field(default_factory=list)
    out_of_range: list[tuple[str, int, float, float]] = field(default_factory=list)
    source_prefixes: set[str] = field(default_factory=set)


def load_dataset_config(config_path: Path) -> tuple[Path, dict[str, str], dict[int, str]]:
    """Parse dataset root, split paths, and class names from a YOLO YAML file."""
    try:
        import yaml  # type: ignore

        with config_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        root = Path(raw.get("path", "."))
        if not root.is_absolute():
            root = (Path.cwd() / root).resolve()
        splits = {k: str(raw[k]) for k in ("train", "val", "test") if k in raw}
        raw_names = raw.get("names", {})
        if isinstance(raw_names, list):
            names = {i: str(n) for i, n in enumerate(raw_names)}
        else:
            names = {int(k): str(v) for k, v in raw_names.items()}
        return root, splits, names
    except ModuleNotFoundError:
        return _parse_simple_yaml(config_path)


def _parse_simple_yaml(config_path: Path) -> tuple[Path, dict[str, str], dict[int, str]]:
    """Minimal fallback parser so the audit runs before PyYAML is installed."""
    root = Path.cwd()
    splits: dict[str, str] = {}
    names: dict[int, str] = {}
    in_names = False

    for raw_line in config_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if re.match(r"^\s*names\s*:", line):
            in_names = True
            continue
        if in_names and raw_line.startswith((" ", "\t")):
            m = re.match(r"^\s*(\d+)\s*:\s*(.+)$", line)
            if m:
                names[int(m.group(1))] = m.group(2).strip().strip("'\"")
            continue
        in_names = False
        m = re.match(r"^\s*([A-Za-z0-9_]+)\s*:\s*(.+)$", line)
        if not m:
            continue
        key, val = m.group(1), m.group(2).strip().strip("'\"")
        if key == "path":
            p = Path(val)
            root = p if p.is_absolute() else (Path.cwd() / p).resolve()
        elif key in ("train", "val", "test"):
            splits[key] = val

    return root, splits, names


def extract_source_prefix(filename: str) -> str:
    """Strip Roboflow augmentation hash suffix to identify the original source image."""
    for marker in ("_jpg.rf.", "_png.rf.", "_jpeg.rf.", ".rf."):
        if marker in filename:
            return filename.split(marker, 1)[0]
    return Path(filename).stem


def infer_labels_dir(images_dir: Path) -> Path:
    """Map YOLO images/<split> path to its corresponding labels/<split> directory."""
    parts = list(images_dir.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts)
    return images_dir.parent / "labels"


def audit_split(
    split_name: str, images_dir: Path, labels_dir: Path, valid_class_ids: set[int]
) -> SplitReport:
    """Inspect images and YOLO label files for one split."""
    report = SplitReport(name=split_name)
    image_files = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ) if images_dir.exists() else []
    label_files = sorted(
        p for p in labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"
    ) if labels_dir.exists() else []

    report.image_count = len(image_files)
    report.label_count = len(label_files)

    image_stems = {p.stem: p.name for p in image_files}
    label_stems = {p.stem: p for p in label_files}

    report.missing_labels = sorted(image_stems[s] for s in image_stems.keys() - label_stems.keys())
    report.orphan_labels = sorted(label_stems[s].name for s in label_stems.keys() - image_stems.keys())

    for p in image_files:
        report.source_prefixes.add(extract_source_prefix(p.name))

    for lbl_path in label_files:
        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            report.empty_labels.append(lbl_path.name)
            continue

        has_bbox = False
        for line_no, line in enumerate(lines, start=1):
            parts = line.split()
            try:
                cls_id = int(parts[0])
                coords = [float(x) for x in parts[1:]]
            except ValueError:
                report.format_counts["invalid"] += 1
                report.invalid_lines.append((lbl_path.name, line_no, "non-numeric token"))
                continue

            report.class_counts[cls_id] += 1
            if valid_class_ids and cls_id not in valid_class_ids:
                report.unknown_classes.append((lbl_path.name, cls_id))

            if len(parts) == 5:
                report.format_counts["bbox_5"] += 1
                has_bbox = True
            elif len(parts) > 5 and len(parts) % 2 == 1:
                report.format_counts["polygon"] += 1
            else:
                report.format_counts["invalid"] += 1
                report.invalid_lines.append((lbl_path.name, line_no, f"unexpected token count {len(parts)}"))

            if coords and (min(coords) < 0.0 or max(coords) > 1.0):
                report.out_of_range.append((lbl_path.name, line_no, min(coords), max(coords)))

        if has_bbox:
            report.mixed_bbox_files.append(lbl_path.name)

    return report


def print_report(reports: list[SplitReport], names: dict[int, str]) -> int:
    """Print a human-readable audit summary and return process exit code (0=pass, 1=errors)."""
    has_errors = False
    print("=== AeroPrognostix Dataset Audit ===")
    print(f"Configured classes ({len(names)}): {names}\n")

    for r in reports:
        print(f"[{r.name}] images={r.image_count}, labels={r.label_count}, unique_sources={len(r.source_prefixes)}")
        print(
            f"  missing_labels={len(r.missing_labels)}, orphan_labels={len(r.orphan_labels)}, "
            f"empty_labels={len(r.empty_labels)}"
        )
        cls_summary = {f"{cid}:{names.get(cid, 'UNKNOWN')}": cnt for cid, cnt in sorted(r.class_counts.items())}
        print(f"  classes={cls_summary}")
        print(f"  label_formats={dict(r.format_counts)}")

        if r.empty_labels:
            print(f"  [WARN] Empty (background) label files: {r.empty_labels}")
        if r.mixed_bbox_files and r.format_counts.get("polygon", 0) > 0:
            print(f"  [WARN] Mixed bbox_5 + polygon dataset; bbox_5 files: {r.mixed_bbox_files}")
        if r.missing_labels or r.orphan_labels or r.unknown_classes or r.invalid_lines or r.out_of_range:
            has_errors = True
            if r.missing_labels:
                print(f"  [ERROR] Missing labels: {r.missing_labels[:5]}")
            if r.orphan_labels:
                print(f"  [ERROR] Orphan labels: {r.orphan_labels[:5]}")
            if r.unknown_classes:
                print(f"  [ERROR] Unknown class IDs: {r.unknown_classes[:5]}")
            if r.invalid_lines:
                print(f"  [ERROR] Invalid lines: {r.invalid_lines[:5]}")
            if r.out_of_range:
                print(f"  [ERROR] Out-of-range coordinates: {r.out_of_range[:5]}")
        print()

    # Cross-split leakage check
    for i in range(len(reports)):
        for j in range(i + 1, len(reports)):
            overlap = sorted(reports[i].source_prefixes & reports[j].source_prefixes)
            if overlap:
                has_errors = True
                print(f"[ERROR] Source overlap ({reports[i].name} <-> {reports[j].name}): {overlap[:5]}")
            else:
                print(f"[OK] Zero source-prefix overlap: {reports[i].name} <-> {reports[j].name}")

    return 1 if has_errors else 0


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Audit YOLO dataset structure and labels.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/defect_starter.yaml"),
        help="Path to YOLO dataset YAML file.",
    )
    args = parser.parse_args()

    if not args.config.exists():
        print(f"[ERROR] Config file not found: {args.config}", file=sys.stderr)
        return 1

    root, splits, names = load_dataset_config(args.config)
    valid_ids = set(names.keys())
    reports = []
    for split_name, rel_images in splits.items():
        images_dir = (root / rel_images).resolve()
        labels_dir = infer_labels_dir(images_dir)
        reports.append(audit_split(split_name, images_dir, labels_dir, valid_ids))

    return print_report(reports, names)


if __name__ == "__main__":
    raise SystemExit(main())
