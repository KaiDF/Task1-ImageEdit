#!/usr/bin/env python3

import argparse
import csv
from collections import namedtuple
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np


RepairRecord = namedtuple("RepairRecord", ["bid", "original", "repaired"])
UnresolvedRecord = namedtuple("UnresolvedRecord", ["bid", "token", "reason"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check and repair concatenated pid values in bid_pid_dict.npy files under data/."
    )
    parser.add_argument(
        "--data-root",
        default=Path(__file__).resolve().parent,
        type=Path,
        help="Root directory containing dataset subfolders such as Child_1-200.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only report issues without writing any changes back to bid_pid_dict.npy.",
    )
    return parser.parse_args()


def read_label_photo_ids(label_path: Path) -> Set[str]:
    photo_ids = set()  # type: Set[str]
    with label_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            photo_id = ((row or {}).get("photo") or "").strip()
            if photo_id:
                photo_ids.add(photo_id)
    return photo_ids


def load_bid_pid_dict(npy_path: Path) -> Dict[str, List[str]]:
    raw = np.load(npy_path, allow_pickle=True)
    data = raw.item() if isinstance(raw, np.ndarray) else raw
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict-like content in {npy_path}, got {type(data)!r}")

    normalized = {}  # type: Dict[str, List[str]]
    for bid, pids in data.items():
        normalized_bid = str(bid).strip()
        if not normalized_bid:
            continue
        if isinstance(pids, (list, tuple, np.ndarray)):
            normalized_pids = [str(pid).strip() for pid in pids if str(pid).strip()]
        else:
            normalized_pids = [str(pids).strip()] if str(pids).strip() else []
        normalized[normalized_bid] = normalized_pids
    return normalized


def build_prefixes(valid_photo_ids: Iterable[str]) -> Set[str]:
    prefixes = set()  # type: Set[str]
    for photo_id in valid_photo_ids:
        for idx in range(1, len(photo_id) + 1):
            prefixes.add(photo_id[:idx])
    return prefixes


def split_concatenated_token(
    token: str,
    valid_photo_ids: Set[str],
    valid_prefixes: Set[str],
) -> Tuple[Optional[List[str]], Optional[str]]:
    normalized = token.replace("，", ",").strip()
    if not normalized:
        return [], None

    if "," in normalized:
        expanded = []  # type: List[str]
        for part in normalized.split(","):
            repaired, reason = split_concatenated_token(part, valid_photo_ids, valid_prefixes)
            if repaired is None:
                return None, reason
            expanded.extend(repaired)
        return expanded, None

    if normalized in valid_photo_ids:
        return [normalized], None

    @lru_cache(maxsize=None)
    def dfs(remaining: str) -> Tuple[Tuple[str, ...], ...]:
        if not remaining:
            return ((),)

        solutions = []  # type: List[Tuple[str, ...]]
        for idx in range(1, len(remaining) + 1):
            prefix = remaining[:idx]
            if prefix not in valid_prefixes:
                break
            if prefix not in valid_photo_ids:
                continue
            for suffix_solution in dfs(remaining[idx:]):
                solutions.append((prefix, *suffix_solution))
                if len(solutions) >= 2:
                    return tuple(solutions)
        return tuple(solutions)

    solutions = dfs(normalized)
    if not solutions:
        return None, f"cannot split into known photo ids from label.csv: {normalized}"

    unique_solutions = []
    seen: set[tuple[str, ...]] = set()
    for solution in solutions:
        if solution not in seen:
            seen.add(solution)
            unique_solutions.append(solution)

    if len(unique_solutions) > 1:
        joined = ["+".join(solution) for solution in unique_solutions]
        return None, f"ambiguous split candidates: {joined}"

    repaired = list(unique_solutions[0])
    if len(repaired) <= 1:
        return None, f"invalid pid token: {normalized}"
    return repaired, None


def repair_subset(subset_dir: Path, dry_run: bool) -> Tuple[List[RepairRecord], List[UnresolvedRecord], bool]:
    label_path = subset_dir / "label.csv"
    npy_path = subset_dir / "bid_pid_dict.npy"
    if not label_path.exists() or not npy_path.exists():
        return [], [], False

    valid_photo_ids = read_label_photo_ids(label_path)
    valid_prefixes = build_prefixes(valid_photo_ids)
    bid_pid_dict = load_bid_pid_dict(npy_path)

    repairs = []  # type: List[RepairRecord]
    unresolved = []  # type: List[UnresolvedRecord]
    changed = False
    fixed_dict = {}  # type: Dict[str, List[str]]

    for bid, pid_list in bid_pid_dict.items():
        fixed_pid_list = []  # type: List[str]
        for token in pid_list:
            repaired, reason = split_concatenated_token(token, valid_photo_ids, valid_prefixes)
            if repaired is None:
                unresolved.append(UnresolvedRecord(bid=bid, token=token, reason=reason or "unknown reason"))
                fixed_pid_list.append(token)
                continue
            if repaired != [token]:
                repairs.append(RepairRecord(bid=bid, original=token, repaired=repaired))
                changed = True
            fixed_pid_list.extend(repaired)
        fixed_dict[bid] = fixed_pid_list

    if changed and not dry_run:
        np.save(npy_path, fixed_dict, allow_pickle=True)
    return repairs, unresolved, changed


def main() -> int:
    args = parse_args()
    data_root = args.data_root.resolve()
    if not data_root.exists():
        raise FileNotFoundError(f"Data root does not exist: {data_root}")

    total_repairs = 0
    total_unresolved = 0
    modified_files = 0

    for subset_dir in sorted(path for path in data_root.iterdir() if path.is_dir()):
        repairs, unresolved, changed = repair_subset(subset_dir, dry_run=args.dry_run)
        has_target = (subset_dir / "bid_pid_dict.npy").exists()
        if not has_target:
            continue

        print(f"[{subset_dir.name}]")
        if not repairs and not unresolved:
            print("  OK: no concatenated pid issues found")
            continue

        for record in repairs:
            repaired_text = ",".join(record.repaired)
            print(f"  FIX  {record.bid}: {record.original} -> {repaired_text}")
        for record in unresolved:
            print(f"  WARN {record.bid}: {record.token} ({record.reason})")

        total_repairs += len(repairs)
        total_unresolved += len(unresolved)
        if changed:
            modified_files += 1
            action = "would update" if args.dry_run else "updated"
            print(f"  {action}: {subset_dir / 'bid_pid_dict.npy'}")

    print("\nSummary")
    print(f"  repaired tokens: {total_repairs}")
    print(f"  unresolved tokens: {total_unresolved}")
    if args.dry_run:
        print(f"  npy files needing update: {modified_files}")
    else:
        print(f"  modified npy files: {modified_files}")
    if args.dry_run:
        print("  dry-run: no files were written")

    return 1 if total_unresolved else 0


if __name__ == "__main__":
    raise SystemExit(main())
