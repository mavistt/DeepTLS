from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path


ROOT = Path('/data2/lyt/TLS_Detection_Starter')
PILOT = ROOT / 'experiments/fcos_adapter_repair_v1/center_based_candidate_pilot_20261129'
REPORT = ROOT / 'DeepTLS-fcos-mainline/DeepTLS-fcos-head-diagnosis-20261129/fcos_mainline/reports/experiments/Hybrid_Candidate_Generation_Pilot_20261129'


def read_csv(path: Path) -> list[dict]:
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key); seen.add(key)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)


def b(value: str) -> bool:
    return str(value).strip().lower() in {'1', 'true', 'yes'}


def main() -> None:
    rows = read_csv(PILOT / 'per_gt_candidate_comparison.csv')
    by_gt: dict[tuple[str, str], dict[str, dict]] = {}
    for r in rows:
        if str(r['threshold']) != '0.2':
            continue
        by_gt.setdefault((r['slide_id'], r['gt_id']), {})[r['method']] = r
    records = []
    for (slide_id, gt_id), methods in sorted(by_gt.items()):
        b_row = methods['B_Epoch6_FCOS']; c_row = methods['C_E11_Center']
        b_hit = b(b_row['center_hit']); c_hit = b(c_row['center_hit'])
        if b_hit and c_hit: category = 'both'
        elif b_hit: category = 'epoch6_only'
        elif c_hit: category = 'center_only'
        else: category = 'neither'
        records.append({
            'slide_id': slide_id, 'gt_id': gt_id, 'gt_class': b_row['gt_class'], 'size_group': b_row['size_group'],
            'category': category, 'epoch6_center_hit': int(b_hit), 'center_center_hit': int(c_hit),
            'epoch6_best_nearby_score': b_row['best_nearby_score'], 'center_best_nearby_score': c_row['best_nearby_score'],
            'epoch6_best_center_distance_px': b_row['best_center_distance_px'], 'center_best_center_distance_px': c_row['best_center_distance_px'],
            'target_patch_count': b_row['target_patch_count'], 'epoch6_nearby_candidate_count': b_row['nearby_candidate_count'],
            'center_nearby_candidate_count': c_row['nearby_candidate_count'], 'epoch6_nearby_merge_max': b_row['nearby_merge_max'],
            'center_nearby_merge_max': c_row['nearby_merge_max'], 'patch_size_level0': b_row['patch_size_level0'],
        })
    REPORT.mkdir(parents=True, exist_ok=True)
    write_csv(REPORT / 'candidate_overlap_matrix.csv', [{
        'epoch6_status': a, 'center_status': c, 'count': sum(1 for r in records if (r['epoch6_center_hit'] == int(a == 'hit') and r['center_center_hit'] == int(c == 'hit'))),
    } for a in ('hit', 'miss') for c in ('hit', 'miss')])
    write_csv(REPORT / 'center_rescue_gt.csv', [r for r in records if r['category'] == 'center_only'])
    write_csv(REPORT / 'unresolved_gt.csv', [r for r in records if r['category'] == 'neither'])
    lines = ['# FCOS / Center Complementarity Analysis', '', 'Fixed threshold: 0.20. Matching and one-to-one center-hit rules are inherited from the completed Center-based pilot. GT is used only for this evaluation table, never for candidate generation.', '', '| Category | Count | Fraction of 549 GT |', '|---|---:|---:|']
    counts = Counter(r['category'] for r in records)
    for category in ('both', 'epoch6_only', 'center_only', 'neither'):
        lines.append(f"| {category} | {counts[category]} | {counts[category] / max(len(records), 1):.4f} |")
    lines += ['', '## Center rescue', '', f"- Center-based independently finds `{counts['center_only']}` GT that Epoch 6 FCOS misses under the same Center Hit rule.", f"- Epoch 6 independently finds `{counts['epoch6_only']}` GT that Center-based misses.", f"- Both miss `{counts['neither']}` GT; these are the unresolved target pool for later diagnosis.", '']
    for key, label in (('gt_class', 'Class'), ('size_group', 'Size'), ('target_patch_count', 'Target patch support')):
        lines.append(f'### {label}')
        lines.append('')
        values = sorted(set(r[key] for r in records), key=str)
        lines.append('| Group | Both | Epoch6 only | Center only | Neither |')
        lines.append('|---|---:|---:|---:|---:|')
        for value in values:
            subset = [r for r in records if r[key] == value]
            lines.append(f"| {value} | {sum(r['category']=='both' for r in subset)} | {sum(r['category']=='epoch6_only' for r in subset)} | {sum(r['category']=='center_only' for r in subset)} | {sum(r['category']=='neither' for r in subset)} |")
        lines.append('')
    lines += ['## Decision gate', '', f"Center rescue count = `{counts['center_only']}`. The Hybrid stage is {'continued because Center provides independent GT coverage.' if counts['center_only'] > 0 else 'stopped because Center provides no independent GT coverage.'}", '']
    (REPORT / 'complementarity_summary.md').write_text('\n'.join(lines), encoding='utf-8')
    print({'n_gt': len(records), 'counts': dict(counts), 'continue_hybrid': counts['center_only'] > 0})


if __name__ == '__main__':
    main()
