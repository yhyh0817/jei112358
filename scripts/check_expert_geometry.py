"""Evaluate real Chaksu expert mask pairs against the RIGA-calibrated strict shape screen.

Usage: python -B scripts/check_expert_geometry.py /path/to/seg-audit-v3/data/confirm_y.npy
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

cv2.setNumThreads(1)
ROOT = Path(__file__).resolve().parents[1]


def shape_metrics(r, y):
    r = r.astype(np.uint8)
    y = y.astype(np.uint8)
    a, h = int(r.sum()), int(y.sum())
    if a == 0 or h == 0:
        return None
    kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
    e = r - cv2.erode(r, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    f = y - cv2.erode(y, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)

    def hd95(src, dst):
        dt = cv2.distanceTransform(1 - dst, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        return float(np.quantile(dt[src > 0], 0.95))

    d = max(hd95(e, f), hd95(f, e))
    dice = 2.0 * int((r & y).sum()) / (a + h)

    def compactness(mask):
        contours = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
        perim = sum(cv2.arcLength(c, True) for c in contours)
        return perim / float(np.sqrt(mask.sum()))

    return [dice, d / np.sqrt(a / np.pi), h / a, compactness(y), compactness(r)]


def passes_screen(m, thr):
    if m is None:
        return False
    return bool(
        m[0] >= thr[0]
        and m[1] <= thr[1]
        and thr[2] <= m[2] <= thr[3]
        and m[3] <= max(thr[4], m[4])
    )


def passes_topology(y):
    z = np.pad(y.astype(np.uint8), 1)
    fg_ok = cv2.connectedComponents(z, connectivity=4)[0] == 2
    bg_ok = cv2.connectedComponents(1 - z, connectivity=8)[0] == 2
    return fg_ok and bg_ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('confirm_y', type=Path, help='Path to packed confirm_y.npy array')
    parser.add_argument('--out', type=Path, help='Optional output JSON path')
    args = parser.parse_args()

    limits = json.loads((ROOT / 'results' / 'v3_geometry_limits.json').read_text(encoding='utf-8'))
    masks_all = np.unpackbits(np.load(args.confirm_y, mmap_mode='r'), axis=-1).astype(bool)
    results = {}

    for t_idx, name in enumerate(('disc', 'cup')):
        thr = limits[t_idx]['strict']
        e12_pass = e12_topo = e12_tot = 0
        all_pass = all_topo = all_tot = 0
        dices_12, hd_12, dices_all, hd_all = [], [], [], []
        for i in range(masks_all.shape[0]):
            masks = [masks_all[i, e, t_idx] for e in range(5)]
            topos = [passes_topology(m) for m in masks]
            for a in range(5):
                for b in range(5):
                    if a == b:
                        continue
                    r0, y0 = masks[a], masks[b]
                    ys, xs = np.where(r0 | y0)
                    if not len(ys):
                        continue
                    sl = (
                        slice(max(0, ys.min() - 2), min(r0.shape[0], ys.max() + 3)),
                        slice(max(0, xs.min() - 2), min(r0.shape[1], xs.max() + 3)),
                    )
                    m = shape_metrics(np.pad(r0[sl], 2), np.pad(y0[sl], 2))
                    ok_geom = passes_screen(m, thr)
                    ok_both = ok_geom and topos[b]
                    all_tot += 1
                    all_pass += int(ok_geom)
                    all_topo += int(ok_both)
                    if m is not None:
                        dices_all.append(m[0])
                        hd_all.append(m[1])
                    if {a, b} == {0, 1}:
                        e12_tot += 1
                        e12_pass += int(ok_geom)
                        e12_topo += int(ok_both)
                        if m is not None:
                            dices_12.append(m[0])
                            hd_12.append(m[1])
        results[name] = {
            'thr_strict': thr,
            'e12_total': e12_tot,
            'e12_geom_pass': e12_pass,
            'e12_topo_and_geom_pass': e12_topo,
            'e12_median_dice': float(np.median(dices_12)),
            'e12_median_hd95': float(np.median(hd_12)),
            'all_total': all_tot,
            'all_geom_pass': all_pass,
            'all_topo_and_geom_pass': all_topo,
            'all_median_dice': float(np.median(dices_all)),
            'all_median_hd95': float(np.median(hd_all)),
        }
        print(
            f'{name}: E1-5 {all_topo}/{all_tot} ({100*all_topo/all_tot:.1f}%), '
            f'median Dice={np.median(dices_all):.4f}, median HD95={np.median(hd_all):.4f}'
        )

    if args.out:
        args.out.write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
