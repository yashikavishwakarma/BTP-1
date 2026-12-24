"""Loads real GOES-19 ABI L1b C13 files from goes_data/ and builds the same
8-tuple that load_rife_prediction() returns in app.py."""
import re
from pathlib import Path
from datetime import datetime, timedelta

import cv2
import numpy as np
from netCDF4 import Dataset

SIZE = 128  # crop size in pixels (native 2 km res). Bigger = heavier HTML.
INFO = {}   # crop, cadence, naive baseline; read it after load_from_goes()


def _bt(path):
    """Radiance -> brightness temperature (K). Returns (bt, mask)."""
    with Dataset(path) as d:
        rad = d["Rad"][:]
        fk1, fk2 = float(d["planck_fk1"][:]), float(d["planck_fk2"][:])
        bc1, bc2 = float(d["planck_bc1"][:]), float(d["planck_bc2"][:])
    mask = np.ma.getmaskarray(rad)
    rad = np.ma.filled(rad, np.nan).astype(np.float32)
    rad = np.where(rad > 0, rad, np.nan)
    bt = (fk2 / np.log(fk1 / rad + 1) - bc1) / bc2
    return bt, mask | ~np.isfinite(bt)


def _start_time(path):
    m = re.search(r"_s(\d{4})(\d{3})(\d{2})(\d{2})", Path(path).name)
    y, doy, hh, mm = map(int, m.groups())
    return datetime(y, 1, 1) + timedelta(days=doy - 1, hours=hh, minutes=mm)


def _pick_crop(bt, mask, size):
    """Window with the most cloud structure (highest std) and no missing pixels."""
    best, pos = -1, (0, 0)
    H, W = bt.shape
    for y in range(0, H - size, size // 2):
        for x in range(0, W - size, size // 2):
            if mask[y:y + size, x:x + size].any():
                continue
            s = float(np.nanstd(bt[y:y + size, x:x + size]))
            if s > best:
                best, pos = s, (y, x)
    return pos


def flow_interpolate(a, b, t=0.5):
    """Bidirectional Farneback flow, warp both inputs to time t and blend."""
    fab = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 21, 5, 7, 1.5, 0)
    fba = cv2.calcOpticalFlowFarneback(b, a, None, 0.5, 4, 21, 5, 7, 1.5, 0)
    h, w = a.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    wa = cv2.remap(a, gx - t * fab[..., 0], gy - t * fab[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    wb = cv2.remap(b, gx - (1 - t) * fba[..., 0], gy - (1 - t) * fba[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.clip((1 - t) * wa + t * wb, 0, 255).astype(np.uint8)


def load_from_goes(compute_metrics_np, folder="goes_data", viewer_triplet=None):
    files = sorted(Path(folder).glob("*.nc"))
    if len(files) < 3:
        raise FileNotFoundError("need at least 3 .nc files in " + folder)

    bts, masks = zip(*[_bt(f) for f in files])
    times = [_start_time(f) for f in files]
    y, x = _pick_crop(bts[len(bts) // 2], np.any(masks, axis=0), SIZE)

    crops = np.stack([b[y:y + SIZE, x:x + SIZE] for b in bts])
    lo, hi = np.percentile(crops, [1, 99])  # cold (low K) cloud tops -> dark
    frames = [np.clip((c - lo) / (hi - lo + 1e-6), 0, 1) for c in crops]
    frames = [(f * 255).astype(np.uint8) for f in frames]

    triplets = []
    for i in range(len(frames) - 2):
        a, gt, b = frames[i], frames[i + 1], frames[i + 2]
        triplets.append((a, gt, flow_interpolate(a, b, 0.5), b, i))

    ms = [compute_metrics_np(gt, pr) for a, gt, pr, b, _ in triplets]
    bulk_ssim = [m["SSIM"] for m in ms]
    bulk_psnr = [m["PSNR"] for m in ms]
    bulk_rmse = [m["RMSE"] / 255.0 for m in ms]
    naive = [compute_metrics_np(gt, ((a.astype(np.float32) + b) / 2).astype(np.uint8))
             for a, gt, _, b, _ in triplets]
    INFO.update({
        "n_files": len(files), "crop": (y, x, SIZE),
        "cadence_min": int((times[1] - times[0]).total_seconds() // 60),
        "naive_ssim": float(np.mean([m["SSIM"] for m in naive])),
        "naive_psnr": float(np.mean([m["PSNR"] for m in naive])),
    })

    k = len(triplets) // 2 if viewer_triplet is None else viewer_triplet
    a, gt, pr, b, i = triplets[k]
    t = lambda j: times[j].strftime("%H:%M UTC")
    frame_times = [f"{t(i)} (Input A)", f"{t(i+1)} (Ground Truth)", f"{t(i+2)} (Input B)"]
    bulk_preds = [p for _, _, p, _, _ in triplets]

    return ([a, gt, b], [a, pr, b], frame_times, "goes",
            bulk_preds, bulk_ssim, bulk_psnr, bulk_rmse)
