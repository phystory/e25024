"""Build the English e25024 Z--A/q PID map and SpecTcl snapshots from per-run exports.
Run: python build_z_pid.py     (Python 3.9+ with NumPy)
All paths default to the experiment tree. No connection to a running SpecTcl is used.
"""
import argparse
import base64
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import quote

import numpy as np
from ame_z import build_overlay, default_artists
from sigma_gates import integrate, make_gates
from upper_z_pid import AQ_TOL, GROUP_TOL, TB_RIGHT, UPPER_BOX, Z_TOL, assign_upper, in_box, window_choices, write_upper_figure

HERE = Path(__file__).resolve().parent
REFERENCE_MAP = HERE.parent.parent/"ARIS_PID_v2_assignments"/"aris_pid_v2_group_map_en.html"
PID = {"arisPID.Z._vs_AoQ": "z", "arisPID.Q.:.AoQ": "q"}
DIMS = {"z": (800, 1000), "q": (800, 800)}
BOUNDS = {"z": (2.3, 2.8, 45., 80.), "q": (2.3, 2.8, 20., 80.)}
DX, DZ, DQ = .000625, .035, .075
X = 2.3 + (np.arange(800) + .5) * DX
Z = 45 + (np.arange(1000) + .5) * DZ
Q = 20 + (np.arange(800) + .5) * DQ
# The relative fit omits both Xe reference slices. The upper band tests the extrapolation.
FIT = "M22 M27 M34 M50 M56 M64 M71 M90 M102 M110 M125".split()
UPPER = "H04 H09 H14 H19 H26 H34 H39".split()
XE = ["M78", "M96"]


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".zpid-", delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(data)
            f.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def read_spc(path, *, names=PID, dims=DIMS, bounds=BOUNDS):
    before = path.stat()
    data = path.read_bytes()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("file changed while reading")
    text = data.decode("ascii").replace("\r\n", "\n").strip()
    spectra = {}
    for block in re.split(r'(?m)(?=^")', text):
        if not block:
            continue
        lines = block.strip().split("\n", 7)
        if len(lines) != 8 or not re.fullmatch(r"-+", lines[6]):
            raise ValueError("incomplete spectrum header")
        h = re.fullmatch(r'"([^"]+)"\s+\((\d+)\s+(\d+)\)', lines[0])
        if not h or h[1] not in names:
            raise ValueError("unrecognized PID spectrum header")
        kind = names[h[1]]
        nx, ny = map(int, h.groups()[1:])
        ranges = tuple(float(v) for v in re.findall(r"[-+\d.eE]+", lines[5]))
        pname = "PID.Z" if kind == "z" else "PID.Q"
        if (kind in spectra or (nx, ny) != dims[kind] or ranges != bounds[kind]
                or re.findall(r'"([^"]+)"', lines[4]) != ["PID.AoQ", pname]
                or lines[3].split() != ["2", "long"]):
            raise ValueError("unexpected PID name, axes, binning or channel type")
        body = lines[7].splitlines()
        if not body or body[-1].strip() != "(-1 -1) -1":
            raise ValueError("incomplete spectrum (no end marker)")
        arr = np.zeros((ny, nx), dtype=np.int64)
        if body[:-1]:
            raw = "\n".join(body[:-1])
            if not re.fullmatch(r"(?:\(\d+ \d+\) \d+(?:\n|$))+", raw):
                raise ValueError("malformed sparse bin")
            col, row, n = np.fromstring(raw.translate(str.maketrans("()", "  ")),
                                        sep=" ", dtype=np.int64).reshape(-1, 3).T
            if (col.max() >= nx or row.max() >= ny or n.min() <= 0
                    or len(np.unique(row * nx + col)) != len(n)):
                raise ValueError("invalid or duplicate bin")
            arr[row, col] = n
        spectra[kind] = arr
    if set(spectra) != {"q", "z"}:
        raise ValueError("both native PID records are required")
    return spectra, hashlib.sha256(data).hexdigest()


def load_runs(folder, excluded):
    files_by_run = defaultdict(list)
    for f in sorted(folder.glob("run-*-*_pid.spc")):
        m = re.fullmatch(r"run-(\d+)-(\d+)_pid\.spc", f.name)
        if m and int(m[1]) not in excluded:
            files_by_run[int(m[1])].append((int(m[2]), f))
    runs = {}
    for n, files in sorted(files_by_run.items()):
        run = {"n": n, "files": [], "sha256": [], "data": {}, "status": "review", "reason": ""}
        try:
            if len(set(seg for seg, _ in files)) != len(files):
                raise ValueError("duplicate segment number")
            for _, f in files:
                run["files"].append(f.name)
                pair, sha = read_spc(f)
                run["sha256"].append(sha)
                for kind, values in pair.items():
                    if kind in run["data"]:
                        run["data"][kind] += values
                    else:
                        run["data"][kind] = values
        except (OSError, ValueError) as exc:
            run["data"] = {}
            run["reason"] = str(exc)
        runs[n] = run
    return runs


def embedded(text, key):
    m = re.search(r'<script\b[^>]*\bid="' + re.escape(key) + r'"[^>]*>(.*?)</script>', text, re.S)
    if not m:
        raise ValueError("Missing reference-map dataset: " + key)
    return json.loads(m[1])


def q_position(h, group):
    x, q = group["a"], group["q"]
    if group["id"] == "M78":
        x, q = 2.50086, 53.03323
    ix = np.flatnonzero(abs(X - x) < .0028)
    iy = np.flatnonzero(abs(Q - q) < .55)
    roi = h[np.ix_(iy, ix)]
    n = int(roi.sum())
    if not n:
        return x, q, 0
    return float(roi.sum(0) @ X[ix] / n), float(roi.sum(1) @ Q[iy] / n), n


def smooth(v, sigma):
    n = math.ceil(3 * sigma)
    k = np.exp(-.5 * (np.arange(-n, n + 1) / sigma) ** 2)
    return np.convolve(v, k / k.sum(), "same")


def slice_z(h, x):
    return h[:, abs(X - x) <= .0019].sum(axis=1)


def centroid(h, x, target, axis=Z):
    p = slice_z(h, x)
    search = np.flatnonzero(abs(axis - target) <= .50)
    mu = axis[search[np.argmax(smooth(p, 2.2)[search])]]
    for _ in range(6):
        mask = abs(axis - mu) <= .42
        side = (abs(axis - mu) > .43) & (abs(axis - mu) < .61)
        net = np.maximum(p[mask] - np.median(p[side]), 0)
        if not net.sum():
            return None, 0
        mu = float(net @ axis[mask] / net.sum())
    return mu, int(net.sum())


def profiles(z, centers):
    profiles = []
    for x in centers:
        p = slice_z(z, x)
        profiles.append(smooth(p, 2.6) - smooth(p, 17))
    return np.array(profiles)


def alignment(template, observed, band, gain):
    mask = (Z >= band[0]) & (Z <= band[1])
    middle = 54. if band[0] < 55 else 66.
    y, t = Z[mask], template[:, mask]
    norm = np.linalg.norm(t, axis=1)
    valid = (norm > 0) & (np.linalg.norm(observed[:, mask], axis=1) > 0)
    if valid.sum() < 3:
        return None
    shifts = np.arange(-2.5, 2.501, .015)
    scores = []
    for d in shifts:
        at = y / (1 + d / middle) if gain else y - d
        sample = np.array([np.interp(at, Z, p) for p in observed])
        scores.append((sample * t).sum(1) / np.maximum(norm * np.linalg.norm(sample, axis=1), 1.e-12))
    scores = np.asarray(scores)[:, valid]
    avg = scores.mean(axis=1)

    def best(v):
        i = int(np.argmax(v))
        if i == 0 or i == len(v) - 1:
            return float(shifts[i])
        denom = v[i-1] - 2*v[i] + v[i+1]
        delta = .5 * (v[i-1] - v[i+1]) / denom if denom else 0
        return float(shifts[i] + .015 * delta)

    shift = best(avg)
    excluded = abs(shifts - shift) > .40
    margin = float(avg.max() - avg[excluded].max())
    jack = [best((scores.sum(1) - s) / (scores.shape[1] - 1)) for s in scores.T]
    scatter = math.sqrt(len(jack) - 1) * float(np.std(jack))
    return {"value": 1 + shift / middle if gain else shift, "shift": shift,
            "score": float(avg.max()), "margin": margin, "jack_z": scatter}


def fit_runs(runs, ref_num, catalog):
    if ref_num not in runs or not runs[ref_num]["data"]:
        raise ValueError("The selected reference run must have a complete PID export")
    ref = runs[ref_num]["data"]
    ids = FIT + XE + UPPER
    pos = {i: q_position(ref["q"], catalog[i]) for i in ids}
    x0 = {i: pos[i][0] for i in ids}
    z_anchor, strength = centroid(ref["z"], x0["M78"], 54.)
    if z_anchor is None or strength < 80 or abs(z_anchor - 54.) > .45 or pos["M78"][2] < 80:
        raise ValueError("Reference run does not resolve the known 135Xe peak near Z=54")
    absolute = 54. / z_anchor
    bands = [(FIT, (49., 61.)), (UPPER, (63., 71.))]
    templates = [profiles(ref["z"], [x0[i] for i in group]) for group, _ in bands]
    for n, run in runs.items():
        if not run["data"]:
            continue
        a, b = run["data"]["z"], run["data"]["q"]
        run.update(z_counts=int(a.sum()), q_counts=int(b.sum()))
        if not a.any() or not b.any():
            run.update(status="empty" if not a.any() and not b.any() else "review",
                       reason="Empty PID records" if not a.any() and not b.any() else "Empty Z or Q record")
            continue
        matches = [(i, q_position(b, catalog[i])) for i in FIT + XE]
        offsets = [(p[0]-x0[i], p[1]-pos[i][1]) for i, p in matches if min(p[2], pos[i][2]) >= 10]
        if len(offsets) < 4:
            run["reason"] = "Fewer than four populated Q reference windows"
            continue
        dx, dq = map(float, np.median(offsets, axis=0))
        run.update(dx=dx, dq=dq, q_windows=len(offsets))
        fits = []
        for template, (group, band) in zip(templates, bands):
            obs = profiles(a, [x0[i] + dx for i in group])
            fits.append([alignment(template, obs, band, model) for model in (True, False)])
        central, additive = fits[0]
        upper, offset_upper = fits[1]
        if not central or not additive or central["score"] < .5 or central["margin"] < .10 or abs(central["shift"]) > 2.45:
            run["reason"] = "Central-band fit is weak, ambiguous or at the search boundary"
            continue
        relative = 1. if n == ref_num else central["value"]
        g = relative * absolute
        check = [centroid(a, x0[i] + dx, 54. / g) for i in XE]
        residual_gain = 66. * (upper["value"] / relative - 1) if upper else None
        residual_offset = offset_upper["value"] - additive["value"] if offset_upper else None
        run.update(gain=g, relative_gain=relative, gain_jack_z=central["jack_z"],
                   fit_r=central["score"], fit_margin=central["margin"],
                   upper_r=upper["score"] if upper else None, upper_res=residual_gain, offset_res=residual_offset,
                   offset_fit=additive["value"], xe135=check[0][0], xe136=check[1][0],
                   xe135_n=check[0][1], xe136_n=check[1][1], xe_x=[x0[i] + dx for i in XE])
        issues = []
        if min(check[0][1]/80, check[1][1]/40) < 1:
            issues.append("low Xe statistics")
        if central["score"] < .8:
            issues.append("weak central template")
        if not upper or upper["score"] < .5 or abs(residual_gain) > .15:
            issues.append("upper-band check weak or discrepant")
        if any(mu is None or abs(mu*g - 54) > .22 for mu, _ in check):
            issues.append("Xe centroid check")
        run.update(status="provisional" if issues else "accepted", reason=", ".join(issues))
    return {"run": ref_num, "anchor": z_anchor, "absolute": absolute, "strength": strength}


def rebin_z(h, gain, edges):
    # Within each original bin use uniform density. Round the cumulative count
    # in each A/q column, so adjacent-bin rounding never changes its total.
    u = np.clip((edges/gain - 45.) / DZ, 0, h.shape[0])
    i = np.floor(u).astype(int)
    cdf = np.vstack([np.zeros(h.shape[1], dtype=np.int64), np.cumsum(h, axis=0)])
    rebinned_cdf = cdf[i] + (u-i)[:,None] * (cdf[np.minimum(i+1,h.shape[0])] - cdf[i])
    result = np.diff(np.floor(rebinned_cdf+.5).astype(np.int64), axis=0)
    if result.min() < 0 or not np.array_equal(h.sum(0), result.sum(0)):
        raise ValueError("Z rebinning failed the per-A/q count check")
    return result


def write_spc(path, label, z, q, edges):
    output = []
    stamp = datetime.now(timezone.utc).strftime("%a %b %d %H:%M:%S %Y")
    for name, a, param, limits in [(f"arisPID.Zcal_vs_AoQ.{label}", z, "PID.Z", (edges[0], edges[-1])),
                                   (f"arisPID.Q.:.AoQ.{label}", q, "PID.Q", (20.,80.))]:
        if a.max() > 2**32-1:
            raise OverflowError("bin count exceeds the native long channel range")
        header = [f'"{name}" ({a.shape[1]} {a.shape[0]})',stamp,' 3','2 long ',
                  f'("PID.AoQ" "{param}")',f'(2.3 2.8) ({limits[0]:.9g} {limits[1]:.9g})','-'*44]
        iy,ix = np.nonzero(a)
        output.extend(header)
        output.extend(f"({x} {y}) {v}" for x,y,v in zip(ix,iy,a[iy,ix]))
        output.append("(-1 -1) -1")
    atomic_write(path, ("\n".join(output)+"\n").encode("ascii"))


def local_peaks(counts, axis, *, target_box=None):
    def blurred(a, sx, sy):
        return np.apply_along_axis(lambda v: smooth(v, sy), 0,
                                   np.apply_along_axis(lambda v: smooth(v, sx), 1, a))
    s = blurred(counts, 1.35, 3.8)
    bg = blurred(counts, 6., 15.)
    strength = s - bg
    local = np.ones(s.shape, bool)
    for di in range(-4, 5):
        for dj in range(-2, 3):
            if di or dj:
                local &= s >= np.roll(s, (di, dj), axis=(0, 1))
    local[:6] = local[-6:] = False
    local[:, :4] = local[:, -4:] = False
    min_score = 4.
    if target_box is not None:
        x0, x1, z0, z1 = target_box
        local &= ((axis >= z0) & (axis <= z1))[:, None] & ((X >= x0) & (X <= x1))
        min_score = 3.
    iy, ix = np.nonzero(local & (s > 1.) & (strength > .65) & (strength > .25*s))
    order = np.argsort(-strength[iy, ix])
    peaks = []
    for i, j in zip(iy[order], ix[order]):
        a, z = X[j], axis[i]
        if any(abs(p["a"]-a)<.002 and ((p["a"]-a)/.0018)**2+((p["z"]-z)/.38)**2 < 1 for p in peaks):
            continue
        ys = np.flatnonzero(abs(axis-z) <= .255)
        xs = np.flatnonzero(abs(X-a) <= .0016)
        values = counts[np.ix_(ys,xs)]
        core = int(values.sum())
        # A local-density maximum above a broad background, not a fitted isotope yield.
        excess = core - bg[i,j]*values.size
        if core < 50 or excess < min_score*math.sqrt(max(core,1)):
            continue
        weights = np.maximum(values - bg[i,j]*.65, 0)
        if not weights.sum():
            continue
        peaks.append({"a":float(weights.sum(0) @ X[xs]/weights.sum()),
                      "z":float(weights.sum(1) @ axis[ys]/weights.sum()),
                      "core":core,"ions":[]})
        if target_box is not None:
            peaks[-1]["locatorScore"] = float(excess / math.sqrt(core))
    if target_box is not None:
        return [p for p in peaks if in_box(p, target_box)]
    peaks.sort(key=lambda p:(p["a"],p["z"]))
    for i, p in enumerate(peaks,1):
        p["id"] = f"Z{i:03d}"
    return peaks


def assignments(z, q, axis, catalog):
    peaks = local_peaks(z, axis)
    qgroups = []
    for r in catalog.values():
        a, y, entries = q_position(q, r)
        center = abs(X - a) <= .0016
        ys = abs(Q - y) <= .35
        side = (abs(X - a) > .0030) & (abs(X - a) < .0050)
        core = int(q[np.ix_(ys, center)].sum())
        background = q[np.ix_(ys, side)].sum() * center.sum() / max(1, side.sum())
        seen = bool(core >= 25 and core - background >= 3*math.sqrt(max(core+background,1)))
        prior_ions = [r[k] for k in ("bare","h_like","he_like") if r[k]]
        prior_ions += [v["ion"] for v in r["nominal"]]
        entry = {"id":r["id"],"a":a,"q":y,"seen":seen,"entries":entries,
                 "bare":r["bare"],"priorIons":prior_ions,"status":r["status"],"links":[]}
        qgroups.append(entry)
        if not seen:
            continue
        candidates = []
        if r["physq"] is not None:
            for retained, field in enumerate(["bare","h_like","he_like"]):
                if not r[field]:
                    continue
                rank = ("reference" if r["status"] in ("cut","gamma") else
                        "supported" if r["status"]=="zmatch" else "candidate") if not retained else "alternative"
                candidates.append((r[field], int(r["physq"])+retained, retained, rank))
        for v in r["nominal"]:
            candidates.append((v["ion"],int(v["z"]),int(v["z"])-int(v["q"]),"nominal"))
        for ion, proton, retained, rank in candidates:
            nearby = sorted([(((p["a"]-a)/.00165)**2+((p["z"]-proton)/.35)**2, p["id"], p)
                             for p in peaks if abs(p["a"]-a) <= .0021 and abs(p["z"]-proton) <= .42],
                            key=lambda item:item[0])
            if not nearby or nearby[0][0] > 1.55:
                continue
            # If two measured maxima fit about equally well, preserve both possible links.
            for cost, pid, p in nearby:
                if cost > min(1.55,nearby[0][0]+.16):
                    break
                item = {"ion":ion,"group":r["id"],"state":retained,"rank":rank,
                        "expectedZ":proton,"prior":r["status"],"dx":p["a"]-a,
                        "dz":p["z"]-proton,"multiplePeaks":sum(t[0]<=min(1.55,nearby[0][0]+.16) for t in nearby)>1}
                p["ions"].append(item)
                entry["links"].append({"peak":pid,"ion":ion,"state":retained,"rank":rank})
    priority = {key:i for i,key in enumerate(["reference","supported","candidate","alternative","nominal"])}
    for p in peaks:
        p["ions"].sort(key=lambda v:(priority[v["rank"]],abs(v["dz"]),abs(v["dx"]),v["ion"]))
    return peaks, qgroups


def packed(a):
    """Sparse row-major delta indices and counts encoded as unsigned base-128 integers."""
    indices = np.flatnonzero(a)
    if a.max() > 2**32-1:
        raise OverflowError("browser histogram exceeds Uint32")
    buffer = bytearray()
    prev = -1
    for i, count in zip(indices.tolist(), a.ravel()[indices].tolist()):
        for value in (i-prev, count):
            while value >= 128:
                buffer.append((value & 127) | 128)
                value >>= 7
            buffer.append(value)
        prev = i
    return base64.b64encode(buffer).decode("ascii")


def display_entry(label, key, z, q, corrected, info):
    return {"label":label,"key":key,"zr":packed(z),"q":packed(q),
            "zc":packed(corrected) if corrected is not None else None,"info":info}


def table_cell(value):
    if isinstance(value, float):
        return f"{value:.8g}" if np.isfinite(value) else ""
    return "" if value is None else str(value)


def write_table(path, header, rows, comments):
    lines = ["# "+line for line in comments] + ["\t".join(header)]
    lines += ["\t".join(map(table_cell, row)) for row in rows]
    atomic_write(path, ("\n".join(lines)+"\n").encode("utf8"))


def merged_z(out, dataset, edges):
    tag = dataset["key"]
    lo, hi = (float(f"{n:.9g}") for n in (edges[0],edges[-1]))
    pair, _ = read_spc(out/dataset["info"]["spc"],
                       names={f"arisPID.Zcal_vs_AoQ.{tag}":"z",f"arisPID.Q.:.AoQ.{tag}":"q"},
                       dims={**DIMS,"z":(len(X),len(edges)-1)}, bounds={**BOUNDS,"z":(2.3,2.8,lo,hi)})
    if any(int(pair[k].sum()) != dataset["info"][k+"_counts"] for k in ("z","q")):
        raise ValueError(f"Merged {tag} spectrum and saved calibration totals differ")
    return pair["z"]


def measure_blob_integrals(out, peaks, sums, runs, edges):
    hist = merged_z(out,next(d for d in sums if d["key"]=="sum"),edges)
    gates = make_gates(hist,X,(edges[1:]+edges[:-1])/2,peaks)
    by_run = {}
    for d in runs:
        h,_ = read_run_figure_data(out,d["info"],edges)
        n = integrate(h,gates)
        d["sigmaCounts"] = n.tolist()
        by_run[d["info"]["n"]] = n
    for d in sums:
        h = hist if d["key"]=="sum" else merged_z(out,d,edges)
        n = integrate(h,gates)
        if not np.array_equal(n,sum(by_run[r] for r in d["info"]["runs"])):
            raise ValueError(f"Blob integrals from individual runs differ from the {d['key']} spectrum")
        d["sigmaCounts"] = n.tolist()


def add_blob_integrals(out, peaks, datasets, edges, *, reuse_saved=False):
    sums = [d for d in datasets if "runs" in d["info"]]
    runs = [d for d in datasets if d["info"].get("n") is not None and d.get("zc") is not None]
    # Relabel a saved calibration using the same gates and measured counts.
    # Older maps without integrals can recover them from their calibrated spectra.
    if not (reuse_saved and all("sigmaGate" in p for p in peaks)
            and all(len(d.get("sigmaCounts", [])) == len(peaks) for d in sums+runs)):
        measure_blob_integrals(out,peaks,sums,runs,edges)

    common = ["dataset","run","status","peak","band","ion_hypotheses","Aq","Zcal"]
    count_header = [f"{kind}_{k}sigma" for kind in ("gross","exclusive") for k in (1,2,3)]
    notes = [
        "Cumulative integer counts on the calibrated Z vs A/q spectrum. One row per measured peak per dataset, including open peaks.",
        "The accepted-run sum defines fixed centers and correlated Gaussian widths for every run. The fit includes a local constant background.",
        "A calibrated histogram bin contributes its whole measured content if its center has squared Mahalanobis distance <= 1, 4 or 9.",
        "Gross counts include local background and shared bins. Exclusive counts assign each shared bin once, to the peak at the smallest standardized distance (peak-ID order breaks exact ties).",
        "2-D Gaussian containment at these radii is 39.35%, 86.47% and 98.89%. Counts are cumulative and have no background, efficiency or containment correction.",
        "The sum dataset contains accepted runs. The all dataset also includes provisional runs. Gates and peak IDs are shared across these datasets."]
    def rows(entries, include_geometry):
        for d in entries:
            for p,n in zip(peaks,d["sigmaCounts"]):
                g = p["sigmaGate"]
                row = [d["key"],d["info"].get("n"),d["info"]["status"],p["id"],
                       "upper" if "upperGroups" in p else "other",
                       " / ".join(dict.fromkeys(i["ion"] for i in p["ions"])) or "open",
                       repr(p["a"]),repr(p["z"]),*n]
                if include_geometry:
                    row += [repr(g["sx"]),repr(g["sz"]),repr(g["rho"]),
                            "neighbor resolution" if g["donors"] else "local fit",
                            " / ".join(g["flags"]) or "ok",",".join(g["donors"]),
                            g["fitBins"],g["deviancePerDof"]]
                yield row
    write_table(out/"blob_sigma_integrals.txt",common+count_header+
                ["sigma_Aq","sigma_Z","rho","width_source","fit_flags","donor_peaks","fit_bins","fit_deviance_per_dof"],
                rows(sums,True),notes+[
                    "The fit center is fixed at the measured peak center. Cells closer to another maximum in the local fitting metric (0.0016 A/q, 0.25 Z) are omitted from the fit.",
                    "For a weak, bounded or nonconverged fit, the gate uses median widths and correlation from up to eight nearby well-constrained peaks with >= 200 core counts, using distance scales 0.025 A/q and 2 Z. Fit diagnostics describe the original local fit."])
    write_table(out/"blob_sigma_by_run.txt",common+count_header,rows(runs,False),notes+[
                "The shared widths, correlations, diagnostics and donor peak IDs are in blob_sigma_integrals.txt."])


def write_assignment_tables(out, peaks, groups, ame):
    write_table(out/"z_peak_assignments.txt",["peak","Aq","Zcal","rectangular_core_counts","ion","Q_group","electrons","support","dAq","dZ","multiple_Z_peaks"],
                ([p["id"],p["a"],p["z"],p["core"],v.get("ion"),v.get("group"),v.get("state"),v.get("rank","unassigned"),
                  v.get("dx"),v.get("dz"),v.get("multiplePeaks")] for p in peaks for v in p["ions"] or [{}]),
                ["Measured local maxima in the accepted sum. Repeated rows are alternative matches to the same peak.",
                 "For upper candidates dAq is measured minus nominal A/q. Other catalog matches use the measured Q-group A/q.",
                 "See upper_band_pid.txt for all compatible upper Q groups. A shared A/q slice is not event-by-event coincidence."])
    qgroups={g["id"]:g for g in groups}
    masses={str(a)+s:(m,u,e) for _,a,s,m,u,e in ame["rows"]}
    rows=[]
    for p in peaks:
        if "upperGroups" not in p:
            continue
        for v in p["ions"] or [{}]:
            ion=v.get("ion","")
            m,u,est=masses.get(re.sub(r"\d+\+$","",ion),("","",""))
            q=v["expectedZ"]-v["state"] if ion else None
            gids=p["upperGroups"]
            rows.append([p["id"],p["a"],p["z"],p["core"],ion,q,v.get("state"),v.get("dx"),v.get("dz"),
                         ",".join(gids),",".join(f"{qgroups[g]['q']:.3f}" for g in gids),
                         ",".join(f"{qgroups[g]['q']-q:+.3f}" for g in gids) if ion else "",
                         "estimated (#)" if est else "experimental" if m else "",m,u,p.get("upperReason","")])
    covered={g for p in peaks for g in p.get("upperGroups",[])}
    missing=[g for g in sorted(qgroups) if g.startswith("H") and qgroups[g]["seen"] and g not in covered]
    write_table(out/"upper_band_pid.txt",["peak","measured_Aq","calibrated_Z","core_counts","nominal_ion","q",
                "retained_electrons","measured_minus_nominal_Aq","Zcal_minus_Z","Q_groups_at_shared_Aq",
                "displayed_Q_in_group_order","displayed_Q_minus_q","AME2026_mass_status","atomic_mass_u","uncertainty_u","open_reason"],
                rows,["Upper-band measured maxima, 2.535 <= A/q <= 2.705 and 62 <= calibrated Z <= 71.5.",
                f"Nominal hypotheses use |dAq| <= {AQ_TOL:.4f}, |dZ| <= {Z_TOL:.2f} and a populated upper Q group within {GROUP_TOL:.4f} A/q.",
                "Each row tests q=Z, Z-1 or Z-2 against an AME2026 entry. Multiple rows per peak are alternatives. Open peaks remain in the inventory.",
                "Displayed Q belongs to a separate histogram. Its offset from each hypothetical q is reported for comparison; absolute upper-band charge calibration is open.",
                "Populated upper Q groups without a resolved Z position at shared A/q: "+(", ".join(missing) or "none")+".",
                "Core counts are gross calibrated-Z bin sums in the peak window and repeat for alternatives."])



def write_figure(path, h, edges, peaks, ame, members=(), *, run=None, color_max=None):
    from io import BytesIO
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(15.4,8.2), dpi=170, facecolor="white")
    fig.subplots_adjust(left=.059,right=.93,top=.79,bottom=.13,wspace=.17)
    axs = fig.subplots(1,2,gridspec_kw={"width_ratios":[1,1.25]})
    cmap = LinearSegmentedColormap.from_list("pid",["#c5dde2","#7cb8c3","#317f9f","#164d78","#102b50"])
    norm = LogNorm(1,max(2,int(h.max()) if color_max is None else color_max))
    image = np.ma.masked_equal(h,0)
    ink = {"reference":"#102d40","supported":"#064d90","candidate":"#77408e","upper":"#583586"}
    counts = int(h.sum())
    title = "Calibrated Z vs A/q"
    if run is None:
        ranges = []
        for n in sorted(r["n"] for r in members):
            if ranges and n == ranges[-1][1] + 1:
                ranges[-1] = (ranges[-1][0], n)
            else:
                ranges.append((n, n))
        selection = "Runs " + ", ".join(str(a) if a == b else f"{a}–{b}" for a,b in ranges)
        if len(selection) > 85:
            selection = f"{len(members)} accepted runs ({ranges[0][0]}–{ranges[-1][1]})"
        caption = ("Labels mark measured density maxima compatible with the earlier Q–A/q catalog. "
                   "Click a peak in the HTML map for alternative charge states and competing assignments.")
    else:
        title += f"   ·   Run {run['n']}"
        selection = f"Z gain {run['gain']:.7f}"
        if run["status"] != "accepted":
            selection += "      ·      Provisional calibration"
        caption = ("Markers give isotope positions from the accepted sum where this run has local counts. "
                   "The axes and counts-per-bin scale are shared across run images.")
    fig.text(.059,.944,title,fontsize=26,color="#152e43",weight="bold")
    fig.text(.059,.896,f"e25024   /   ARIS PID v2      ·      {selection}      ·      {counts:,} Z counts",
             fontsize=12,color="#385970")
    for ax,bounds,panel_title in zip(axs,[(2.3,2.8,edges[0],edges[-1]),(2.451,2.559,51.65,57.55)],
                               ["Measured spectrum","Xe references and Z-supported candidates"]):
        im=ax.imshow(image,origin="lower",extent=(2.3,2.8,edges[0],edges[-1]),interpolation="nearest",
                     aspect="auto",cmap=cmap,norm=norm,rasterized=True)
        ax.set(xlim=bounds[:2],ylim=bounds[2:],xlabel="PID.AoQ  (A/q)",ylabel="Calibrated PID.Z")
        ax.set_title(panel_title,loc="left",fontsize=14,weight="bold",pad=9,color="#19354d")
        ax.grid(alpha=.14,color="#486980",linewidth=.6)
        ax.tick_params(labelsize=10,colors="#233f55")
        for spine in ax.spines.values():
            spine.set_color("#8296a6")
    from matplotlib.patches import Rectangle
    axs[0].add_patch(Rectangle((2.451,51.65),.108,5.90,fill=False,color="#536e80",lw=.9,ls="--"))
    cb=fig.colorbar(im,cax=fig.add_axes([.941,.21,.011,.48]))
    if color_max is not None:
        ticks = [v for e in range(len(str(color_max))) for v in (10**e,3*10**e) if v < .85*color_max]
        ticks.append(color_max)
        cb.set_ticks(ticks,labels=[str(v) for v in ticks])
    cb.set_label("Counts per bin",fontsize=10);cb.ax.tick_params(labelsize=9)
    fig.legend(handles=[Line2D([],[],ls="",marker="o",markerfacecolor="none",markeredgecolor=c,label=s) for c,s in
                       [(ink["reference"],"Xe reference"),(ink["supported"],"Z-supported candidate"),(ink["candidate"],"A,q candidate")]],
               loc="upper left",bbox_to_anchor=(.053,.882),ncol=3,frameon=False,fontsize=10)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for k,ax in enumerate(axs):
        used=[]
        items=[]
        for p in peaks:
            selected=next((i for i in p["ions"] if i["state"]==0),None)
            if selected is None and p.get("upperGroups") and p["ions"]:
                selected=p["ions"][0]
            if not selected or not(ax.get_xlim()[0]<p["a"]<ax.get_xlim()[1] and ax.get_ylim()[0]<p["z"]<ax.get_ylim()[1]):
                continue
            if k==1 and selected["rank"] not in ("reference","supported"):
                continue
            items.append((p,selected))
        items.sort(key=lambda entry:({"reference":0,"supported":1,"candidate":2}.get(entry[1]["rank"],3),-entry[0]["core"]))
        locs=[ax.transData.transform((p["a"],p["z"])) for p,_ in items]
        for j,(p,ident) in enumerate(items):
            m=re.fullmatch(r"(\d+)([A-Za-z]+)(\d+)\+",ident["ion"])
            if not m:
                continue
            label=r"$^{"+m[1]+r"}\mathrm{"+m[2]+r"}^{"+m[3]+r"+}$"
            if ident["rank"]=="upper" and len(p["ions"])>1:
                label+=" +"+str(len(p["ions"])-1)
            color=ink.get(ident["rank"],ink["candidate"])
            for ox,oy in [(0,7),(0,-16),(13,5),(-15,6),(8,14),(-9,-19),(17,-8),(-19,-8)]:
                text=ax.annotate(label,(p["a"],p["z"]),xytext=(ox,oy),textcoords="offset points",
                                 ha="center",va="baseline",fontsize=10 if k else 8.5,color=color)
                bb=text.get_window_extent(renderer).expanded(1.06,1.09)
                valid=ax.bbox.contains(bb.x0,bb.y0) and ax.bbox.contains(bb.x1,bb.y1) and not any(bb.overlaps(b) for b in used)
                if valid and k==1:
                    valid=not any(bb.contains(*pt) for ii,pt in enumerate(locs) if ii!=j)
                if valid:
                    used.append(bb)
                    text.set_path_effects([patheffects.withStroke(linewidth=2.8,foreground="white")])
                    ax.plot(p["a"],p["z"],"o",ms=4,mfc="none",mec=color,mew=.8)
                    break
                text.remove()
    fig.text(.059,.041,caption,fontsize=10,color="#395769")
    def png():
        output=BytesIO()
        fig.savefig(output,format="png",dpi=170,metadata={
            "Title":title, "Description":f"{counts} Z counts; A/q 2.3 to 2.8; Z {edges[0]:.9g} to {edges[-1]:.9g}; log color limits 1 to {norm.vmax:g}."})
        return output.getvalue()

    # The offline viewer composites its selected guides on the unmarked image.
    # Matplotlib's own axes boxes provide the mapping to the native PNG pixels.
    base_image = png() if run is not None else None
    panels = []
    for ax in axs:
        x,y,w,hfrac = ax.get_position().bounds
        panels.append({"rect":[x,1-y-hfrac,w,hfrac],"box":[*ax.get_xlim(),*ax.get_ylim()]})
        default_artists(ax,ame)
    fig.text(.059,.014,"AME2026   ·   Fully stripped   ·   Nominal A/q   ·   Stepped measured-mass limit   ·   A = 135 isobar   ◆  experimental   ◇  estimated (#)",
             fontsize=9,color=ame["colors"][0])
    atomic_write(path,png())
    plt.close(fig)
    return base_image, panels


def read_run_figure_data(out, run, edges):
    tag = f"run{run['n']:04d}"
    path = out/"spectra"/f"run-{run['n']:04d}_zcal_pid.spc"
    names = {f"arisPID.Zcal_vs_AoQ.{tag}":"z", f"arisPID.Q.:.AoQ.{tag}":"q"}
    # Compare against the precision used by write_spc for the physical axis edges.
    low, high = (float(f"{v:.9g}") for v in (edges[0], edges[-1]))
    pair, digest = read_spc(path, names=names, dims={**DIMS,"z":(len(X),len(edges)-1)},
                            bounds={**BOUNDS,"z":(2.3,2.8,low,high)})
    if int(pair["z"].sum()) != run["z_counts"] or int(pair["q"].sum()) != run["q_counts"]:
        raise ValueError(f"{path.name} count totals differ from the calibration report")
    return pair["z"], digest


def web_template(name):
    template = (HERE/name).read_text(encoding="utf8")
    return template.replace("__AME_STYLE__",(HERE/"ame_overlay.css").read_text(encoding="utf8")).replace(
        "__AME_CONTROLS__",(HERE/"ame_controls.html").read_text(encoding="utf8")).replace(
        "__AME_SCRIPT__",(HERE/"ame_overlay.js").read_text(encoding="utf8"))


def safe_json(value):
    return json.dumps(value,ensure_ascii=True,allow_nan=False,separators=(",",":")).replace("<","\\u003c")


def write_map(out, data, *, counts=None, reference_map=REFERENCE_MAP):
    lo, hi, ny = data["zEdges"]
    edges = np.linspace(lo, hi, ny+1)
    right_feature = None
    if not any(in_box(p, TB_RIGHT) for p in data["peaks"]):
        if counts is None:
            accepted = next(d for d in data["datasets"] if d["key"] == "sum")
            counts = merged_z(out, accepted, edges)
        targeted = local_peaks(counts, (edges[1:]+edges[:-1])/2, target_box=TB_RIGHT)
        if len(targeted) == 1:
            right_feature = targeted[0]
    data["upperWindows"] = window_choices(data["peaks"], data["qgroups"], data["ame"], right_feature)
    try:
        relative = os.path.relpath(reference_map.resolve().parent, out.resolve())
        data["referenceBase"] = quote(Path(relative).as_posix(), safe="/") + "/"
    except ValueError:  # The input and output may be on different Windows drives.
        data.pop("referenceBase", None)
    data["upperFigureAvailable"]=(out/"upper_band_pid.png").is_file()
    page = web_template("z_pid_template.html").replace("__ZPID_PAYLOAD__",safe_json(data))
    atomic_write(out/"aris_z_pid_map_en.html",page.encode("utf8"))


def write_run_viewer(out, edges, peaks, run_info, excluded, ame):
    runs = sorted((r for r in run_info if r.get("gain") is not None and r["n"] not in excluded),
                  key=lambda r:r["n"])
    if not runs:
        raise ValueError("No calibrated runs available for the image viewer")
    # One fixed normalization for the set; read a run at a time for long run lists.
    max_bin = max_upper = 2
    z_centers = (edges[:-1]+edges[1:])/2
    x0,x1,z0,z1 = UPPER_BOX
    upper_bins = np.ix_((z_centers>=z0)&(z_centers<=z1),(X>=x0)&(X<=x1))
    fingerprints = {}
    for run in runs:
        h, digest = read_run_figure_data(out,run,edges)
        fingerprints[run["n"]] = digest
        max_bin = max(max_bin,int(h.max()))
        max_upper = max(max_upper,int(h[upper_bins].max()))

    windows = [(p, np.searchsorted(X,[p["a"]-.0016,p["a"]+.0016],side="left"),
                np.searchsorted(z_centers,[p["z"]-.25,p["z"]+.25],side="left"))
               for p in peaks]
    entries = []
    for run in runs:
        n = run["n"]
        h, digest = read_run_figure_data(out,run,edges)
        if digest != fingerprints[n]:
            raise ValueError(f"Run {n} spectrum changed while preparing the viewer; rebuild after the export completes")
        counts = [int(h[iy:jy,ix:jx].sum()) for p,(ix,jx),(iy,jy) in windows]
        visible = [p for p,count in zip(peaks,counts) if count and p["ions"]]
        path = out/"run_images"/f"run-{n:04d}_zcal_vs_aoq.png"
        base_image, panels = write_figure(path,h,edges,visible,ame,run=run,color_max=max_bin)
        upper_path = out/"run_images"/f"run-{n:04d}_upper_pid.png"
        upper_base, upper_panels = write_upper_figure(upper_path,h,edges,[p for p,count in zip(peaks,counts) if count and "upperGroups" in p],
                                                       ame,atomic_write,run=run,color_max=max_upper)
        entries.append({"n":n,"filename":path.name,"status":run["status"],"reason":run.get("reason",""),
                        "xe135":run.get("xe135_cal"),"xe136":run.get("xe136_cal"),
                        "counts":counts,"base":base64.b64encode(base_image).decode("ascii"),
                        "upper":{"filename":upper_path.name,"base":base64.b64encode(upper_base).decode("ascii"),
                                 "image":base64.b64encode(upper_path.read_bytes()).decode("ascii")},
                        "image":base64.b64encode(path.read_bytes()).decode("ascii")})
    gallery_peaks=[{"id":p["id"],"a":p["a"],"z":p["z"],"ions":[{"ion":i["ion"],"state":i["state"]} for i in p["ions"]]} for p in peaks]
    payload = safe_json({"runs":entries,"panels":panels,"upperPanels":upper_panels,"ame":ame,"peaks":gallery_peaks})
    template = web_template("run_viewer_template.html")
    atomic_write(out/"viewer.html",template.replace("__RUN_IMAGES__",payload).encode("utf8"))
    print(f"{len(entries)} runs with overview and upper-band PNGs in {out/'run_images'}; viewer: {out/'viewer.html'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE.parent/"pid_by_run")
    parser.add_argument("--reference-map", type=Path, default=REFERENCE_MAP)
    parser.add_argument("--reference-run", type=int, default=45)
    parser.add_argument("--output", type=Path, default=HERE/"results")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--figure", action="store_true", help="Also render the summed PNG, run PNGs and viewer.html (requires Matplotlib)")
    mode.add_argument("--viewer-only", action="store_true", help="Render run PNGs and viewer.html from the saved calibration outputs (requires Matplotlib)")
    mode.add_argument("--refresh-maps", action="store_true", help="Refresh both maps and all PNGs from the saved calibration without replaying runs")
    mode.add_argument("--integrals-only", action="store_true", help="Recompute blob gates, count tables and the interactive map from the calibrated spectra")
    mode.add_argument("--map-only", action="store_true", help="Update the interactive PID map and matching-window choices from the saved calibration")
    args = parser.parse_args()
    excluded = sorted(set(map(int,(HERE.parent/"isom_skip_runs.txt").read_text("ascii").split())))
    if args.viewer_only or args.refresh_maps or args.integrals_only or args.map_only:
        saved = embedded((args.output/"aris_z_pid_map_en.html").read_text(encoding="utf8"),"data")
        if saved["excluded"] != excluded or any(r["n"] in excluded for r in saved["runs"]):
            raise ValueError("Run exclusions changed. Rebuild the calibrated spectra with --figure.")
        lo,hi,ny = saved["zEdges"]
        edges = np.linspace(lo,hi,ny+1)
        if args.map_only:
            write_map(args.output, saved, reference_map=args.reference_map)
            print(f"Updated {args.output/'aris_z_pid_map_en.html'}")
            return
        if args.integrals_only:
            add_blob_integrals(args.output,saved["peaks"],saved["datasets"],edges)
            write_map(args.output,saved,reference_map=args.reference_map)
            return
        original = base64.b64decode(saved["referenceHtml"]).decode("utf8")
        ame = build_overlay(embedded(original,"ame-data"),saved["peaks"])
        saved["upper"] = assign_upper(saved["peaks"],saved["qgroups"],ame)
        if args.refresh_maps:
            merged = next(d for d in saved["datasets"] if d["key"]=="sum")
            counts = merged_z(args.output,merged,edges)
            members = [r for r in saved["runs"] if r["n"] in merged["info"]["runs"]]
            write_figure(args.output/"aris_z_pid_labeled.png",counts,edges,saved["peaks"],ame,members)
            write_upper_figure(args.output/"upper_band_pid.png",counts,edges,saved["peaks"],ame,atomic_write)
            write_assignment_tables(args.output,saved["peaks"],saved["qgroups"],ame)
            add_blob_integrals(args.output,saved["peaks"],saved["datasets"],edges,reuse_saved=True)
            saved["ame"] = ame
            write_map(args.output,saved,counts=counts,reference_map=args.reference_map)
        write_run_viewer(args.output,edges,saved["peaks"],saved["runs"],excluded,ame)
        return
    original = args.reference_map.read_text(encoding="utf8")
    catalog = {r["id"]:r for r in embedded(original,"peaks")}
    runs = load_runs(args.input, excluded)
    anchor = fit_runs(runs, args.reference_run, catalog)
    fitted = [r for r in runs.values() if "gain" in r]
    accepted = [r for r in fitted if r["status"] == "accepted"]
    if not accepted:
        raise ValueError("No run passed the calibration quality checks")
    lo_i = min(0,math.floor(min(45*r["gain"]-45 for r in fitted)/DZ))
    hi_i = max(1000,math.ceil(max(80*r["gain"]-45 for r in fitted)/DZ))
    edges = 45 + np.arange(lo_i,hi_i+1)*DZ
    axis = (edges[1:]+edges[:-1])/2
    out = args.output
    run_header = ["n","status","z_counts","q_counts","gain","relative_gain","gain_jack_z","dx","dq","q_windows",
                  "fit_r","fit_margin","upper_r","upper_res","offset_res","xe135","xe135_cal","xe135_n",
                  "xe136","xe136_cal","xe136_n","reason","files","sha256"]
    views, run_info = [], []
    sets = {"sum": [np.zeros((1000,800),np.int64),np.zeros((800,800),np.int64),np.zeros((len(axis),800),np.int64)],
            "all": [np.zeros((1000,800),np.int64),np.zeros((800,800),np.int64),np.zeros((len(axis),800),np.int64)]}
    for n, run in runs.items():
        if not run["data"]:
            run_info.append({k:v for k,v in run.items() if k!="data"})
            continue
        a, b = run["data"]["z"], run["data"]["q"]
        calibrated = None
        if "gain" in run:
            calibrated = rebin_z(a, run["gain"], edges)
            for i,key in enumerate(["xe135","xe136"]):
                if run[key] is not None:
                    run[key+"_cal"] = centroid(calibrated,run["xe_x"][i],54.,axis)[0]
            write_spc(out/"spectra"/f"run-{n:04d}_zcal_pid.spc",f"run{n:04d}",calibrated,b,edges)
            for k in (["all","sum"] if run["status"]=="accepted" else ["all"]):
                for target, source in zip(sets[k],(a,b,calibrated)):
                    target += source
        info = {k:v for k,v in run.items() if k!="data"}
        run_info.append(info)
        views.append(display_entry(f"Run {n}","r"+str(n),a,b,calibrated,info))
    peaks, qgroups = assignments(sets["sum"][2], sets["sum"][1], axis, catalog)
    ame = build_overlay(embedded(original,"ame-data"),peaks)
    upper_info = assign_upper(peaks,qgroups,ame)
    if args.figure:
        write_figure(out/"aris_z_pid_labeled.png",sets["sum"][2],edges,peaks,ame,accepted)
        write_upper_figure(out/"upper_band_pid.png",sets["sum"][2],edges,peaks,ame,atomic_write)
    aggregated = []
    for k, members, label, fname in [("sum",accepted,"Accepted runs","merged_zcal_pid.spc"),
                                     ("all",fitted,"Accepted + provisional","merged_with_provisional_zcal_pid.spc")]:
        if k=="all" and len(fitted)==len(accepted):
            continue
        a,b,calibrated = sets[k]
        info = {"n":None,"runs":[r["n"] for r in members],"z_counts":int(a.sum()),"q_counts":int(b.sum()),
                "status":label,"spc":fname}
        write_spc(out/fname,k,calibrated,b,edges)
        aggregated.append(display_entry(label,k,a,b,calibrated,info))
    calibration_notes = [
        "Z_cal = gain * Z_input. Fits are relative to run "+str(args.reference_run)+"; its 135Xe reference is anchored to Z=54.",
        "gain_jack_z is leave-one-A/q-window-out scatter (jackknife SE at Z=54); it excludes common anchor and model systematics.",
        "dx and dq are run minus reference Q-map window centroids. A/q and Q are kept on their measured scales.",
        "upper_res and offset_res are independent upper-band residual shifts in Z units for gain and additive models.",
        "xe135_cal and xe136_cal are remeasured from the corrected histograms. Net window counts are diagnostics, not gated ion yields.",
        "Only accepted runs enter merged_zcal_pid.spc. All complete segments present for each included run are summed.",
        "Excluded before reading any spectrum: "+", ".join(map(str,excluded))]
    write_table(out/"run_z_calibration.txt", run_header,
                ([(";".join(r[k]) if k in ("files","sha256") else r.get(k)) for k in run_header] for r in run_info),calibration_notes)
    write_assignment_tables(out,peaks,qgroups,ame)
    ions = {re.match(r"\d+[A-Za-z]+", ion)[0] for qg in qgroups for ion in qg["priorIons"]}
    mass = {str(row[1])+row[2]:row[3:6] for row in ame["rows"] if str(row[1])+row[2] in ions}
    data = {"anchor":anchor, "excluded":excluded, "zEdges":[float(edges[0]),float(edges[-1]),len(axis)], "runs":run_info,
            "mass":mass,"ameEdition":ame["edition"],"ame":ame,"upper":upper_info,
            "datasets":aggregated+views,"peaks":peaks,"qgroups":qgroups,"isomers":embedded(original,"isomer-data")["gates"],
            "referenceHtml":base64.b64encode(original.encode("utf8")).decode("ascii")}
    add_blob_integrals(out,peaks,data["datasets"],edges)
    write_map(out,data,counts=sets["sum"][2],reference_map=args.reference_map)
    if args.figure:
        write_run_viewer(out,edges,peaks,run_info,excluded,ame)
    print("run  status           Z counts      gain       135Xe raw -> cal       136Xe raw -> cal")
    for r in run_info:
        print(f'{r["n"]:3}  {r["status"]:15} {r.get("z_counts",0):8}   '+
              ("  ".join(table_cell(r.get(k)) for k in ["gain","xe135","xe135_cal","xe136","xe136_cal"]) if "gain" in r else r["reason"]))
    print(f"Accepted {[r['n'] for r in accepted]}; {int(sets['sum'][2].sum())} Z counts, {int(sets['sum'][1].sum())} Q counts")
    print(f"{len(peaks)} resolved density maxima; {sum(bool(p['ions']) for p in peaks)} with at least one candidate")
    print(out/"aris_z_pid_map_en.html")


if __name__ == "__main__":
    main()
