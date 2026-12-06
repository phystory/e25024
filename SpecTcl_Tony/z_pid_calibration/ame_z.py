"""Project the Q-map AME snapshot onto calibrated nuclear Z versus displayed A/q."""
from collections import defaultdict
import math


STATE_NAMES = ["Fully stripped", "H-like", "He-like"]
STATE_COLORS = ["#ad430e", "#763f98", "#007665"]
# These are the same peak-core windows used for the calibrated-Z peak readout.
CORE_X = .0016
CORE_Z = .25


def project_x(a, z, electrons, scale):
    q = z - electrons
    if q <= 0:
        return None
    ratio = a / q
    if scale == "nominal":
        return ratio
    # Local horizontal fit and its original Q-map validity domain. The Q ordinate
    # is used only to enforce that domain; the ordinate of this plot is nuclear Z.
    u, v = (ratio - 2.5)/.1, (q - 54)/8
    x = 2.50086 + .11127364*u + .00070797*v - .00044095*u*u - .00076146*u*v - .00034345*v*v
    if not 2.397 <= x <= 2.653:
        return None
    t = (x - 2.50086)/.1
    b, c = 11.22322 - .46724*t, 54 - q - 2.24928*t - .02969*t*t
    disc = b*b + 4*.77219*c
    if disc < 0:
        return None
    displayed_q = 53.03323 - 16*c/(b + math.sqrt(disc))
    return x if 50 <= displayed_q <= 62.4 else None


def clear_segments(x1, z1, x2, z2, peaks):
    """Keep portions of a horizontal or vertical boundary outside every measured core."""
    vertical = x1 == x2
    start, stop = (z1, z2) if vertical else (x1, x2)
    lo, hi = sorted((start, stop))
    cuts = []
    for p in peaks:
        if vertical:
            if abs(x1-p["a"]) > CORE_X:
                continue
            center, radius = p["z"], CORE_Z
        else:
            if abs(z1-p["z"]) > CORE_Z:
                continue
            center, radius = p["a"], CORE_X
        left, right = max(lo, center-radius), min(hi, center+radius)
        if left < right:
            cuts.append((left, right))
    cursor = lo
    for left, right in sorted(cuts) + [(hi, hi)]:
        if left > cursor:
            yield [x1, cursor, x1, left] if vertical else [cursor, z1, left, z1]
        cursor = max(cursor, right)


def build_overlay(table, peaks):
    rows = table["rows"]
    last = {}
    for i, (z, a, _, _, _, estimated) in enumerate(rows):
        if not estimated and (z not in last or a > rows[last[z]][1]):
            last[z] = i
    models = {}
    for scale in ("nominal", "xe"):
        models[scale] = []
        for electrons in range(3):
            positions = [project_x(r[1], r[0], electrons, scale) for r in rows]
            points, lines = [], []
            for z, i in sorted(last.items()):
                x = positions[i]
                next_x = project_x(rows[i][1]+1, z, electrons, scale)
                if x is None or next_x is None:
                    continue
                mid = (x + next_x)/2
                if points:
                    prev_i, prev_x = points[-1]
                    prev_z = rows[prev_i][0]
                    if z == prev_z + 1:
                        split = (z + prev_z)/2
                        for segment in ((prev_x,prev_z,prev_x,split), (prev_x,split,mid,split), (mid,split,mid,z)):
                            lines.extend(clear_segments(*segment, peaks))
                points.append([i, mid])
            models[scale].append({"x":[round(x, 10) if x is not None else None for x in positions],
                                  "limit":points, "segments":lines})
    return {**table, "models":models, "states":STATE_NAMES, "colors":STATE_COLORS}


def default_artists(ax, data):
    """Static PNG default also used by the interactive controls: bare, nominal, A=135."""
    from matplotlib.collections import LineCollection
    model = data["models"]["nominal"][0]
    color = data["colors"][0]
    artists = []
    xlo, xhi = ax.get_xlim()
    zlo, zhi = ax.get_ylim()

    def collection(lines, style):
        visible = [[(x,z),(u,v)] for x,z,u,v in lines
                   if min(x,u)<=xhi and max(x,u)>=xlo and min(z,v)<=zhi and max(z,v)>=zlo]
        strokes = LineCollection(visible,colors=color,linewidths=.85,linestyles=style,zorder=1.65)
        ax.add_collection(strokes,autolim=False)
        artists.append(strokes)

    collection(model["segments"], "solid")
    points = sorted((r[0], model["x"][i], bool(r[5])) for i,r in enumerate(data["rows"])
                    if r[1]==135 and model["x"][i] is not None)
    by_estimate = defaultdict(list)
    for (z,x,est), (v,u,next_est) in zip(points,points[1:]):
        if v==z+1:
            by_estimate[est or next_est].append((x,z,u,v))
    for est,segments in by_estimate.items():
        collection(segments, "dashed" if est else "solid")
    for est in (False,True):
        inside = [(x,z) for z,x,flag in points if flag==est and xlo<=x<=xhi and zlo<=z<=zhi]
        if inside:
            xs, zs = zip(*inside)
            artists.extend(ax.plot(xs,zs,ls="none",marker="D",ms=3.6,mec=color,
                                   mfc="white" if est else color,mew=.8,zorder=1.7))
    return artists
