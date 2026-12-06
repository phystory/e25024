"""Fit elliptical gates on measured PID peaks and integrate unmodified integer bins."""
import numpy as np


def fit_gate(counts, x, z, peak, centers):
    """Poisson fit of a correlated 2-D Gaussian and a constant local background."""
    a0, z0 = peak["a"], peak["z"]
    # The numeric scales condition the fit. Both physical widths are free parameters.
    ax, az = .0016, .25
    ix = np.flatnonzero(abs(x - a0) <= .006)
    iz = np.flatnonzero(abs(z - z0) <= 1.15)
    u, v = np.meshgrid((x[ix] - a0) / ax, (z[iz] - z0) / az)
    radius = u*u + v*v
    keep = np.ones(radius.shape, dtype=bool)
    for da, dz in (centers - [a0, z0]) / [ax, az]:
        if (da or dz) and abs(da) < 14 and abs(dz) < 14:
            keep &= radius <= (u-da)**2 + (v-dz)**2
    y = counts[np.ix_(iz,ix)][keep].astype(float)
    u, v, radius = u[keep], v[keep], radius[keep]
    dx, dz = x[1]-x[0], z[1]-z[0]
    bg = max(.1, float(np.median(y[radius > 6.25])) if np.any(radius > 6.25) else 0.)
    height = max(1., np.percentile(y[radius <= 1.], 80) - bg)
    theta = np.array([np.log(height), 0., 0., 0., np.log(bg)])
    lower = np.array([-12., np.log(.60*dx/ax), np.log(dz/az), -np.arctanh(.93), -14.])
    upper = np.array([np.log(20*(y.max()+1)), np.log(.0045/ax), np.log(.82/az),
                      np.arctanh(.93), np.log(2*(y.max()+1))])

    def model(t):
        p, q = u / np.exp(t[1]), v / np.exp(t[2])
        rho = np.tanh(t[3])
        denom = 1-rho*rho
        d2 = (p*p-2*rho*p*q+q*q)/denom
        signal = np.exp(t[0]-.5*d2)
        background = np.exp(t[4])
        mu = signal + background
        jac = np.column_stack((signal, signal*(p*p-rho*p*q)/denom,
                               signal*(q*q-rho*p*q)/denom, signal*(p*q-rho*d2),
                               np.full_like(signal,background)))
        return mu, jac

    # Damped Fisher scoring with a likelihood-decreasing line search.
    mu, jac = model(theta)
    loss = np.sum(mu-y*np.log(mu))
    converged = False
    for _ in range(80):
        fisher = (jac.T/mu) @ jac
        direction = np.linalg.solve(fisher + np.diag(.0001*np.diag(fisher)+1.e-7),
                                    jac.T @ (y/mu-1))
        direction /= max(1., np.max(abs(direction))/1.2)
        for step in (.9,.45,.225,.1125,.05625,.028125,.0140625,.00703125):
            trial = np.clip(theta + step*direction, lower, upper)
            new_mu, new_jac = model(trial)
            new_loss = np.sum(new_mu-y*np.log(new_mu))
            if new_loss <= loss + 1.e-10:
                break
        else:
            break
        change = np.max(abs(trial-theta))
        improvement = loss-new_loss
        theta, mu, jac, loss = trial, new_mu, new_jac, new_loss
        if change < .0003 or improvement < 1.e-6:
            converged = True
            break
    info = (jac.T/mu) @ jac
    # Flag shapes whose independently fitted width is weakly constrained.
    errors = np.sqrt(np.maximum(0, np.diag(np.linalg.pinv(info, hermitian=True))))
    flags = []
    if not converged:
        flags.append("check convergence")
    if np.any(np.minimum(theta[1:4]-lower[1:4],upper[1:4]-theta[1:4]) < .012):
        flags.append("shape limit")
    if max(errors[1:3]) > .35 or np.exp(theta[0]) <= .2*np.exp(theta[4]):
        flags.append("weak shape")
    positive = y > 0
    dev = 2*(np.sum(mu-y) + np.sum(y[positive]*np.log(y[positive]/mu[positive])))
    return {"sx":float(ax*np.exp(theta[1])), "sz":float(az*np.exp(theta[2])),
            "rho":float(np.tanh(theta[3])), "flags":flags,
            "deviancePerDof":float(dev/max(1,len(y)-5)), "fitBins":len(y)}


def make_gates(counts, x, z, peaks):
    """Return flat bin indices and nested shell numbers, with a shared-bin ownership rule."""
    centers = np.asarray([[p["a"],p["z"]] for p in peaks])
    for p in peaks:
        p["sigmaGate"] = fit_gate(counts,x,z,p,centers)
    donors = [p for p in peaks if not p["sigmaGate"]["flags"] and p["core"] >= 200]
    for p in peaks:
        g = p["sigmaGate"]
        g["donors"] = []
        if g["flags"] and len(donors) >= 3:
            neighbors = sorted(donors,key=lambda d: ((p["a"]-d["a"])/.025)**2
                               + ((p["z"]-d["z"])/2.)**2)[:8]
            # A width at a fitting bound cannot define a reliable individual gate.
            for field in ("sx","sz","rho"):
                g[field] = float(np.median([d["sigmaGate"][field] for d in neighbors]))
            g["donors"] = [d["id"] for d in neighbors]
    owner = np.full(counts.size,-1,dtype=np.int32)
    closest = np.full(counts.size,np.inf)
    gates = []
    for idx, p in enumerate(peaks):
        g = p["sigmaGate"]
        a0, z0, sx, sz, rho = p["a"],p["z"],g["sx"],g["sz"],g["rho"]
        ix = np.flatnonzero(abs(x-a0) <= 3*sx)
        iz = np.flatnonzero(abs(z-z0) <= 3*sz)
        u, v = np.meshgrid((x[ix]-a0)/sx,(z[iz]-z0)/sz)
        d2 = u*u + (v-rho*u)**2/(1-rho*rho)
        rows, cols = np.nonzero(d2 <= 9.)
        distances = d2[rows,cols]
        bins = iz[rows]*len(x) + ix[cols]
        shell = np.searchsorted([1.,4.,9.],distances)
        wins = distances < closest[bins]
        owner[bins[wins]] = idx
        closest[bins[wins]] = distances[wins]
        gates.append((bins,shell))
        if (a0-3*sx < x[0]-(x[1]-x[0])/2 or a0+3*sx > x[-1]+(x[1]-x[0])/2
                or z0-3*sz < z[0]-(z[1]-z[0])/2 or z0+3*sz > z[-1]+(z[1]-z[0])/2):
            g["flags"].append("3sigma reaches axis edge")
    return [(bins,shell,owner[bins]==idx) for idx,(bins,shell) in enumerate(gates)]


def integrate(histogram, gates):
    """Inclusive and uniquely owned counts, each cumulative over 1, 2 and 3 sigma."""
    flat = histogram.ravel()
    totals = np.zeros((len(gates),6),dtype=np.int64)
    for i,(bins,shell,owned) in enumerate(gates):
        values = flat[bins]
        for level in range(3):
            mask = shell <= level
            totals[i,level] = values[mask].sum(dtype=np.int64)
            totals[i,level+3] = values[mask & owned].sum(dtype=np.int64)
    return totals
