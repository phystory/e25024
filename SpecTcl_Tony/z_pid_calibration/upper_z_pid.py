"""Enumerate conditional upper-band assignments on the nominal A/q scale."""
from collections import Counter

UPPER_BOX = (2.535, 2.705, 62., 71.5)
AQ_TOL, Z_TOL, GROUP_TOL = .0020, .42, .0021
MATCH_WINDOWS = (AQ_TOL, .0025, .0030, .0035, .0040)
# Measured A/q and calibrated-Z search regions for the requested Tb pair.
TB_LEFT = (2.6728, 2.6760, 64.36, 64.99)
TB_RIGHT = (2.6776, 2.6830, 64.36, 64.99)


def assign_upper(peaks, groups, ame, *, aq_tol=AQ_TOL):
    """Refresh only the upper-band additions; earlier reference and Q assignments survive."""
    table = {(r[0],r[1]):r for r in ame["rows"]}
    groups_by_id = {g["id"]:g for g in groups}
    high = [g for g in groups if g["id"].startswith("H") and g["seen"]]
    for g in groups:
        g["links"] = [l for l in g["links"] if l["rank"]!="upper"]
    upper = []
    x0,x1,z0,z1 = UPPER_BOX
    for p in peaks:
        p["ions"] = [i for i in p["ions"] if i["rank"]!="upper"]
        if not (x0 <= p["a"] <= x1 and z0 <= p["z"] <= z1):
            continue
        upper.append(p)
        matches = sorted((g for g in high if abs(g["a"]-p["a"])<=GROUP_TOL),
                         key=lambda g:abs(g["a"]-p["a"]))
        p["upperGroups"] = [g["id"] for g in matches]
        proton = round(p["z"])
        dz = p["z"]-proton
        if abs(dz)>Z_TOL:
            p["upperReason"] = "Outside the calibrated Z tolerance"
            continue
        if not matches:
            p["upperReason"] = "No populated upper Q group in the A/q window"
            continue
        for state in range(3):
            charge = proton-state
            mass = round(p["a"]*charge)
            dx = p["a"]-mass/charge
            row = table.get((proton,mass))
            if abs(dx)>aq_tol or row is None:
                continue
            ion = f"{mass}{row[2]}{charge}+"
            existing = next((i for i in p["ions"] if i["ion"]==ion),None)
            if existing is None:
                p["ions"].append({"ion":ion,"group":matches[0]["id"],"groups":p["upperGroups"],
                                  "state":state,"rank":"upper","prior":"upper","expectedZ":proton,
                                  "dx":dx,"dz":dz,"multiplePeaks":False})
            for g in matches:
                if not any(l["peak"]==p["id"] and l["ion"]==ion for l in g["links"]):
                    g["links"].append({"peak":p["id"],"ion":ion,"state":state,"rank":"upper"})
        p["upperReason"] = "" if p["ions"] else "No tabulated isotope within the nominal A/q tolerance"
    supported = [p for p in upper if p["ions"]]
    iso_by_group = Counter(g for p in supported for g in p["upperGroups"])
    return {"box":UPPER_BOX,"aqTol":aq_tol,"zTol":Z_TOL,"groupTol":GROUP_TOL,
            "total":len(upper),"matched":len(supported),"alternatives":sum(len(p["ions"])>1 for p in supported),
            "cases":[sum(any(i["state"]==s for i in p["ions"]) for p in upper) for s in range(3)],
            "numIons":sum(len(p["ions"]) for p in supported),
            "withoutZ":[g for g in sorted(groups_by_id) if g.startswith("H") and groups_by_id[g]["seen"] and not any(g in p["upperGroups"] for p in upper)],
            "qGroupsWithCandidates":len(iso_by_group)}


def in_box(peak, box):
    x0, x1, z0, z1 = box
    return x0 <= peak["a"] <= x1 and z0 <= peak["z"] <= z1


def window_choices(peaks, groups, ame, right_feature):
    """Store display differences from the standard catalog at each nominal half-width."""
    catalog = {p["id"]:p for p in peaks if in_box(p, UPPER_BOX)}
    originals = {g["id"]:g for g in groups if g["id"].startswith("H") and g["seen"]}
    targets = {}
    extra = None
    for box, mass, charge in [(TB_LEFT, 171, 64), (TB_RIGHT, 174, 65)]:
        found = [p for p in catalog.values() if in_box(p, box)]
        if len(found) == 1:
            p = found[0]
        elif not found and box == TB_RIGHT and right_feature is not None:
            extra = dict(right_feature, id="Tb-R", targeted=True)
            p = extra
        else:
            continue
        targets[p["id"]] = {"ion":f"{mass}Tb{charge}+", "dx":p["a"] - mass / charge}

    choices = {}
    for half_width in MATCH_WINDOWS:
        upper = [dict(p) for p in catalog.values()]
        qgroups = {gid:dict(g) for gid,g in originals.items()}
        info = assign_upper(upper, qgroups.values(), ame, aq_tol=half_width)
        trial = None
        if extra:
            trial = dict(extra)
            trial_groups = [dict(g) for g in originals.values()]
            assign_upper([trial], trial_groups, ame, aq_tol=half_width)
            if trial["ions"]:
                for group in trial_groups:
                    qgroups[group["id"]]["links"].extend(link for link in group["links"] if link["peak"] == trial["id"])
            else:
                trial = None
        # Preserve existing labels as the window widens. Both Tb proposals use the same cuts.
        for p in upper + ([trial] if trial else []):
            pid = p["id"]
            standard = {i["ion"] for i in catalog[pid]["ions"]} if pid in catalog else set()
            preferred = targets.get(pid, {}).get("ion")
            def display_order(ion):
                if ion["rank"] != "upper":
                    return 0
                if ion["ion"] == preferred:
                    return 1
                return 2 if ion["ion"] in standard else 3
            p["ions"].sort(key=display_order)
        changes = {p["id"]:{"ions":p["ions"], "upperReason":p["upperReason"]} for p in upper
                   if p["ions"] != catalog[p["id"]]["ions"] or p["upperReason"] != catalog[p["id"]].get("upperReason")}
        links = {gid:g["links"] for gid,g in qgroups.items() if g["links"] != originals[gid]["links"]}
        choices[f"{half_width:.4f}"] = {"peaks":changes, "links":links, "extra":trial, "summary":info}
    return {"choices":choices, "targets":targets}


def write_upper_figure(path,h,edges,peaks,ame,save,*,run=None,color_max=None):
    """Label every resolved peak in the upper-band zoom, including open positions."""
    from io import BytesIO
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap,LogNorm
    from matplotlib import patheffects
    from matplotlib.collections import LineCollection
    x0,x1,z0,z1=UPPER_BOX
    fig,ax=plt.subplots(figsize=(16.8,8.4),dpi=160)
    fig.subplots_adjust(left=.060,right=.932,top=.84,bottom=.115)
    cmap=LinearSegmentedColormap.from_list("upper",["#c5dde2","#7cb8c3","#317f9f","#164d78","#102b50"])
    zcenters=(edges[1:]+edges[:-1])/2
    xcenters=2.3+(np.arange(h.shape[1])+.5)*(.5/h.shape[1])
    local=h[np.ix_((zcenters>=z0)&(zcenters<=z1),(xcenters>=x0)&(xcenters<=x1))]
    im=ax.imshow(np.ma.masked_equal(h,0),origin="lower",extent=(2.3,2.8,edges[0],edges[-1]),
                 norm=LogNorm(1,max(2,int(local.max()) if color_max is None else color_max)),cmap=cmap,aspect="auto",interpolation="nearest")
    ax.set(xlim=(x0,x1),ylim=(z0,z1),xlabel="PID.AoQ  (A/q)",ylabel="Calibrated PID.Z")
    ax.grid(alpha=.14,color="#486980",linewidth=.6)
    from matplotlib.lines import Line2D
    handles=[]; overlay=[]
    for state,model in enumerate(ame["models"]["nominal"]):
        segs=[[(x,z),(u,v)] for x,z,u,v in model["segments"]
              if min(x,u)<=x1 and max(x,u)>=x0 and min(z,v)<=z1 and max(z,v)>=z0]
        color=ame["colors"][state]
        overlay.append(ax.add_collection(LineCollection(segs,colors=color,linewidths=.8,alpha=.8),autolim=False))
        handles.append(Line2D([],[],color=color,lw=1.5,label=ame["states"][state]))
    overlay.append(fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.212,.927),ncol=3,frameon=False,fontsize=10))
    figure_title="Upper-band PID candidates"+(f"   ·   Run {run['n']}" if run else "")
    fig.text(.060,.954,figure_title,fontsize=25,weight="bold",color="#152e43")
    if run and run["status"] == "provisional":
        fig.text(.93,.954,"Provisional Z calibration",ha="right",fontsize=14,color="#914d1b")
    overlay.append(fig.text(.060,.899,"AME2026 measured-mass limits",fontsize=11,color="#29465d"))
    up=[p for p in peaks if "upperGroups" in p]
    note=(f"{sum(bool(p['ions']) for p in up)} of {len(up)} populated peak positions have nominal matches. " if run
          else f"{sum(bool(p['ions']) for p in up)} of {len(up)} measured peaks have nominal matches. ")
    fig.text(.06,.855,note+"Stacked names give alternatives. Gray Z identifiers mark open peaks.",fontsize=11,color="#345469")
    cb=fig.colorbar(im,cax=fig.add_axes([.945,.23,.009,.46]));cb.set_label("Counts per bin")
    fig.canvas.draw();render=fig.canvas.get_renderer();occupied=[]
    locs={p["id"]:ax.transData.transform((p["a"],p["z"])) for p in up}
    priority=sorted(up,key=lambda p:(not p["ions"],-p["core"]))
    sup=str.maketrans("0123456789+","⁰¹²³⁴⁵⁶⁷⁸⁹⁺")
    import re
    def label(i):
        m=re.fullmatch(r"(\d+)([A-Za-z]+)(\d+)\+",i["ion"])
        return m[1].translate(sup)+m[2]+(m[3]+"+").translate(sup)
    for p in priority:
        ions=p["ions"]; label_text="\n".join(label(i) for i in ions) if ions else p["id"]
        xy=p["a"],p["z"]
        color="#583586" if ions else "#465b6a"
        ax.plot(*xy,marker="o",mfc="none",mec=color,ms=4.1,mew=.85,zorder=3)
        for dx,dy in [(0,8),(0,-11),(15,4),(-15,4),(14,-9),(-14,-9),(0,19),(0,-21),(24,6),(-24,6),(22,-15),(-22,-15),(30,15),(-30,15)]:
            tag=ax.annotate(label_text,xy,xytext=(dx,dy),textcoords="offset points",ha="center",va="bottom" if dy>=0 else "top",
                            color=color,fontsize=10 if ions else 8.2,fontweight="semibold" if ions else "normal",linespacing=.98,zorder=4)
            bb=tag.get_window_extent(render).expanded(1.06,1.08)
            if (ax.bbox.contains(bb.x0,bb.y0) and ax.bbox.contains(bb.x1,bb.y1)
                and not any(bb.overlaps(other) for other in occupied)
                and not any(bb.contains(*pos) for pid,pos in locs.items() if pid!=p["id"])):
                occupied.append(bb);tag.set_path_effects([patheffects.withStroke(linewidth=2.7,foreground="white")]);break
            tag.remove()
        else:
            ax.annotate(label_text,xy,xytext=(0,7),textcoords="offset points",ha="center",fontsize=8,color=color,
                        path_effects=[patheffects.withStroke(linewidth=2,foreground="white")])
    fig.text(.060,.032,f"Nominal |Δ(A/q)| ≤ {AQ_TOL:.4f}, |ΔZ| ≤ {Z_TOL:.2f} and a populated upper Q group within {GROUP_TOL:.4f} A/q. "
             "Charge states assume 0, 1 or 2 bound electrons. Absolute upper-band isotope calibration is open.",fontsize=9.6,color="#345469")
    def png():
        output=BytesIO();fig.savefig(output,format="png",metadata={"Title":figure_title,
          "Description":f"{int(h.sum())} full-spectrum Z counts; upper-band color limits 1 to {im.norm.vmax:g}. Positions use the accepted-sum catalog."})
        return output.getvalue()
    save(path,png())
    base=None
    if run:
        for artist in overlay:artist.set_visible(False)
        base=png()
    x,y,w,height=ax.get_position().bounds
    panels=[{"rect":[x,1-y-height,w,height],"box":[x0,x1,z0,z1]}]
    plt.close(fig)
    return base,panels
