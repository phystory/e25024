# e25024

Particle identification for the FRIB e25024 mass measurement. This repository contains the measured ARIS PID histograms, the run-by-run Z calibration, and the interactive Z versus A/q map.

## Open the maps

Clone the repository, then open the HTML files in a desktop browser. The maps work offline.

```sh
git clone https://github.com/phystory/e25024.git
cd e25024
```

- [Interactive Z versus A/q map](SpecTcl_Tony/z_pid_calibration/results/aris_z_pid_map_en.html) — choose a run or the accepted sum, search for an isotope, and click a peak to inspect its assignments and 1σ, 2σ, and 3σ integrals.
- [Run-by-run viewer](SpecTcl_Tony/z_pid_calibration/results/viewer.html) — compare the overview and upper-band spectra across runs.
- [Earlier Q versus A/q reference map](ARIS_PID_v2_assignments/aris_pid_v2_group_map_en.html) — inspect the Q-group assignments, AME2026 overlays, and LaBr isomer candidates.

The accepted sum contains **34 runs and 2,415,368 Z counts**. Another 14 runs have provisional calibrations and can be inspected separately. Peak identifiers and the 349 resolved peak positions refer to the accepted sum.

## Compare the Tb assignments

In the Z map, choose **Inspect Tb pair at ±0.0035**. Switch the matching half-width between ±0.0020 and ±0.0040 to compare candidate labels on the same histogram. The standard half-width is ±0.0020.

| Feature | Proposed label | Other compatible ion at ±0.0035 |
| --- | --- | --- |
| Z339 | ¹⁷¹Tb⁶⁴⁺ | ¹⁷⁴Tb⁶⁵⁺ |
| Tb-R, the feature immediately to its right | ¹⁷⁴Tb⁶⁵⁺ | ¹⁶⁹Tb⁶³⁺ |

The diamond marks Tb-R as a targeted feature. Its density score is 3.21, below the catalog threshold of 4.00. [View the labeled spectrum](SpecTcl_Tony/z_pid_calibration/results/tb_pair_0035_test.png).

## Rebuild the analysis

The Python build reads the [per-run SpecTcl PID exports](SpecTcl_Tony/pid_by_run/) and the [run exclusion list](SpecTcl_Tony/isom_skip_runs.txt). The [SpecTcl export script](SpecTcl_Tony/export_isom_pid.tcl) records how the two input histograms were saved. Run the commands below from the repository root. The shared snapshot was built with Python 3.12, NumPy 2.5.5, and Matplotlib 3.10.3.

```sh
python -m pip install -r requirements.txt
python SpecTcl_Tony/z_pid_calibration/build_z_pid.py --figure
```

The following command regenerates the interactive map from the saved calibration and merged spectrum.

```sh
python SpecTcl_Tony/z_pid_calibration/build_z_pid.py --map-only
```

The [results directory](SpecTcl_Tony/z_pid_calibration/results/) also contains the merged and per-run calibrated spectra, the run calibration report, the upper-band assignments, and the gross and exclusive blob integrals.

In a clean rebuild, every histogram bin, isotope assignment, and gate integral matched the snapshot. The calibrated ¹³⁵Xe check for provisional run 88 was 54.01250 in the rebuild and 54.00465 in the snapshot. Its iterative centroid window places bins on the selection edge. The 0.00785 difference is less than one 0.035-wide Z bin.
