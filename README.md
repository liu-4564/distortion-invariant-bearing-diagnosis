# Distortion-invariant bearing diagnosis

Code for the study

> **Envelope-spectrum invariance under amplitude distortion: why kurtogram-based band
> selection fails on coarse and saturated front ends**

Jiarui Liu, School of Mechanical and Electrical Equipment,
Qingdao University of Technology, Linyi, China.

This repository carries the code and the machine-readable results. The manuscript itself and
its figures are not published here.

## What the code does

The question is which diagnostic statistics of a band-passed vibration signal survive an
amplitude distortion of the acquisition chain (a few-bit converter, a comparator, or an
accelerometer driven into saturation), and why.

The answer is that the *normalised* envelope spectrum survives and kurtosis does not,
because a memoryless distortion acts on the local-variance channel of a band-passed signal
through one scalar, and a ratio of two quantities scaled by that scalar is unchanged.
The scalar is `h(rho) = sqrt(E[g(rho Z)^2])`, `Z ~ N(0,1)`, and the modulation that survives
is `eta(rho) = rho h'(rho) / h(rho)`.

Read at the marginal rather than at the envelope, the same scalar gives `Var(y)/Delta^2` as a
monotone function of `sigma/Delta`, so a node can recover its own loading ratio from the record
by inversion, with no extra sensor: `loading_ratio.py` recovers it to a median of 0.3 % at four
bits and 0.6 % at three, once the signal spans at least one quantisation step.

Everything is computed from two public datasets by the scripts below.

## Layout

```
src/                 all code (Python 3.10+, CPU only)
results/             archived results; the summary CSVs are committed
data/                datasets, not committed (see below)
```

| script | what it does |
|:--|:--|
| `bdata.py` | dataset access, bearing kinematics, the record table |
| `bdsp.py` | signal-processing core: distortions, filter bank, normalised envelope spectrum, harmonic comb, kurtogram, AUC |
| `theory.py` | closed-form envelope transfer `h`, modulation transfer `eta`, predictions; synthetic sources |
| `run_cwru.py` | CWRU sweep over bit depth and clipping, all statistics, leave-one-load-out |
| `analysis_cwru.py` | aggregation of the grids: AUC, detection rate at fixed false alarm, per class |
| `classify_cwru.py` | four- and twelve-class classification under distortion |
| `ablation.py` | dither, harmonic count, segment averaging |
| `width_study.py` | sub-band width ablation at 16 bits |
| `validate_theory.py` | window-by-window test of the prediction, no fitted parameter |
| `arcsine.py` | Van Vleck's arcsine law at the limiter, gain invariance, the two-channel check |
| `loading_ratio.py` | the loading ratio read off the record by inverting the marginal transfer, no extra sensor |
| `ball_order_ab.py` | is the ball comb at 2xBSF or 4xBSF? (A/B, answers 2xBSF) |
| `offset_cwru.py`, `offset_xjtu.py` | order self-checks: where the comb is actually centred |
| `run_xjtu2.py`, `traj_xjtu.py`, `alarm_xjtu.py` | XJTU-SY: degradation curves, trajectory agreement, alarm time |
| `report_numbers.py` | re-derives every reported number from the per-window CSVs |
| `plot_figs.py` | the figures, written to `figs/` locally |

## Requirements

```
python >= 3.10
numpy, scipy, pandas, matplotlib
```

CPU only. The full experiment set takes about two hours; the figures take about a minute.

## Data

Neither dataset is redistributed here.

* **CWRU** — Case Western Reserve University Bearing Data Center, 12 kHz drive-end set
  (`Normal`, `Inner Race`, `Ball`, `Outer Race`; faults at 7, 14, 21, 28 mils; loads 0–3 hp).
  Download the `.mat` files and put them in one directory. The file table is in
  `bdata.CWRU_TABLE`; the numbering follows the official 12k drive-end page.
* **XJTU-SY** — Wang, Lei, Li, Li (2020), 15 run-to-failure bearings under three
  operating conditions, 25.6 kHz.

Point the code at the data:

```bash
export BCS_DATA=/path/with/both/datasets      # optional, defaults to ./data
export BCS_CWRU=/path/to/cwru12k              # overrides BCS_DATA for CWRU
export BCS_XJTU=/path/to/XJTU-SY_Bearing_Datasets
```

## Reproducing

```bash
python src/run_cwru.py            # bit depth x clipping grids      (~90 min)
python src/analysis_cwru.py
python src/classify_cwru.py
python src/ablation.py
python src/width_study.py
python src/validate_theory.py
python src/arcsine.py             # Van Vleck test and gain sweep
python src/loading_ratio.py       # blind estimate of the loading ratio, 672 windows
python src/offset_cwru.py
python src/ball_order_ab.py
python src/run_xjtu2.py           # run-to-failure, four bit depths (~40 min)
python src/traj_xjtu.py
python src/alarm_xjtu.py
python src/report_numbers.py      # prints the reduction of every CSVs
python src/plot_figs.py all       # figures into figs/
```

The two experiments of the supplementary material have their own entry points. S1 needs no
downloaded data, because its records are generated from stated parameters; S2 reads the same
CWRU records as the rest of the paper.

```bash
pip install torch                 # only for the baseline of S2
python src/supp_synth.py          # S1: synthetic ground truth for (8), 840 records (~40 s)
python src/supp_cnn.py            # S2: 1-D CNN on the raw waveform, 7 bit depths (~6 min)
python src/supp_figs.py           # figures S1 and S2, 660 dpi
```

`report_numbers.py` needs the per-window files, so run the experiments that produce them
first. Those files are 20–40 MB each and are not committed; the summary CSVs in `results/`
are.

## Two conventions worth knowing

**Ball orders.** `ORDERS["B"] = 2.3567` is the *physical* ball spin frequency, and a ball
defect strikes the raceways at twice that, `2 x BSF = 4.7135`. The CWRU documentation quotes
4.7135 and calls it BSF. Writing 4.7135 into `ORDERS` as well squares the factor of two and
puts the comb on the fourth harmonic; `ball_order_ab.py` measures the difference
(AUC 0.843 at 2xBSF against 0.612 at 4xBSF).

**XJTU geometry.** The XJTU-SY bearing is an LDK UER204 (8 balls, d = 7.94 mm,
Dp = 34.55 mm), not the 6205 of the CWRU rig. Reusing the CWRU orders misplaces the comb by
14 %, twelve times the tolerance of the estimator (`offset_xjtu.py`).

## Citation

If you use this code, please cite the paper above. The archived results were produced with
the versions of the scripts in this repository.

## License

MIT, see `LICENSE`.
