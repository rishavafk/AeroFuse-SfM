# AeroFuse-SfM

An experimental UAV construction-monitoring SfM front end with frame selection, pair-dependent LightGlue score thresholds and optional MiDaS filtering. COLMAP performs sparse reconstruction. The classical baseline uses SIFT, so comparisons against it confound front-end family and adaptive policy. Use `--learned-baseline` to additionally run fixed SuperPoint/LightGlue with frame and depth filtering disabled. Use `--no-frame-filter`, `--no-adaptive` and `--no-depth` for proposed-pipeline ablations.

## Setup

Use Python 3.10–3.12 in a virtual environment. Install a compatible PyTorch build for your CPU or CUDA environment first, then run `python -m pip install -r requirements.txt`. Install the COLMAP command-line tools and make `colmap` available on PATH for the proposed mapper. pycolmap is required for database bootstrapping. Versions and GPU support depend on platform. LightGlue and MiDaS can download model weights on first use. Review upstream licenses and download requirements before running.

## Data and execution

Supply an ordered sequence of overlapping images in `data/images` or set `AEROFUSE_DATASET` to an absolute directory. Images and model weights are not bundled. Dataset permissions must be checked separately. Set `AEROFUSE_WORKSPACE` to change the default `runs` output directory. Use a fresh workspace for each experiment to prevent stale outputs.

```bash
python -m unittest discover -s tests
python run_experiment.py --help
python run_experiment.py --n 20
python compare_results.py
```

Use `--baseline-only`, `--proposed-only`, `--no-depth`, `--all` or `--gpu` as appropriate. Set `AEROFUSE_DATASET` in your shell before execution. For PowerShell use `$env:AEROFUSE_DATASET = 'C:/path/to/images'`. The `--clean` option deletes baseline and proposed output directories in the configured workspace.

## Method

Frame selection uses Laplacian variance and ORB overlap. Low-overlap frames are retained to allow new flight legs. The pair policy combines normalized ORB matches and sharpness to raise the post-matching LightGlue score threshold for difficult pairs. MiDaS estimates independently normalized relative maps. Their values are not metric depths and direct cross-view comparison can reject correct matches. A minimum-match fallback preserves the lowest-discrepancy matches. COLMAP receives the retained correspondences after geometric verification.

## Evaluation status

The supplied archive contains a failed proposed mapper run. A six-image, 1280-pixel-wide CPU SIFT smoke test reached mapping with pycolmap 4.2.1 but found no good initial image pair and produced no sparse model. No successful end-to-end reconstruction was reproduced during preparation. The new adaptive policy has unit tests only. The paper is an implementation and evaluation proposal. Run matched learned baselines and ablations on licensed data before claiming improvements. Record registration rate against all input images, reprojection error, point count, track length, runtime and failures. Report selected-image counts and hardware.

## Layout

- `core/` feature, matching, frame, depth and COLMAP utilities
- `pipelines/` classical baseline and proposed pipeline
- `tests/` deterministic pair-policy unit tests
- `paper/` submission manuscript and LaTeX source

## Attribution

Built on the supplied project archive and the published SuperPoint, LightGlue, MiDaS and COLMAP methods. No dataset or third-party model weights are redistributed here. Check author names and permissions before submitting the manuscript.
