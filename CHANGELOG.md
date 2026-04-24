# Changelog

All notable changes to this project are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [1.2.0] - 2026-04-25

### Added
- **ArXiv preprint** (`paper/main.tex`): full 9-section academic paper with formal
  physics validation, related work survey, and experimental methodology.
- **COP model validation** (`validate_cop_model.py`): validates chiller COP
  degradation model against 43,801 real measurements from the LBNL FDD Chiller
  Plant 2018 dataset (DOE/Berkeley Lab). Results: measured slope -0.0777 COP/degC
  vs model -0.131 COP/degC (conservative bound confirmed, p < 0.001).
- **Thermal coupling citation**: coupling coefficients (0.15 adjacent, 0.08
  cross-rack) formally calibrated to Moore et al. USENIX 2005 empirical
  measurements (1,120-server experiment).
- **CITATION.cff**: standard citation file enabling GitHub's "Cite this repository"
  button.
- **Research roadmap** in README: transparent list of improvements remaining and
  the hard ceiling requiring real operator data.
- **data/README.md**: instructions for downloading the LBNL dataset used in
  COP validation.

### Changed
- `config.yaml`: thermal coupling parameters now cite Moore et al. 2005 in comments
  with exact measured values for traceability.
- `.gitignore`: expanded to exclude large data files (ChillerPlant.csv, 388 MB),
  all `__pycache__` directories, IDE files, and LaTeX build artifacts.
- Repository structure: moved `test_smoke.py` to `tests/` directory.

---

## [1.1.0] - 2026-04-24

### Added
- **Self-Evaluation Framework** (`self_eval/`): operators can run the GNN-RL agent
  against their own facility telemetry with a single CLI command. No network
  requests -- data never leaves their infrastructure.
- **Telemetry Adapter** (`self_eval/telemetry_adapter.py`): normalises DCIM CSV
  exports and estimates missing sensor columns using physics-based proxies.
- **Custom Graph Builder** (`self_eval/graph_builder.py`): dynamically constructs
  PyTorch Geometric edge topologies from operator-supplied rack configurations.
- **Offline HTML Report Generator** (`self_eval/report_generator.py`): produces
  standalone `self_eval_report.html` with base64-embedded heatmaps (no CDN).
- **Sample Datasets** (`self_eval/sample_data/`): synthetic clean, noisy
  (ASHRAE Class 1), and minimal telemetry CSVs for immediate testing.
- **Noisy Telemetry Stress-Test**: +/-1.5 degC Gaussian noise, +/-3% power meter
  jitter, 2% signal dropout validated under Mumbai conditions.

### Changed
- **Mumbai Calibration**: updated simulator ambient profile to IMD Navi Mumbai
  data (38 degC summer peak, COP 2.8, H100 SXM5 at 700W TDP).
- **Baseline Policy**: replaced zero-action StaticPolicy with RuleBasedPolicy at
  fixed midpoint for a fair, defensible comparison.
- **Key Metric**: leading claim updated from generic 32% to calibrated 23% PUE
  reduction (1.670 to 1.285) under Mumbai summer conditions.

### Fixed
- Bug #3: reverted TelemetryGraphConstructor override in TelemetryEnv to
  maintain training-time graph topology (336 edges) during self-evaluation.
- Bug #2: wired TemporalGNN forecaster into DatacenterEnv with sliding history
  buffer and expanded observation space.

---

## [1.0.0] - 2026-04-05

### Initial Release
- GATv2 thermal propagation model (3 layers, 8 heads, 64 hidden channels).
- PPO control agent with 5 continuous actions and multi-objective reward.
- Physics-informed simulation environment (32 servers, 4 racks, 336 edges).
- Streamlit Digital Twin dashboard.
- Baseline: 23% PUE reduction (1.670 to 1.285) vs static scheduling.
