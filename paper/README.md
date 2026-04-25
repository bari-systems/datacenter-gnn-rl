# Paper

LaTeX source for the accompanying research preprint.

**Title:** Physics-Informed Graph Neural Networks and Reinforcement Learning
for Thermal-Aware Energy Optimization in Tropical AI Datacenters

**Author:** Ayush Bari

**Preprint:** [Zenodo 19762938](https://doi.org/10.5281/zenodo.19762938)

---

## Compile

```bash
pdflatex main.tex
pdflatex main.tex   # run twice for cross-references
```

Or paste `main.tex` into [Overleaf](https://overleaf.com) for browser-based compilation.

---

## Abstract

AI datacenters in tropical climates face a compound challenge: sustained ambient
temperatures force chiller COP to degrade, while GPU-dense racks create spatially
correlated hotspots. We present a GATv2 + PPO framework achieving 23% PUE reduction,
with physics validated against DOE/LBNL real chiller data and Moore et al. (USENIX 2005).
