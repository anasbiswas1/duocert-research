# duocert-research

DuoCert: certified positive labels and certified background for federated counter-UAV detection. A YOLO detector
that keeps learning from new footage admits its own boxes as positive labels only through a certificate that bounds
the share of wrong boxes among those admitted, and learns background only where it is certified: frames certified to
have a candidate box on every drone, or candidates certified not to touch any drone. All certificates are calibrated
on a small random audit of fully labelled frames. Sites train locally and share only model weights.

## Layout
- `notebooks/` numbered, independently runnable; each ends with the standard commit cell
- `src/` shared modules (`config.py` holds every path, site and pre-registered constant)
- `reports/` result CSV and JSON files, split tables, review sheets
- `figures/` paper figures (600 dpi)
- `tests/` CPU tests (`python -m pytest -q tests`)
- `data/`, `external/` frame shards, manifests, model weights and third-party repositories (gitignored)

## Sites
| Site | Dataset | Imagery |
|---|---|---|
| S1 | DUT Anti-UAV (detection) | RGB images, ground to air |
| S2 | Drone-vs-Bird | RGB video, ground to air |
| S3 | Det-Fly | RGB images, air to air |
| S4 | Anti-UAV (RGB stream) | RGB video, ground to air |
| S5 | Anti-UAV410 | thermal video, ground to air |
| X | Halmstad drone dataset (unseen site) | visible and thermal video |

## License
MIT
