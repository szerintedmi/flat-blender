# AGENTS.md

iPad LiDAR scan → metric `scene/model.json` → Blender, Gaussian splats, web viewer.
Overview and stages: `README.md`. Current state and next steps: `docs/plans/START-HERE.md`.

## Layout

- `capture/`: iPad app (Swift 6) and `BundleKit` (bundle format; tests run on macOS)
- `pipeline/`: `scanmodel` CLI (uv, Python 3.14)
- `trainer/`: `gs-trainer`, gsplat on Modal (separate uv project, Python 3.12, CUDA image)
- `blender/`: scripts run inside Blender's own Python
- `viewer/`: Vite + three.js + Spark (bun)
- `data/<project>/`: scans and outputs, gitignored

## Commands (repo root; `just` lists all)

- `just install`, then `just check` before finishing (tests, pyright, ruff, viewer build)
- One test: `cd pipeline && uv run pytest tests/test_x.py -k name` (same in `trainer/`)
- `cd capture/BundleKit && swift test`
- `just schema` after changing `pipeline/scanmodel/models/`; never edit the generated JSON Schemas by hand

## Rules

- `data/*/raw/`, `scene/overrides.json` and `scene/views.json` are not rebuildable: never delete or overwrite them.
- `just gs` runs cost real money: run `just gs ps` first and ask before starting any.
- Bundle format changes touch both `pipeline/scanmodel/models/bundle.py` and `capture/BundleKit`.
- `pipeline/scanmodel/freespace.py` also ships to the trainer image: keep it working on Python 3.12.
- Don't hard-code one scan's rooms, views or thresholds (`docs/scene-portability.md`).
