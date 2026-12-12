# Public release scope

This repository is a public submission snapshot of an AI Design Project. The
original local development history remains separate. Publication commits do not
represent a month of development or team activity.

## Run the presentation demo

Use Python 3.12. Dependency pins are the locally tested environment, not a claim
that installation was tested on all operating systems.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/prepare_public_samples.py
.venv/bin/python scripts/download_models.py --research
.venv/bin/streamlit run presentation_app.py
```

`prepare_public_samples.py` creates deterministic procedural RAW stand-ins with
the expected dimensions and leaves existing images untouched. They allow a demo
without redistributing coursework originals. Their names only match the input
configuration; they are NOT Lena, Snow, Pentagon or Public Square and cannot be
used to reproduce the stored evaluation scores.

For actual paired low-light demo inputs, optionally run:

```bash
.venv/bin/python -m scripts.download_sice
```

The original RAW inputs, external datasets, external pretrained checkpoints,
virtual environment and runtime logs are excluded. Small project-trained
checkpoints are included so the diagnosis route can run. Model download scripts
record URLs and SHA-256 hashes. Obtain original inputs separately when repeating
the coursework-specific experiments. Stored CSV/JSON files record the original
measurements; preparing stand-ins does not regenerate these measurements.

## Attribution and scope

Third-party architecture and weights retain their original conditions. The
vendored Restormer license is included in `ai/vendor/RESTORMER_LICENSE`. Other
sources are linked in README and `scripts/download_models.py`; this repository
does not grant a blanket license over those assets or coursework source code.
The report and slides include credited illustrative results. Check each original
model and dataset's conditions before reuse.

External evaluation results are exploratory grayscale measurements, not official
RGB benchmark claims. LOL-v2 test comparisons and SICE results informed method
selection. Confirm generalization on newly held-out camera data.
