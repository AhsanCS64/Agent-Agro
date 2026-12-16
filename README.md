<p align="center"><img src="static/scout.png" width="220" alt="Agent Agro orbital scout"></p>

# Agent Agro

**H M AHSAN HABIB KUSHAL**

[Hugging Face](https://huggingface.co/Archmage64/AgentAgro) · [GitHub](https://github.com/AhsanCS64) · [LinkedIn](https://www.linkedin.com/in/h-m-ahsan-habib-kushal-0263731a1/)

Classify satellite images as agricultural or non-agricultural with a PyTorch CNN.
Scan one patch or a grid, inspect the overlay and download tile scores as CSV.

## Run locally

Weights and notebooks are excluded from Git. The app prefers the original
local checkpoint when present and otherwise downloads the public weights.

From this directory using Python 3.13 run

    python -m pip install -r requirements.txt
    python -m streamlit run app.py


The optional python check.py command uses the original sibling Notebooks directory.
Uploaded images are processed on the Streamlit server. The app does not save them.

## Streamlit deployment

Streamlit runs app.py. No secrets are required. The app downloads
`ai-capstone-pytorch-best-model-20250713.pth` from
[Archmage64/AgentAgro](https://huggingface.co/Archmage64/AgentAgro)
without credentials and verifies SHA-256 before loading. Existing AGRO_REPO
and HF_TOKEN values are ignored by the app.

## Workflows

- Overview shows four satellite examples and session counts. Repeat
  scans count as new analyses. Identical cached patches are counted once
  until a different patch is scored.
- Satellite analyzer tries Grad-CAM at convolution blocks 4, 5 and 3.
  If none gives a spatially varying positive map, it masks 64 regions
  individually with the normalization mean and shows the absolute change
  in the logit difference. Uniform responses produce no overlay.
- Coverage scans native 64 by 64 patches in batches of 16. Borders use
  repeated edge pixels. Only real pixels contribute to coverage. Fixed
  grids are optional. Limits are 16 megapixels and 4,096 tiles per scene.
- Change analysis assumes aligned scenes. Gain and loss are fractions of
  the full image changing class. They cannot establish conversion on their
  own. Compare similar seasons, lighting and spatial resolution.
- Both mapping tools export a printable offline HTML report and CSV.
  Rows and columns start at 1. Pixel coordinates start at 0. Class 1 is
  agricultural. The first score and class refer to the earlier scene.
- Model comparison uses saved evaluation outputs including original ROC figures and
  confusion counts derived from the class reports. The four sample patches
  are resized crops from the original data-loading figure. No notebooks or
  checkpoint files are bundled. These examples are for demonstration only.

Run `python test_app.py` from this folder to exercise the five pages.
Keep `.streamlit/config.toml` in the repository so Streamlit serves the logo and social icons.
