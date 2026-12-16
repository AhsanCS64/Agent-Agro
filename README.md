# Agent Agro

Classify satellite images as agricultural or non-agricultural with a PyTorch CNN.
Scan one patch or a grid, inspect the overlay and download tile scores as CSV.

## Run locally

Weights and notebooks are excluded from Git. For a fresh clone, configure the
Hugging Face settings below in .streamlit/secrets.toml before launching.
The original workspace can use its adjacent Model Files folder instead.

From this directory using Python 3.13 run

    python -m pip install -r requirements.txt
    python -m streamlit run app.py


The optional python check.py command uses the original sibling Notebooks directory.
Uploaded images are processed on the Streamlit server. The app does not save them.

## Streamlit deployment

The entry point remains app.py. Existing AGRO_REPO and HF_TOKEN settings
continue to work. No additional services are required. The app downloads
agent-agro.pth from the configured Hugging Face repository and verifies SHA-256.
Keep tokens in Streamlit secrets. Never commit them.

## Workflows

- Dashboard shows four labeled course examples and session counts. Repeat
  scans count as new analyses. Identical cached patches are counted once
  until a different patch is scored.
- Satellite analyzer computes Grad-CAM for the winning logit at the fourth
  convolution, using an 8 by 8 activation grid. It is a coarse explanation.
- Coverage scans native 64 by 64 patches in batches of 16. Borders use
  repeated edge pixels. Only real pixels contribute to coverage. Fixed
  grids are optional. Limits are 16 megapixels and 4,096 tiles per scene.
- Change analysis assumes aligned scenes. Gain and loss are fractions of
  the full image changing class. They cannot establish conversion on their
  own. Compare similar seasons, lighting and spatial resolution.
- Both mapping tools export a printable offline HTML report and CSV.
  Rows and columns start at 1. Pixel coordinates start at 0. Class 1 is
  agricultural. The first score and class refer to the earlier scene.
- Comparison uses M2L3 notebook outputs including original ROC figures and
  confusion counts derived from the class reports. The four sample patches
  are resized crops from the IBM AI Capstone M1L2 figure. No notebooks or
  checkpoint files are bundled. These examples are for demonstration only.

Run python test_app.py from this folder with local weights or configured
Hugging Face access to exercise the five pages.

AGRO_REPO accepts owner/repository, a Hugging Face repository URL or a direct PyTorch file page. The loader checks agent-agro.pth first for repository URLs, then looks for the original course checkpoint or a single PyTorch file. All downloads must match the original SHA-256.
