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

## Deployment

Only the model owner needs to publish weights from the original workspace.
Run hf auth login with a write token locally, then python publish_model.py.
This creates a NEW private model repo under your account and verifies the download.
It stops if that name exists. Keep course materials private unless redistribution is permitted.

Push only this app directory to GitHub. Deploy app.py on Streamlit Community Cloud
with Python 3.13. Add the following in the Streamlit secrets dashboard with your
actual account name and a token restricted to reading this model.

    AGRO_REPO = "username/agent-agro"
    HF_TOKEN = "read-token"

Never commit tokens. Test a single tile and a grid after the first cold start.
CSV coordinates start at 1 in the upper left corner.

