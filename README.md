[![Mage-Flow Studio](https://getgoingfast.pro/assets/images/mageflow.png)](https://getgoingfast.pro/tools/mageflow/)

# Mage-Flow Studio

Generate pictures or edit a reference image locally. Based on [Microsoft Mage](https://github.com/microsoft/Mage/tree/df7f84d9f8fc991d189d929f03cff623b430a4a2) with the Windows SDPA port and desktop controls. See LICENSE for Microsoft’s MIT terms. Model terms are separate.

## Manual installation on Windows

Install 64-bit Python 3.11 and a current NVIDIA driver supporting CUDA 12.9. In Command Prompt, change to this source folder and run each command in order.

~~~bat
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app.py
~~~

Open Settings. Download the selected Turbo model for new pictures or editing. Each requires approximately 17 GB. The six presets use pinned community copies on [Hugging Face](https://huggingface.co/mage-flow-community) because the old Microsoft download endpoints were unavailable. Review the model terms before downloading. Existing local folders can be selected in Advanced. Download / Check verifies SHA-256 and resumes interrupted transfers. If a checksum fails, move the affected file aside and try again.

Return to the image tab. For Turbo, use four steps and guidance 1. Type a prompt and press Ctrl+Enter. PNGs go into outputs. Select lower GPU memory use for systems with less VRAM. Allow enough system RAM to hold both the text encoder and diffusion model. Keep the default local address unless you understand network exposure.

Use the last command to restart. For manual generation options see `.venv\Scripts\python.exe -m mage_flow.inference --help`. Back up models and outputs before updating.
