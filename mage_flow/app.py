"""Gradio app for MageFlow — text-to-image and instruction-based image editing.

    python app.py                       # serve on 127.0.0.1:7860
    python app.py --share --port 7861

Each tab has a model preset dropdown (base / rl / turbo) plus a free-form
"Custom model" box for any Hugging Face repo id or local path. Models load
lazily on first use and are cached. Notes:
  - By default the presets point at the `mage-flow-community/Mage-Flow*` Hugging Face
    repos (downloaded in Settings). Set ``MAGEFLOW_HF_DIR`` to load
    local checkpoint dirs instead.
  - Turbo checkpoints are few-step: use steps=4, cfg=1.
"""
from __future__ import annotations

import argparse
import gc
import os
import subprocess
from datetime import datetime
from pathlib import Path

import gradio as gr
from huggingface_hub import snapshot_download
from PIL import Image
import torch

from mage_flow.pipeline import MageFlowPipeline

# Prefer a fully downloaded local checkpoint under MAGEFLOW_HF_DIR.  The Base
# and RL checkpoints are optional, though, so a missing local folder must fall
# back to its Hugging Face repo id instead of being passed as a broken path.
HF_DIR = os.environ.get("MAGEFLOW_HF_DIR")
MODEL_ROOT = Path(HF_DIR) if HF_DIR else Path(__file__).resolve().parents[1] / "models"


def _repo(hf_id: str, local_name: str) -> str:
    local = MODEL_ROOT / local_name
    if (local / "model_index.json").is_file() and _model_is_complete(local):
        return str(local)
    raise gr.Error("Download "+local_name+" in Settings first.")


T2I_MODELS = {
    "base":  ("mage-flow-community/Mage-Flow-Base",  "Mage-Flow-Base"),
    "rl":    ("mage-flow-community/Mage-Flow",       "Mage-Flow"),
    "turbo": ("mage-flow-community/Mage-Flow-Turbo", "Mage-Flow-Turbo"),
}
EDIT_MODELS = {
    "base":  ("mage-flow-community/Mage-Flow-Edit-Base",  "Mage-Flow-Edit-Base"),
    "rl":    ("mage-flow-community/Mage-Flow-Edit",       "Mage-Flow-Edit"),
    "turbo": ("mage-flow-community/Mage-Flow-Edit-Turbo", "Mage-Flow-Edit-Turbo"),
}

# Show useful words in the UI while still passing the short value to the
# generation functions.  The model cards use Base / RL / Turbo terminology,
# but those names alone are not friendly to a first-time user.
MODEL_CHOICES = [
    ("Turbo — fastest; use this first (4 steps)", "turbo"),
    ("RL — better prompt following; slower (20 steps)", "rl"),
    ("Base — raw model; slowest (30 steps)", "base"),
]

DEVICE = "cuda"
_CACHE: dict[str, MageFlowPipeline] = {}
OUTPUT_DIR = Path(os.environ.get("MAGEFLOW_OUTPUT_DIR", Path(__file__).resolve().parents[1] / "outputs"))
_WEIGHT_FILES = (
    "vae/diffusion_pytorch_model.safetensors",
    "text_encoder/model-00001-of-00002.safetensors",
    "text_encoder/model-00002-of-00002.safetensors",
    "transformer/diffusion_pytorch_model.safetensors",
)
_TURBO_WEIGHT_SIZES = {
    "vae/diffusion_pytorch_model.safetensors": 345_053_056,
    "text_encoder/model-00001-of-00002.safetensors": 4_967_229_296,
    "text_encoder/model-00002-of-00002.safetensors": 3_908_490_048,
    "transformer/diffusion_pytorch_model.safetensors": 8_231_536_760,
}


def _weight_is_ready(path: Path, relative: str) -> bool:
    file = path / relative
    if not file.is_file():
        return False
    # The two Turbo repos use these exact sizes. Checking them prevents a
    # resumable curl file from being reported as installed while it is mid-copy.
    if "Turbo" in path.name:
        return file.stat().st_size == _TURBO_WEIGHT_SIZES[relative]
    return file.stat().st_size > 1_000_000


def _model_is_complete(path: Path) -> bool:
    """A usable checkpoint needs metadata and all four large weight files."""
    return (path / "model_index.json").is_file() and all(
        _weight_is_ready(path, relative)
        for relative in _WEIGHT_FILES
    )


def _model_status_line(label: str, local_name: str) -> str:
    path = MODEL_ROOT / local_name
    if _model_is_complete(path):
        return f"- **{label}:** Installed"
    if path.exists():
        count = sum(
            _weight_is_ready(path, relative)
            for relative in _WEIGHT_FILES
        )
        return f"- **{label}:** Download incomplete ({count}/4 large files present)"
    return f"- **{label}:** Not downloaded"


def model_status() -> str:
    """Small, no-jargon status card for the desktop UI."""
    return "\n".join([
        "### Model status",
        _model_status_line("New images / Turbo", "Mage-Flow-Turbo"),
        _model_status_line("Image editing / Turbo", "Mage-Flow-Edit-Turbo"),
        _model_status_line("New images / RL", "Mage-Flow"),
        _model_status_line("Image editing / RL", "Mage-Flow-Edit"),
        "\nUse **Download / Repair** to add or resume the model selected in a tab.",
    ])


import branding, json, threading, functools, requests, hashlib, shutil
from filelock import FileLock
from mage_flow.pipeline import resident

HERE=Path(__file__).resolve().parents[1]
manifest=json.loads((HERE/'models.json').read_bytes())
gate=threading.RLock()

def serialized(fn):
    @functools.wraps(fn)
    def handler(*args,**kwargs):
        with gate, FileLock(str(HERE/'model-access.lock'),timeout=2):
            try:
                return fn(*args,**kwargs)
            except BaseException:
                _release_models()
                raise
    return handler

@serialized
def release_now():
    _release_models()
    return 'Model memory released.'

@serialized
def change_mode(low):
    _release_models()
    os.environ['MAGEFLOW_OFFLOAD']='1' if low else '0'
    return 'Memory setting updated. The next image loads your model again.'

def _model_is_complete(path):
    files=[x for x in manifest if x['path'].split('/')[0]==path.name]
    return bool(files) and all((path/r['filename']).is_file() and
        (path/r['filename']).stat().st_size==r['size'] for r in files)

@serialized
def download_preset(preset_map,model_key,progress=gr.Progress(track_tqdm=False)):
    _release_models()
    folder=preset_map[model_key][1]
    rows=[x for x in manifest if x['path'].split('/')[0]==folder]
    for i,row in enumerate(rows):
        dest=MODEL_ROOT/row['path']
        dest.parent.mkdir(exist_ok=True,parents=True)
        part=dest.with_suffix(dest.suffix+'.part')
        size=row['size']
        if not dest.exists():
            n=part.stat().st_size if part.is_file() else 0
            if n<size:
                if shutil.disk_usage(dest.parent).free<size-n+2**30:raise gr.Error('Insufficient space for '+dest.name)
                url='https://huggingface.co/'+row['repo']+'/resolve/'+row['revision']+'/'+row['filename']
                with requests.get(url,headers={'Range':f'bytes={n}-'} if n else {},stream=True,timeout=120) as r:
                    if r.status_code!=(206 if n else 200) or (n and not r.headers.get('Content-Range','').startswith(f'bytes {n}-')):
                        raise gr.Error('Community mirror unavailable. Partial file preserved.')
                    with part.open('ab' if n else 'xb') as f:
                        for chunk in r.iter_content(4<<20):
                            f.write(chunk)
                            progress((i+f.tell()/size)/len(rows),desc='Downloading '+dest.name)
        progress(i/len(rows),desc='Checking '+dest.name)
        target=dest if dest.exists() else part
        with target.open('rb') as f:
            if target.stat().st_size!=size or hashlib.file_digest(f,'sha256').hexdigest()!=row['sha256']:
                raise gr.Error('Checksum mismatch. Move this file aside before retrying. '+str(target))
        if target==part:part.rename(dest)
    return model_status()



def download_t2i_preset(model_key, progress=gr.Progress(track_tqdm=False)) -> str:
    return download_preset(T2I_MODELS, model_key, progress)


def download_edit_preset(model_key, progress=gr.Progress(track_tqdm=False)) -> str:
    return download_preset(EDIT_MODELS, model_key, progress)


def _save_output(image: Image.Image, kind: str, seed: int) -> None:
    """Keep a durable PNG instead of only Gradio's temporary preview."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    image.save(OUTPUT_DIR / f"mageflow_{kind}_{stamp}_seed{seed}.png")


def _release_models() -> None:
    """One 4B model at a time keeps preset changes from exhausting VRAM."""
    if resident:resident.release()
    if not _CACHE:
        return
    _CACHE.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _get_pipe(repo: str, progress=None) -> MageFlowPipeline:
    """Load (and cache) a pipeline from a local dir OR a Hugging Face repo id.

    ``MageFlowPipeline.from_pretrained`` resolves a repo id via
    ``snapshot_download`` automatically, so both are accepted here.
    """
    repo = (repo or "").strip()
    if not repo:
        raise gr.Error("No model specified.")
    if resident:
        _CACHE.clear()
        _CACHE[repo]=MageFlowPipeline.from_pretrained(repo,device=DEVICE)
    elif repo not in _CACHE:
        _release_models()
        try:
            if progress is not None and not Path(repo).is_dir():
                progress(0.05, desc=(
                    "First use: downloading the selected model. This is a large "
                    "one-time download; keep this page open."))
            _CACHE[repo] = MageFlowPipeline.from_pretrained(repo, device=DEVICE)
        except Exception as e:  # noqa: BLE001
            raise gr.Error(f"Failed to load model '{repo}': {type(e).__name__}: {e}")
    return _CACHE[repo]


def _resolve(preset_map, model_key, custom_model):
    """Custom repo id / path (if given) overrides the preset dropdown."""
    if (custom_model or "").strip():
        return custom_model.strip()
    hf_id, local_name = preset_map[model_key]
    return _repo(hf_id, local_name)


@serialized
def run_t2i(model_key, custom_model, prompt, neg_prompt, steps, cfg, height, width, seed,
            progress=gr.Progress(track_tqdm=False)):
    if not (prompt or "").strip():
        raise gr.Error("Prompt is empty.")
    repo = _resolve(T2I_MODELS, model_key, custom_model)
    progress(0.1, desc=f"loading {repo} …")
    pipe = _get_pipe(repo, progress)
    progress(0.4, desc="generating …")
    img = pipe.generate(
        [prompt], neg_prompts=[neg_prompt or " "], seeds=[int(seed)],
        steps=int(steps), cfg=float(cfg),
        heights=[int(height)], widths=[int(width)],
    )[0]
    _save_output(img, "t2i", int(seed))
    return img


@serialized
def run_edit(model_key, custom_model, prompt, neg_prompt, ref_img, extra_files, steps, cfg, max_size, seed,
             progress=gr.Progress(track_tqdm=False)):
    if not (prompt or "").strip():
        raise gr.Error("Edit instruction is empty.")
    refs = []
    if ref_img is not None:
        refs.append(ref_img if isinstance(ref_img, Image.Image) else Image.open(ref_img))
    for f in (extra_files or []):
        refs.append(Image.open(f).convert("RGB"))
    if not refs:
        raise gr.Error("Upload at least one reference image.")
    refs = [r.convert("RGB") for r in refs]
    repo = _resolve(EDIT_MODELS, model_key, custom_model)
    progress(0.1, desc=f"loading {repo} …")
    pipe = _get_pipe(repo, progress)
    progress(0.4, desc="editing …")
    out = pipe.edit(
        [prompt], [refs], neg_prompts=[neg_prompt or " "], seeds=[int(seed)],
        steps=int(steps), cfg=float(cfg),
        max_size=int(max_size) if max_size else None,
    )[0]
    _save_output(out, "edit", int(seed))
    return out


_NOTE = (
    "## Start here\n"
    "1. Leave **Turbo** selected. It is the fast, recommended choice.  "
    "2. Describe the picture you want.  "
    "3. Click **Create Image** — or press **Ctrl+Enter** while typing.\n\n"
    "The first picture after choosing a model may take longer while MageFlow loads it. "
    "For Turbo, keep **Render steps = 4** and **Prompt guidance = 1.0**. "
    "Use RL only when you want stronger prompt following and do not mind waiting longer."
)

# Gradio's multi-line Textbox deliberately keeps Enter available for a new
# line.  This small browser-side listener reserves Ctrl+Enter as the explicit
# "go" shortcut without changing normal typing behavior.
_CTRL_ENTER_SHORTCUTS = """
() => {
  const shortcuts = [
    { prompt: "#mageflow-t2i-prompt textarea, #mageflow-t2i-prompt input", button: "button#mageflow-t2i-generate, #mageflow-t2i-generate button" },
    { prompt: "#mageflow-edit-prompt textarea, #mageflow-edit-prompt input", button: "button#mageflow-edit-generate, #mageflow-edit-generate button" },
  ];
  const bindShortcuts = () => {
    shortcuts.forEach(({ prompt, button }) => {
      document.querySelectorAll(prompt).forEach((textbox) => {
        if (textbox.dataset.mageflowCtrlEnterBound === "true") return;
        textbox.dataset.mageflowCtrlEnterBound = "true";
        textbox.addEventListener("keydown", (event) => {
          if (event.ctrlKey && !event.altKey && (event.key === "Enter" || event.code === "Enter")) {
            event.preventDefault();
            event.stopPropagation();
            const generateButton = document.querySelector(button);
            if (generateButton && !generateButton.disabled) generateButton.click();
          }
        });
      });
    });
  };
  bindShortcuts();
  new MutationObserver(bindShortcuts).observe(document.body, { childList: true, subtree: true });
}
"""

_CUSTOM_PH_T2I = "mage-flow-community/Mage-Flow  (repo id or local path — overrides preset)"
_CUSTOM_PH_EDIT = "mage-flow-community/Mage-Flow-Edit  (repo id or local path — overrides preset)"


_APP_CSS = branding.CSS + """
.gradio-container{max-width:1300px!important}
.mageflow-toolbar button{min-height:46px}
"""
def build_ui():
    with gr.Blocks(title="Mage-Flow Studio") as demo:
        gr.HTML(branding.banner("Mage-Flow Studio","Create a new image or edit an existing picture on your PC."))
        gr.Markdown("First visit? Choose a model in either tab, then open **Settings** to download it. Start with Turbo.")
        gr.Markdown(_NOTE)

        with gr.Tab("Text → Image"):
            with gr.Row():
                with gr.Column(scale=1):
                    t_model = gr.Dropdown(MODEL_CHOICES, value="turbo",
                                          label="Choose speed or quality",
                                          info="Turbo is recommended. RL is slower but follows detailed prompts better.")
                    t_custom = gr.Textbox(label="Advanced: custom model (optional)",
                                          info="Leave blank unless you have another MageFlow model folder or Hugging Face model name.",
                                          placeholder=_CUSTOM_PH_T2I, lines=1)
                    t_prompt = gr.Textbox(label="What do you want to create?", lines=3,
                                          info="Describe the subject, setting, style, lighting, and any text you want in the image.",
                                          elem_id="mageflow-t2i-prompt",
                                          value="A small red fox walking through a sunlit forest, detailed natural fur, cinematic photography")
                    t_neg = gr.Textbox(label="Things to avoid (optional)",
                                       info="For example: blurry, watermark, extra fingers. Leave blank if unsure.",
                                       value=" ", lines=1)
                    with gr.Row():
                        t_steps = gr.Slider(1, 50, value=4, step=1, label="Render steps",
                                            info="Turbo: keep at 4. RL: try 20. More steps take longer.")
                        t_cfg = gr.Slider(1.0, 10.0, value=1.0, step=0.5, label="Prompt guidance",
                                          info="How strongly to follow the prompt. Turbo: keep at 1.0.")
                    with gr.Row():
                        t_h = gr.Slider(512, 2048, value=512, step=16, label="Image height (pixels)",
                                        info="Start at 512. Larger images need more time and video memory.")
                        t_w = gr.Slider(512, 2048, value=512, step=16, label="Image width (pixels)",
                                        info="Start at 512. Larger images need more time and video memory.")
                    t_seed = gr.Number(value=42, precision=0, label="Random seed",
                                       info="Keep the same number to reproduce a result, or change it for a different variation.")
                    t_btn = gr.Button("Create Image", variant="primary", elem_id="mageflow-t2i-generate")
                with gr.Column(scale=1):
                    t_out = gr.Image(type="pil", label="Your generated image (also saved in outputs)", height=560)
            # Clear the previous output first so the stale image isn't shown as
            # the result while the new one is still transferring (esp. over a
            # gradio share tunnel, where the image download can lag a few seconds).
            t_btn.click(lambda: None, None, t_out).then(
                        run_t2i,
                        [t_model, t_custom, t_prompt, t_neg, t_steps, t_cfg, t_h, t_w, t_seed],
                        t_out)

        with gr.Tab("Image Edit"):
            with gr.Row():
                with gr.Column(scale=1):
                    e_model = gr.Dropdown(MODEL_CHOICES, value="turbo",
                                          label="Choose speed or quality",
                                          info="Turbo is recommended. RL is slower but follows detailed instructions better.")
                    e_custom = gr.Textbox(label="Advanced: custom edit model (optional)",
                                          info="Leave blank unless you have another MageFlow Edit model folder or Hugging Face model name.",
                                          placeholder=_CUSTOM_PH_EDIT, lines=1)
                    e_prompt = gr.Textbox(label="How should this picture change?", lines=2,
                                          info="Example: change the background to a city street at night.",
                                          elem_id="mageflow-edit-prompt",
                                          value="change the background to a city street")
                    e_neg = gr.Textbox(label="Things to avoid (optional)", value=" ", lines=1,
                                       info="Leave blank if you are unsure.")
                    e_ref = gr.Image(type="pil", label="Picture to change", height=280,
                                     value=os.path.join(os.path.dirname(__file__), "assets", "dog.jpg"))
                    e_extra = gr.File(file_count="multiple", type="filepath",
                                      label="Extra reference pictures (optional)")
                    with gr.Row():
                        e_steps = gr.Slider(1, 50, value=4, step=1, label="Render steps",
                                            info="Turbo: keep at 4. RL: try 30. More steps take longer.")
                        e_cfg = gr.Slider(1.0, 10.0, value=1.0, step=0.5, label="Prompt guidance",
                                          info="How strongly to follow the instruction. Turbo: keep at 1.0.")
                    e_max = gr.Slider(0, 2048, value=512, step=16,
                                      label="Output size (pixels)",
                                      info="512 is a good starting point. Set 0 to keep the source picture's size.")
                    e_seed = gr.Number(value=42, precision=0, label="Random seed",
                                       info="Keep the same number to reproduce a result, or change it for a different variation.")
                    e_btn = gr.Button("Change Picture", variant="primary", elem_id="mageflow-edit-generate")
                with gr.Column(scale=1):
                    e_out = gr.Image(type="pil", label="Your changed picture (also saved in outputs)", height=560)
            e_btn.click(lambda: None, None, e_out).then(
                        run_edit,
                        [e_model, e_custom, e_prompt, e_neg, e_ref, e_extra, e_steps, e_cfg, e_max, e_seed],
                        e_out)

        with gr.Tab("Settings"):
            gr.Markdown("### Models and GPU memory\nUse the selection in each image tab. Downloads come from the mage-flow-community mirror on Hugging Face. Each preset needs about 17 GB. Existing files are preserved and checked against the pinned manifest. When enough RAM is available the previous model can stay in system memory. Use Release models to clear it.")
            with gr.Row(elem_classes="mageflow-toolbar"):
                t_download=gr.Button("Download / Check New-Image Model")
                e_download=gr.Button("Download / Check Edit Model")
                status_refresh=gr.Button("Refresh Model Status")
            status=gr.Markdown(model_status())
            low=gr.Checkbox(label="Lower GPU memory use (move inactive model stages to RAM)",value=os.getenv('MAGEFLOW_OFFLOAD')=='1')
            info=gr.Markdown()
            low.change(change_mode,low,info)
            gr.Button("Release models").click(release_now,None,info)
        # Each button uses the model currently selected in its tab. A repeat
        # click repairs/resumes a checkpoint interrupted mid-download.
        t_download.click(download_t2i_preset, t_model, status)
        e_download.click(download_edit_preset, e_model, status)
        status_refresh.click(model_status, None, status)
    return demo


def main():
    global DEVICE
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--preload", default=None,
                    help="comma-separated repo ids / paths to load at startup (else lazy)")
    ap.add_argument("--no-browser",action="store_true")
    args = ap.parse_args()
    if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] < (19<<30):
        os.environ.setdefault('MAGEFLOW_OFFLOAD','1')
    DEVICE = args.device
    if args.preload:
        for repo in args.preload.split(","):
            _get_pipe(repo.strip())
    build_ui().queue().launch(server_name=args.host, server_port=args.port,
                              share=args.share, inbrowser=not args.no_browser, theme=gr.themes.Soft(),
                              js=_CTRL_ENTER_SHORTCUTS, css=_APP_CSS)


if __name__ == "__main__":
    main()
