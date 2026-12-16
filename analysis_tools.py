"""CPU inference, attribution and area-weighted tile analysis."""
import base64
import io

import numpy as np
import torch
from PIL import Image, ImageOps

from model import ROOT, predict, preprocess

PALETTE = ["#dc952f", "#07865f"]
CHANGE = ["#717884", "#00ab81", "#e25048", "#274e83"]


def _spatial_signal(values):
    return np.isfinite(values).all() and np.ptp(values) > 1e-6


def _gradcam(net, x):
    # Capture post-ReLU features without shared hooks or parameter gradients.
    with torch.enable_grad():
        third = net[:10](x).detach().requires_grad_(True)
        fourth = net[10:14](third)
        fifth = net[14:18](fourth)
        logits = net[18:](fifth)[0]
        features = (fourth, fifth, third)
        grads = torch.autograd.grad(logits[logits.argmax()], features)
    for layer, activation, gradient in zip((4, 5, 3), features, grads):
        weights = gradient.mean((2, 3), keepdim=True)
        cam = (activation.detach() * weights).sum(1)[0].relu().numpy()
        if _spatial_signal(cam):
            return logits.detach(), cam, f"Grad-CAM · Block {layer}"
    return logits.detach(), None, None


@torch.inference_mode()
def _occlusion(net, x, logits):
    # Absolute change in the class margin avoids saturation near 100% softmax.
    # Zero in normalized RGB replaces a tile with the training normalization mean.
    changes = []
    for row in range(8):
        batch = x.repeat(8, 1, 1, 1)
        for col in range(8):
            batch[col, :, row*8:(row+1)*8, col*8:(col+1)*8] = 0
        delta = net(batch) - logits
        changes.append((delta[:, 1] - delta[:, 0]).abs())
    return torch.stack(changes).numpy()


def explain(net, image):
    x = preprocess([image])
    logits, cam, method = _gradcam(net, x)
    scores = logits.softmax(0).numpy()
    if cam is None:
        cam = _occlusion(net, x, logits)
        method = "Occlusion sensitivity"
        if not _spatial_signal(cam):
            return scores, None, method
    image = image.copy()
    image.thumbnail((1280, 1280))
    contrast = (cam - cam.min()) / np.ptp(cam)
    interpolation = Image.Resampling.NEAREST if method == "Occlusion sensitivity" else Image.Resampling.BILINEAR
    heat = Image.fromarray((255 * contrast).astype("uint8")).resize(image.size, interpolation)
    color = ImageOps.colorize(heat, "#203675", "#f82b13", mid="#fcdc55")
    return scores, Image.blend(image, color, .48), method


def scan(net, image, grid=0, progress=None):
    def bounds(length):
        if grid:
            return [i * length // grid for i in range(grid+1)]
        return list(range(0, length, 64)) + [length]

    xs, ys = bounds(image.width), bounds(image.height)
    boxes = [(l,t,r,b) for t,b in zip(ys,ys[1:]) for l,r in zip(xs,xs[1:])]
    results = []
    for i in range(0, len(boxes), 16):
        batch = []
        for box in boxes[i:i+16]:
            patch = image.crop(box)
            if not grid and patch.size != (64, 64):
                patch = Image.fromarray(np.pad(np.asarray(patch),
                    ((0,64-patch.height),(0,64-patch.width),(0,0)), mode="edge"))
            batch.append(patch)
        results.extend(predict(net, batch))
        if progress:
            progress(len(results)/len(boxes))
    return boxes, np.array(results)


def summarize(image, first, second=None):
    boxes, scores = first
    labels = scores.argmax(1)
    areas = np.array([(r-l)*(b-t) for l,t,r,b in boxes])
    def share(mask):
        return float(np.average(mask, weights=areas))
    stats = {"Agricultural share": share(labels)}
    rows = ["row,column,x,y,width,height,agri_score,class"]
    colors = PALETTE
    codes = labels
    if second is not None:
        later = second[1].argmax(1)
        codes = 2*labels + later
        colors = CHANGE
        stats = {"Earlier": share(labels), "Later": share(later),
                 "Gain": share(codes==1), "Loss": share(codes==2)}
        rows[0] += ",later_agri_score,later_class"
    from PIL import ImageDraw
    mask = Image.new("RGB", image.size)
    draw = ImageDraw.Draw(mask)
    row = 0
    for i,(l,t,r,b) in enumerate(boxes):
        if l == 0:
            row += 1
            col = 0
        col += 1
        draw.rectangle((l,t,r-1,b-1), fill=colors[codes[i]])
        line = f"{row},{col},{l},{t},{r-l},{b-t},{scores[i,1]:.8f},{labels[i]}"
        if second is not None:
            line += f",{second[1][i,1]:.8f},{later[i]}"
        rows.append(line)
    return stats, Image.blend(image, mask, .57), "\n".join(rows)


def report(stats, overlay, legend, count):
    buf = io.BytesIO()
    overlay.save(buf, "JPEG", quality=90)
    data = base64.b64encode(buf.getvalue()).decode()
    logo = base64.b64encode((ROOT / "static" / "scout.png").read_bytes()).decode()
    title = "Land change" if "Later" in stats else "Land coverage"
    values = "".join(f"<div>{name}<strong>{value:.2%}</strong></div>" for name, value in stats.items())
    net = ""
    if "Later" in stats:
        net = f"<h2>Net change {(stats['Later']-stats['Earlier'])*100:+.2f} percentage points</h2>"
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Agent Agro | {title}</title>
    <style>
    body{{font:16px/1.55 system-ui,sans-serif;max-width:890px;padding:3%;margin:auto;color:#203346}}
    header{{background:#0d1d30;color:#72dfc5;padding:20px 26px;border-radius:16px}}
    header img{{float:right;width:24%;max-width:140px}}
    h1{{color:#fff1db;margin:0;letter-spacing:-1px}}
    section{{display:flex;gap:12px;flex-wrap:wrap;margin:20px 0}}
    section div{{border:1px solid #c7d7de;border-radius:12px;flex:1;padding:14px}}
    strong{{display:block;color:#127460;font-size:24px}}
    main img{{width:100%;max-height:48vh;object-fit:contain;border-radius:12px}}
    footer{{border-top:1px solid #dae0e3;padding-top:14px;font-size:14px}}
    @media print{{body{{padding:0;font-size:11pt}} header{{print-color-adjust:exact}}
    main img{{max-height:42vh}}}}
    </style>
    <header><img alt="" src="data:image/png;base64,{logo}">Agent Agro<h1>{title}</h1></header>
    <p>PyTorch CNN &middot; {count:,} tiles per image &middot; {overlay.width} &times; {overlay.height} pixels</p>
    <section>{values}</section>{net}
    <main><img alt="Classification overlay" src="data:image/jpeg;base64,{data}"><p>{legend}</p></main>
    <footer>H M AHSAN HABIB KUSHAL &middot; Agent Agro<br>Shares use original pixel area. Each tile receives a single predicted label.
    Seasonal changes, clouds and misalignment can mimic conversion. Verify with independent imagery.</footer>
    </html>"""
