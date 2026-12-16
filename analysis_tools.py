"""CPU inference, attribution and area-weighted tile analysis."""
import base64
import io

import numpy as np
import torch
from PIL import Image, ImageOps

from model import predict, preprocess

PALETTE = ["#dc952f", "#07865f"]
CHANGE = ["#717884", "#00ab81", "#e25048", "#274e83"]


def explain(net, image):
    # Fourth block retains 8x8 spatial detail. No hooks or shared gradient state.
    with torch.enable_grad():
        features = net[:14](preprocess([image])).detach().requires_grad_(True)
        logits = net[14:](features)[0]
        grad, = torch.autograd.grad(logits.max(), features)
        weights = grad.mean((2, 3), keepdim=True)
        cam = (features * weights).sum(1)[0].relu().detach().numpy()
    scores = logits.detach().softmax(0).numpy()
    if cam.max() <= 0:
        return scores, None
    image = image.copy()
    image.thumbnail((1280, 1280))
    heat = Image.fromarray((255 * cam / cam.max()).astype("uint8")).resize(
        image.size, Image.Resampling.BILINEAR)
    color = ImageOps.colorize(heat, "#203675", "#f82b13", mid="#fcdc55")
    return scores, Image.blend(image, color, .48)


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
    values = "".join(f"<li>{name} {value:.2%}</li>" for name,value in stats.items())
    if "Later" in stats:
        values += f"<li>Net change {(stats['Later']-stats['Earlier'])*100:+.2f} percentage points</li>"
    return f"""<!doctype html><meta charset="utf-8"><title>Agent Agro report</title>
    <style>body{{font:18px system-ui;max-width:850px;margin:5% auto;color:#173e35}}
    img{{max-width:100%}}</style><h1>Agent Agro | Land analysis</h1>
    <p>PyTorch CNN &middot; {count} tiles &middot; {overlay.width} x {overlay.height} pixels</p>
    <ul>{values}</ul><p>{legend}</p><img alt="Classification overlay" src="data:image/jpeg;base64,{data}">
    <p>Shares use original pixel area. Predictions are tile estimates. Seasonal changes,
    clouds and misalignment can mimic conversion. Verify with independent imagery.</p>"""
