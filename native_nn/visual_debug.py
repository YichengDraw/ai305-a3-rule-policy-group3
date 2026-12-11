"""Offline RGB-only check and overlays for FixedRGBVision; no simulator reads."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

try:
    from .vision import FixedRGBVision, project_np
except ImportError:
    from vision import FixedRGBVision, project_np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--front", required=True, type=Path)
    p.add_argument("--wrist", required=True, type=Path)
    p.add_argument("--obs", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--trace", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    observation = json.loads(args.obs.read_text())
    front_image = Image.open(args.front).convert("RGB")
    wrist_image = Image.open(args.wrist).convert("RGB")
    front = torch.from_numpy(np.array(front_image)).permute(2, 0, 1)[None].float().to(args.device)
    wrist = torch.from_numpy(np.array(wrist_image)).permute(2, 0, 1)[None].float().to(args.device)
    eef = torch.tensor(observation["observation.eef_pose"], dtype=torch.float32, device=args.device)[None]
    start = time.perf_counter()
    model = FixedRGBVision().to(args.device).eval()
    construction_s = time.perf_counter() - start
    with torch.no_grad():
        start = time.perf_counter()
        output = model(front, wrist, eef)
        if str(args.device).startswith("cuda"):
            torch.cuda.synchronize()
        first_s = time.perf_counter() - start
        start = time.perf_counter()
        for _ in range(5):
            output = model(front, wrist, eef)
        if str(args.device).startswith("cuda"):
            torch.cuda.synchronize()
        warm_s = (time.perf_counter() - start) / 5
    receipt = {key: value.detach().cpu().tolist() for key, value in output.items() if not key.endswith("mask")}
    receipt.update(construction_s=construction_s, first_forward_s=first_s, warm_forward_s=warm_s,
                   parameters=sum(t.numel() for t in model.parameters()),
                   buffer_bytes=sum(t.numel() * t.element_size() for t in model.buffers()),
                   no_training=True, no_private_state=True, metric_certified=False)
    canvas = front_image.resize((256, 256)).copy()
    draw = ImageDraw.Draw(canvas)
    src = output["source_xyz"][0].detach().cpu().numpy()
    src_occ = output["source_occupancy"][0].detach().cpu().numpy()
    for xyz, occ in zip(src.reshape(-1, 3), src_occ.ravel()):
        pixel = project_np(xyz + [0, 0, .011])
        x, y = map(float, pixel)
        draw.ellipse((x-1, y-1, x+1, y+1), fill=(0, 255, 0) if occ else (255, 0, 0))
    targets = output["target_slot_xyz"][0].detach().cpu().numpy()
    valid = output["target_slot_valid"][0].detach().cpu().numpy()
    for xyz, bit in zip(targets.reshape(-1, 3), valid.ravel()):
        if bit:
            x, y = map(float, project_np(xyz))
            draw.ellipse((x-1.5, y-1.5, x+1.5, y+1.5), outline=(0, 255, 255))
    canvas.resize((768, 768)).save(args.output / "vision_overlay.png")
    # These panels show the continuous material scan and unknown samples. The
    # nominal slot dots remain in the separate overlay for direct comparison.
    panels = Image.new("RGB", (800, 400), (250, 250, 250))
    painter = ImageDraw.Draw(panels)
    profile = output["target_column_profile"][0].detach().cpu().numpy()
    profile_valid = output["target_column_profile_valid"][0].detach().cpu().numpy()
    profile_y = output["target_column_profile_y"][0].detach().cpu().numpy()
    material_count = output["target_column_material_count"][0].detach().cpu().numpy()
    visibility = output["target_column_visibility"][0].detach().cpu().numpy()
    free_bounds = output["target_free_y_bounds"][0].detach().cpu().numpy()
    for box in range(2):
        for col in range(2):
            left, top = col*400+32, box*200+42
            painter.text((left, top-32), f"box {box}, col {col}: material={material_count[box,col]:.2f}, visible={visibility[box,col]:.2f}", fill=(0, 0, 0))
            painter.rectangle((left, top, left+340, top+125), outline=(80, 80, 80))
            pixel_x = left+(profile_y+.065)/.130*340
            pixel_y = top+125-profile[box,col]*125
            painter.line(list(zip(pixel_x, pixel_y)), fill=(0, 130, 70), width=2)
            for x, ok in zip(pixel_x, profile_valid[box,col]):
                if not ok:
                    painter.line((x, top+130, x, top+135), fill=(190, 100, 20))
            low, high = free_bounds[box,col]
            if high > low:
                x0 = left+(float(low)+.065)/.130*340
                x1 = left+(float(high)+.065)/.130*340
                painter.line((x0, top+142, x1, top+142), fill=(0, 90, 200), width=4)
            painter.text((left, top+150), "Y: -65 .. +65 mm; orange=unknown, blue=free", fill=(70, 70, 70))
    panels.save(args.output / "target_profiles.png")
    for key in ("neutral_mask", "cookie_mask"):
        mask = output[key][0, 0].detach().cpu().numpy()
        Image.fromarray(np.uint8(mask * 255)).save(args.output / (key + ".png"))
    if args.trace:
        with torch.no_grad():
            traced = torch.jit.trace(model, (front, wrist, eef), strict=False, check_trace=False)
            traced.save(str(args.output / "vision_traced.pt"))
            roundtrip = traced(front, wrist, eef)
        receipt["traced_nodes"] = len(list(traced.inlined_graph.nodes()))
        receipt["trace_output_max_abs"] = max(float((roundtrip[k] - output[k]).abs().max().cpu()) for k in output)
    (args.output / "vision_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    brief = {k: receipt[k] for k in ("source_xy", "source_valid", "source_score", "source_margin", "source_layout_score", "source_layout_margin", "target_pose", "target_rows", "target_valid", "target_score", "warm_forward_s", "buffer_bytes")}
    brief["source_count"] = int(output["source_occupancy"].sum().cpu())
    brief["source_column_x"] = output["source_xyz"][:, :, 0, 0].detach().cpu().tolist()
    for key in ("target_column_material_count", "target_column_count_interval", "target_column_visibility", "target_free_y_bounds", "target_free_capacity"):
        brief[key] = receipt[key]
    print(json.dumps(brief, indent=2))


if __name__ == "__main__":
    main()
