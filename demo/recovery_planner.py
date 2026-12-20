"""Optional local vision-language planner. The only output is a validated mask rule."""
from __future__ import annotations

import base64
from dataclasses import asdict
from http.client import HTTPConnection, HTTPException
import json
import math
import os

import cv2

from .recovery_vision import FRONT, WRIST, VisionRule


_INSTRUCTIONS = """You diagnose an RGB robot controller. The first image is front, the second
is left wrist. Locate the source tray containing repeated items, and the destination
trays. The controller expects gray trays and golden items. Author one new segmentation
rule for the visible scene. Return only a JSON object with trays (0-3 RGB triples,
one per novel tray color), material (one RGB triple for a novel item or []),
tolerance (0.035-0.12, Euclidean RGB chromaticity distance), seal (0,3,5, closing
kernel for broken rims). Use 0..255 RGB. Exclude table, arm, gripper, shadows and
already recognized colors. If geometry or visibility is incompatible return {}.
The data includes previously tried rules in normalized RGB and their results.
Never propose coordinates, motions or code."""


def parse_rule(data):
    def color(c):
        if (not isinstance(c, list) or len(c) != 3
                or not all(type(v) in (float, int) and 0 <= v <= 255 for v in c)
                or max(c) < 35 or max(c) - min(c) < 20):
            raise ValueError("invalid color")
        return tuple(v / sum(c) for v in c)

    if not isinstance(data, dict) or data.keys() - {"trays", "material", "tolerance", "seal"}:
        raise ValueError("unknown rule")
    trays = data.get("trays", [])
    if not isinstance(trays, list) or len(trays) > 3:
        raise ValueError("invalid trays")
    trays = tuple(color(t) for t in trays)
    material = data.get("material", [])
    material = () if material == [] else color(material)
    radius = data.get("tolerance", .075)
    seal = data.get("seal", 0)
    if type(radius) not in (float, int) or not .035 <= radius <= .12:
        raise ValueError("invalid tolerance")
    if type(seal) is not int or seal not in (0, 3, 5):
        raise ValueError("invalid seal")
    if material and any(math.dist(material, t) <= radius * 2 for t in trays):
        raise ValueError("ambiguous colors")
    if not (trays or material or seal):
        return None
    return VisionRule(trays, material, radius, seal)


def propose(obs, before, attempts, timeout):
    """Use a user-configured loopback chat endpoint once. No credentials or discovery."""
    model = os.environ.get("A3_AGENT_MODEL")
    if not model or timeout < .25:
        return None
    content = [{"type": "text", "text": json.dumps(
        {"baseline": asdict(before), "attempts": attempts})}]
    for key in (FRONT, WRIST):
        ok, encoded = cv2.imencode(".png", cv2.cvtColor(obs[key], cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError("camera encoding failed")
        url = "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": url}})
    body = json.dumps(dict(model=model, temperature=0, max_tokens=200, stream=False, messages=[
        dict(role="system", content=_INSTRUCTIONS), dict(role="user", content=content)]))
    port = int(os.environ.get("A3_AGENT_PORT", "1234"))
    if not 1 <= port <= 65535:
        raise ValueError("invalid planner port")
    conn = HTTPConnection("127.0.0.1", port, timeout=min(timeout, 6.))
    try:
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("planner unavailable")
        payload = json.loads(response.read(16384))
        return parse_rule(json.loads(payload["choices"][0]["message"]["content"]))
    except (HTTPException, OSError, IndexError, KeyError, TypeError, RecursionError) as exc:
        raise ValueError("planner request failed") from exc
    finally:
        conn.close()
