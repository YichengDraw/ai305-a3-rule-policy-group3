"""Editable plugin module, registered in candidate/plugin.json.

The default appearance adapter returns copies of changed RGB fields. Choose
refine(data, context) for geometry, inventory, grasp, placement or verification.
Return a dict of same-shape replacements for that stage (see plugin_spec.py).
For motion implement control(action, obs, context) returning a 14-vector.
Use relative imports and separate modules for independently reusable steps.
"""
from __future__ import annotations


def adapt(obs, context):
    return obs
