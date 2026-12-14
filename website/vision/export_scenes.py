"""Export settled Studio presets and the information needed to construct edited scenes."""

import argparse
import gzip
import json
from pathlib import Path
import tempfile

import numpy as np
from demo.scene_session import InteractiveCookieSession, CustomSceneSpec, COOKIE_PALETTE
from website.train_policy import compact


def snapshot(s, case):
    env = s.env
    m, d = env.model, env.data
    info = {
        k: getattr(d, k).tolist()
        for k in ("qpos", "qvel", "ctrl", "mocap_pos", "mocap_quat", "qacc_warmstart")
    }
    for k in (
        "_active",
        "_cookie_bodies",
        "_target_bin_body",
        "_spare_body",
        "_source_bin_body",
        "_robot_dof_ids",
        "TARGET_INNER_HALF_SIZE",
        "COOKIE_HALF_SIZE",
        "CONTACT_CONTAINMENT_TOLERANCE_M",
        "TARGET_WALL_HEIGHT",
    ):
        info[k] = np.asarray(getattr(env, k, None)).tolist()
    info["joints"] = [int(m.jnt_dofadr[m.body_jntadr[i]]) for i in env._cookie_bodies]
    info["fingers"] = [
        m.geom(f"{side}_finger_{finger}_geom").id
        for side in ("L", "R")
        for finger in ("inner", "outer")
    ]
    info.update(
        prefilled=list(map(int, env._prefilled)),
        spec=case["spec"],
        columns=env._source_columns(),
        nominal=np.asarray(env.SOURCE_POSITIONS).tolist(),
        source_center=list(env.config.cookie_transfer.source_bin_center_m),
        colors=COOKIE_PALETTE,
        color_geoms=np.asarray(env._appearance_randomizer.cookie_geoms).tolist(),
        auto=s._auto_rgba.tolist(),
        original_contype=env._original_contype.tolist(),
        original_affinity=env._original_affinity.tolist(),
        original_alpha=env._original_rgba[:, 3].tolist(),
        reset_z=float(env.COOKIE_RESET_Z),
        slots=np.asarray(env.TARGET_SLOTS_LOCAL).tolist(),
        slot_z=float(env._target_cookie_center_z),
        slot_tol=float(env.TARGET_SLOT_TOLERANCE[1]),
        source_body_z=float(m.body_pos[env._source_bin_body, 2]),
        limit=int(case["max_steps"]),
        mode=str(case["spec"]["mode"]),
    )
    return info


def templates(cases):
    from copy import deepcopy

    result = {}
    for name, reference, width in [
        ("WIDE20", "R1", "wide"),
        ("SPARSEN", "COV08", "narrow"),
        ("DUON", "DUO", "narrow"),
    ]:
        case = deepcopy(cases[reference])
        case["spec"]["source_layout"] = width
        result[name] = case
    return result


def export(cases, base, out):
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        for key, case in cases.items():
            session = InteractiveCookieSession(
                0, 0, own_hd_renderer=False, defer_design_cameras=True, source_spacing=True
            )
            try:
                session.set_hw_speed(case["hw_speed"])
                session.apply_scene(CustomSceneSpec(**case["spec"]))
                info = snapshot(session, case)
                path = Path(tmp) / "scene.mjb"
                compact(session.env, path)
                reference = "DUO" if info["_spare_body"] is not None else "CORNER"
                a = np.fromfile(path, dtype=np.uint8)
                b = np.fromfile(base / (reference + ".mjb"), dtype=np.uint8)
                info.update(base=reference)
                size = min(len(a), len(b))
                a[:size] ^= b[:size]
                header = json.dumps(info, separators=(",", ":"), allow_nan=False).encode("utf-8")
                payload = len(header).to_bytes(4, "little") + header + a.tobytes()
                result = gzip.compress(payload, compresslevel=6, mtime=0)
                (out / (key + ".bin")).write_bytes(result)
                print(key, reference, len(a), len(result), flush=True)
            finally:
                session.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--templates-only", action="store_true")
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    export({} | ({} if args.templates_only else cases) | templates(cases), args.base, args.output)
