"""Rebuild the two optional browser controllers from mac390, using the native Studio environment."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import fast_simplification
import mujoco as mj
import numpy as np

from demo.scene_session import CustomSceneSpec, InteractiveCookieSession


def fit(q, ctrl, targets):
    """Interpolate a single successful trajectory in sensor space, without step indices."""
    scale = np.array([1.] * 7 + [8.])
    joints = np.c_[q[:, :7], q[:, 7:9].mean(1)] * scale
    features = []
    memory = np.zeros(8)
    for current, previous in zip(joints, ctrl):
        features.append(np.r_[current, previous * scale, memory])
        memory = .91 * memory + .09 * current
    x = np.stack(features)
    d2 = np.sum((x[:, None] - x[None]) ** 2, 2)
    eye = np.eye(len(x))
    variance = np.maximum(np.min(d2 + eye * 1e6, axis=1), 1e-16)
    kernels = np.exp(-5 * d2 / variance[None, :])
    kernels /= kernels.sum(1, keepdims=True)
    coefficients = np.linalg.solve(kernels + eye * 1e-12, targets)
    centers = np.c_[x, 5 / variance, coefficients]
    np.random.default_rng(42).shuffle(centers, axis=0)
    return centers.astype("<f8")


def compact(env, path):
    model = env.model
    tree = ET.fromstring(env.model_xml)
    asset = tree.find("asset")
    for texture in asset.findall("texture"):
        texture.attrib.update(width="32", height="32")
    converted = []
    for i, mesh in enumerate(asset.findall("mesh")):
        if not mesh.get("file"):
            continue
        geoms = (model.geom_type == 7) & (model.geom_dataid == i)
        assert not model.geom_contype[geoms].any() and not model.geom_conaffinity[geoms].any()
        start, n = model.mesh_vertadr[i], model.mesh_vertnum[i]
        vertices = model.mesh_vert[start:start+n].astype(float)
        start, n = model.mesh_faceadr[i], model.mesh_facenum[i]
        faces = model.mesh_face[start:start+n].copy()
        rotation = np.zeros(9)
        mj.mju_quat2Mat(rotation, model.mesh_quat[i])
        vertices = vertices @ rotation.reshape(3, 3).T + model.mesh_pos[i]
        v, f = fast_simplification.simplify(vertices, faces, target_count=min(900, len(faces)), agg=6)
        name = mesh.get("name")
        mesh.attrib.clear()
        mesh.attrib.update(name=name, vertex=" ".join(map(str, v.round(7).flatten())),
                           face=" ".join(map(str, f.flatten())), inertia="shell")
        converted.append(i)
    small = mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    assert (small.nq, small.nv, small.ngeom, small.nbody) == (model.nq, model.nv, model.ngeom, model.nbody)
    for k in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat",
              "body_gravcomp", "geom_contype", "geom_conaffinity", "geom_rgba", "geom_friction",
              "geom_solref", "geom_solimp", "qpos0"):
        getattr(small, k)[:] = getattr(model, k)
    keep = (model.geom_type != 7) | ~np.isin(model.geom_dataid, converted)
    for k in ("geom_pos", "geom_quat", "geom_size"):
        getattr(small, k)[keep] = getattr(model, k)[keep]
    mj.mj_setConst(small, mj.MjData(small))
    mj.mj_saveModel(small, str(path))


def export(key, case, dest):
    session = InteractiveCookieSession(0, 0, own_hd_renderer=False, defer_design_cameras=True, source_spacing=True)
    try:
        session.set_hw_speed(case["hw_speed"])
        session.apply_scene(CustomSceneSpec(**case["spec"]))
        env = session.env
        model, data = env.model, env.data
        state = {k: getattr(data, k).tolist() for k in
                 ("qpos", "qvel", "ctrl", "mocap_pos", "mocap_quat", "qacc_warmstart")}
        for k in ("_active", "_cookie_bodies", "_target_bin_body", "_spare_body", "_source_bin_body",
                  "_robot_dof_ids", "TARGET_INNER_HALF_SIZE", "COOKIE_HALF_SIZE",
                  "CONTACT_CONTAINMENT_TOLERANCE_M", "TARGET_WALL_HEIGHT"):
            state[k] = np.asarray(getattr(env, k, None)).tolist()
        state["fingers"] = [model.geom(f"{side}_finger_{finger}_geom").id
                            for side in ("L", "R") for finger in ("inner", "outer")]
        state["joints"] = [int(model.jnt_dofadr[model.body_jntadr[i]]) for i in env._cookie_bodies]
        compact(env, dest / (key + ".mjb"))
        poses, commands = [], [data.ctrl[[0, 1, 2, 3, 4, 5, 6, 14]].copy()]
        session.status = "running"
        for _ in range(500):
            poses.append(data.qpos[:9].copy())
            result = session.step_once(render_ui=False)
            commands.append(data.ctrl[[0, 1, 2, 3, 4, 5, 6, 14]].copy())
            if result["status"] != "running":
                break
        if result["status"] != "success":
            raise RuntimeError(f"{key} demonstration failed")
        controls = np.stack(commands)
        fit(np.stack(poses), controls[:-1], controls[1:]).tofile(dest / (key + ".rbf"))
        (dest / (key + ".state")).write_text(json.dumps(state, separators=(",", ":")), encoding="utf-8")
        print(key, len(poses), result["target_counts"])
    finally:
        session.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = json.loads((Path(__file__).resolve().parents[1] / "cases.json").read_text())
    for key in ("DUO", "CORNER"):
        export(key, cases[key], args.output)
