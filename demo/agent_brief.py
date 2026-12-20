"""Precompute the small public observation packet used by a Codex turn."""
from __future__ import annotations

import json

import numpy as np


def image_summary(rgb):
    """Frequent RGB ratios with brightness ranges. No labels or scene palette."""
    pixels = np.asarray(rgb, dtype=np.float32).reshape(-1, 3)
    levels = pixels.max(axis=1)
    pixels = pixels[levels > 25]
    if not len(pixels):
        return []
    unit = pixels / pixels.sum(axis=1, keepdims=True)
    code = np.rint(unit[:, :2] * 24).astype(int)
    key = 25 * code[:, 0] + code[:, 1]
    counts = np.bincount(key)
    result = []
    for n in counts.argsort()[::-1][:12]:
        if counts[n] < 10:
            break
        group = pixels[key == n]
        result.append([int(counts[n]), *group.mean(axis=0).round().astype(int).tolist(),
                       *np.percentile(group.max(axis=1), [5, 95]).astype(int).tolist()])
    return result


def profile_summary(sample):
    """Visible release measurements in mm, with the same coordinates as the native verifier."""
    keys = ("profile", "profile_y", "profile_valid", "before_profile", "before_valid", "center_y")
    if not all(k in sample for k in keys):
        return {}
    now, y, visible, before, was_visible, center = [sample[k].reshape(-1) for k in keys]
    region = (np.abs(y - center[0]) < .025) & (visible > .9) & (was_visible > .9)
    changed = region & (np.abs(now - before) > .015)
    return dict(visible_samples=int(region.sum()), center_mm=round(float(center[0])*1000, 2),
                change_y_mm_before_after=np.stack((1000*y[changed], before[changed], now[changed]),
                                                   axis=-1).astype(float).round(3).tolist())


def packet(job):
    ctx = job.context
    data = {k: ctx[k] for k in ("reason", "occupied", "targets", "phase", "speed", "batches",
            "failure_phase", "verify_steps", "observed", "release", "analysis_notes", "workload") if k in ctx}
    data["episode_remaining_s"] = job.plan.get("time", {}).get("remaining_s")
    data["request"] = job.requirement["description"]
    data["score_request"] = job.requirement.get("score_request")
    data["review"] = list(job.plan["impact"])
    program = job.plan["program"]
    data["control"] = {"install_order": program["order"],
                       "review_modules": {k: program["modules"][k] for k in program["review"]}}
    data["history"] = ctx.get("history", [])[-3:]
    data["rgb_groups"] = job.rgb_groups
    if ctx.get("phase_changes"):
        data["phase_xyz_jaw_contact"] = [
            [p["phase"], *np.round(p["xyz"], 4).tolist(), round(p["jaw"], 4),
             *np.round(p["contact"], 3).tolist()] for p in ctx["phase_changes"][-14:]]
    if job.active:
        data["already_active"] = [p["id"] for spec in job.active for p in spec["plugins"]]
        data["active_programs"] = [list(spec["program"]) for spec in job.active if spec.get("program")]
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def instructions(job, feedback):
    """Only the first prompt carries the project handbook. Later turns use the same thread."""
    resumed = job.session.thread_id is not None
    folder = job.directory.relative_to(job.session.root).as_posix()
    header = "" if resumed else job.remembered + "\n"
    if job.preview:
        task = ("机械臂正在搬运。根据本轮实测和需求重新审视物料、容器、批量、接触、放置、核验与阶段衔接。"
                "如果有充分依据现在就能改进，直接交付 JSON 元数据和完整 Python 插件，可用 program 重组底层。"
                "缺少依据时只回复不超过100字的诊断和所需信号，不改文件。不要测试。")
    else:
        task = ("现在修订 " + job.context["kind"] + " 插件。"
                "直接回复单行 JSON 元数据。局部插件或 flow 在其后提供一个完整的 python 代码块。"
                '元数据格式 {"stages":["阶段名"],"lifetime":"episode 或 batch","analysis":"依据","review":{"受影响阶段":"修改或复用依据"}}。'
                "任一轮都能改整条控制链。旧假设失效时可在 JSON 增加 program 替换底层模块或流程。"
                "写出真实 Python 源码，宿主直接加载到本局。不要运行测试、预演、反复读文档或回复进度。"
                "优先利用已给出的观测与接口，信息足够就直接交付。必要时可读 source/ 或在本轮 candidate/ 编辑多文件包。"
                "保留有效修改，避免覆盖无关阶段。")
    if job.context.get("workload", {}).get("deadline_risk"):
        task += ("实测节拍预示无法按时完成。请同时分析工作量、调度、抓取可行性、执行和核验，"
                 "根据证据决定如何重组底层 program，不得放宽完成标准或假定未观察到的物理性质。")
    return (header + task + f"\n本轮目录 {folder}/，本次模型调用最多还有 {int(job.remaining())} 秒。"
            + ("沿用本会话项目知识。请根据最新观测刷新判断。" if resumed else "")
            + "\n" + packet(job) + "\n" + feedback[-900:])
