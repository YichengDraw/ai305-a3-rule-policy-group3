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
    report = dict(visible_samples=int(region.sum()), center_mm=round(float(center[0])*1000, 2),
                  change_y_mm_before_after=np.stack((1000*y[changed], before[changed], now[changed]),
                                                     axis=-1).astype(float).round(3).tolist())
    if "count" in sample and sample["count"].size == 1:
        report["planned_count"] = float(sample["count"].item())
    report["fields"] = {k: [list(v.shape), str(v.dtype)] for k, v in sample.items()}
    return report


def packet(job):
    ctx = job.context
    data = {k: ctx[k] for k in ("reason", "occupied", "targets", "phase", "speed", "batches",
            "failure_phase", "verify_steps", "observed", "release", "analysis_notes", "workload",
            "control_step", "monitor", "rule_attempts", "expected_targets", "trigger",
            "diagnosis", "goal_progress", "stage_effects", "failed_candidate") if k in ctx}
    data["constraints"] = job.requirement.get("constraints", {})
    if job.plan.get("experience"):
        data["experience"] = job.plan["experience"]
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
    if "inventory_fields" in ctx:
        # Include the actual runtime contract. No command is needed to inspect
        # stages.npz, even if the active controller uses a nonstandard layout.
        fields = ctx.get("inventory_fields", {})
        data["inventory_fields"] = fields
        data.pop("rgb_groups", None)
        if ctx["reason"] in ("inventory conflict", "pace shortfall"):
            data["control"].pop("review_modules")
    if ctx["reason"] == "placement not confirmed":
        # Quote the actual controller snapshot instead of maintaining a second
        # copy of its geometry, thresholds or predicate in the prompt.
        module = job.session.root / "source" / "native_nn" / "release_verifier.py"
        if module.is_file():
            data["base_release_verifier"] = module.read_text(encoding="utf-8")[:3200]
        data.pop("rgb_groups", None)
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
                '元数据格式 {"stages":["阶段名"],"lifetime":"episode 或 batch","analysis":"一句话依据","review":{"受影响阶段":"短语"}}。'
                "任一轮都能改整条控制链。旧假设失效时可在 JSON 增加 program 替换底层模块或流程。"
                "写出真实 Python 源码，宿主直接加载到本局。不要运行测试、预演、反复读文档或回复进度。"
                "优先利用已给出的观测与接口，信息足够就直接交付。必要时可读 source/ 或在本轮 candidate/ 编辑多文件包。"
                "保留有效修改，避免覆盖无关阶段。")
    task += (" 先用 diagnosis 对比当前与上次搬运。按真实计划量、夹持开度与双侧接触、运输失载、"
             "撤离后变化定位最早异常。阶段名只表示故障发生位置。stage_effects 是调用和真正修改的次数。"
             "若库存与计划本身错误或原有接触、几何假设失效，优先修正上游，可同时替换多阶段或整个流程。"
             "不要把检测不到交付一律归因于核验器。")
    if job.requirement.get("constraints", {}).get("new_plan"):
        task += (" 当前任务目标变化。用 program.entry=flow 定义 compose(Base) 返回子类，"
                 "实现 task_progress(self,observation) 按实际观测返回 visible 布尔值、"
                 "required、matched、extra、violations 四项非负整数，表示需检查项、已匹配、额外物体、违反约束数。"
                 "核验目标和执行规划分开，不可用计划或内部成功标记代替测量。")
    if job.context["reason"] == "inventory conflict":
        task += (
            " 当前已核实的故障是跨相机库存冲突，同时评估目标数量与抓取可行性。"
            "用首行 JSON 和紧随其后的 python 代码块直接返回，优先在 20 秒内完成。"
            "局部接口 def refine(data, context) 在规划前按帧调用，context['stage'] 为 inventory，"
            "data 是 NumPy 数组字典，inventory_fields 列出实际形状与类型。"
            "source_occupancy 为当前占用估计，source_wrist_occupied、source_wrist_empty 是腕部逐槽观测，"
            "二者均无证据表示未知。返回同形状的替换字段字典，缺少输入可返回 {}。"
            "source_detail_available=0 表示当前阶段没有详细料源图，此时跳过依赖细节的修订。"
            "关注跨批次的遮挡变化。source_seen_age 是同一料盘腕部可见占用距今步数，负值表示无证据，"
            "source_used、source_committed 记录已使用或已交付的位置。结合最新空位证据排除旧数据，勿重复选择。"
            "先对比各路逐槽证据和连续性。不要硬编码槽位。字段均由宿主提供，勿重复维护历史。"
            "这些接口足够时无需运行命令、查找源码或重读文件。"
        )
    if job.context["reason"] == "placement not confirmed":
        task += (
            " 先区分漏抓、滑落、放偏和核验误拒。trigger.release 是已有核验器真实测量，"
            "release 是同一位置的前后轮廓。bounds_mm 是实测端点，planned_count 仅为计划量。"
            "已附原核验器源码与字段形状。局部接口 def refine(data, context) 接收 NumPy 数组，"
            "context['stage'] 为 verification，可返回同形状的 profile 或 before_profile。"
            "仅据可见证据识别变化，禁止按计划数量构造轮廓、伪造可见性或强制确认。"
            "在现有信息足够时直接返回代码，不再读取相同源码。"
        )
    if job.context.get("workload", {}).get("deadline_risk"):
        task += ("实测节拍预示无法按时完成。对比各次实测库存、实际选定数量、可见空位、运输接触、调度和核验。"
                 "已有字段足够时直接输出局部代码，宿主在安全的下探前可按新的库存重新选取，无需改调度器来触发。"
                 "根据证据决定如何重组底层 program，不得放宽完成标准或假定未观察到的物理性质。")
    if job.plan.get("experience"):
        task += (" experience.failures 是相似故障下回滚过的修订。references 是独立验证过的阶段，"
                 "符合当前需求的可以在 JSON 顶层用 reuse_stages 数组选择，宿主自动组合其源码。"
                 "stages 仅列本次亲自实现的阶段，避免和 reuse_stages 重复。")
    if job.context.get("monitor"):
        task += " 巡检结论只是待核实的观测。timeline.png 按时间从左至右排列，每格依次为前视和左腕。"
    if job.context.get("retain_stages"):
        task += (" 本轮 candidate 已含生效的插件 " + ", ".join(job.context["retain_stages"])
                 + "。用代码块返回新增阶段，宿主会保留未替换的已有阶段。")
    if job.context["reason"] in ("inventory conflict", "pace shortfall", "placement not confirmed"):
        task += ("工具调用和输出长度都消耗本局时间。局部改动优先直接返回简洁的 NumPy 实现，"
                 "无须写防御性模板，review 只列有变化或与诊断直接相关的阶段。")
    return (header + task + f"\n本轮目录 {folder}/，本次模型调用最多还有 {int(job.remaining())} 秒。"
            + ("沿用本会话项目知识。请根据最新观测刷新判断。" if resumed else "")
            + "\n" + packet(job) + "\n" + feedback[-900:])
