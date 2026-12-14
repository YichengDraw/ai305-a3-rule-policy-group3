"""Spatial wrist-opportunity memory and targeted survey for disordered source trays."""
from __future__ import annotations

import math
import numpy as np
import torch

from native_nn.v27_fast_actor import _qerr_local_np, _qmul_np, _qrot_np
from .bundle import _neighbor_clear, _valid_run, bundle_geometry, peel_geometry
from .lean_assist import refine_leaning_on_flat
from .reselect import _guide_clear, _lean_intrudes_upright, _wall_blocked
from .scan_features import camera_grid, predict, sample
from .stand import Q0
from .target_stocktake import _quota_mask

PITCH = 19.0 / 3.0 + 2.5
COOKIE_THICK = 19.0 / 3000.0
MAX_SURVEY_VIEWS = 14
MAX_SURVEY_VIEWS_CAP = 18
SURVEY_MID_MM = 45.5


def _is_flat_peak(p) -> bool:
    return bool(p[4][4] > 0.60 or (abs(p[1]) >= 74.0 and p[2] < 766.0))


def _is_upright_peak(p) -> bool:
    return bool(
        p[3] >= 0.60
        and p[4][0] >= 0.55
        and abs(p[1]) <= 13.0
        and p[2] > 765.2
        and p[4][4] <= 0.22
        and abs(p[5]) <= 4.0
    )


def _is_tilt_good_peak(p) -> bool:
    return bool(
        (not _is_upright_peak(p))
        and (not _is_flat_peak(p))
        and p[3] >= 0.62
        and 13.0 < abs(p[1]) <= 50.0
        and float(p[4][1:4].sum()) >= 0.72
        and p[2] > 763.2
        and p[4][4] <= 0.20
        and abs(p[5]) <= 3.7
    )


def _is_tilt_hard_peak(p) -> bool:
    return bool(
        (not _is_upright_peak(p))
        and (not _is_flat_peak(p))
        and p[3] >= 0.65
        and 50.0 < abs(p[1]) <= 66.0
        and float(p[4][1:4].sum()) >= 0.75
        and p[2] > 763.0
        and p[4][4] <= 0.20
        and abs(p[5]) <= 3.7
    )


def _is_tilt_guide_peak(p) -> bool:
    return bool(
        (not _is_upright_peak(p))
        and (not _is_flat_peak(p))
        and p[3] >= 0.62
        and 66.0 < abs(p[1]) <= 75.5
        and p[2] > 762.0
        and p[4][4] <= 0.35
        and abs(p[5]) <= 3.7
    )


class Survey:
    def __init__(self):
        self.sites = {}
        self.attempts = set()
        self.visited = set()
        self.visited_ver = {}
        self.view = None
        self.cooldown = 0
        self.picks = 0
        self.note = ""
        self.checked = 0
        self.last = None
        self.focus = None
        self.observed = None
        self.misses = []
        self.pending = self.requested = None
        self.dry = []
        self.orig_slots = ()
        self.avoid_until = {}
        self.no_gain = 0
        self.last_probe = -1
        self.looks = {}
        self.stopped = 0
        self.pair_hits = 0

        # Spatial column memory & disorder detection (strictly from public RGB/joints)
        self.opps = []
        self.col_ver = [0, 0, 0, 0]
        self.slot_state = [""] * 80
        self.obs_ver = [-1] * 80
        self.obs_at = [-1] * 80
        self.attempted_at = [-1] * 80
        self.failed_slots = {}  # slot -> col_ver at failure
        self.failed_spots = []  # list of (col, y_mm, col_ver, hard_flag)
        self.carried_count = 0
        self.wrist_flats = set()
        self.wrist_steep = set()
        self.front_disordered = False
        self._front_base_sketchy = False
        self._front_cache = None  # dict(score, stable, raw_ev, tipped, used, initial)
        self._unvisited_ready = True
        self._resurvey_ready = False
        self._force_survey = False
        self._pending_opp = None
        self.active_kind = None
        self.last_aim_info = None
        self.last_pick_span = None
        self._blocked_age = 0.0

    def refresh(self):
        self.__init__()

    # ------------------------------------------------------------------
    # Disorder / Stall Activation Gate (strictly zero-touch on easy cases)
    # ------------------------------------------------------------------
    def wrist_disordered(self) -> bool:
        return bool(
            len(self.wrist_flats) >= 2
            or (len(self.wrist_flats) >= 1 and len(self.wrist_steep) >= 1)
        )

    def _max_views(self) -> int:
        return min(MAX_SURVEY_VIEWS_CAP, MAX_SURVEY_VIEWS + self.carried_count)

    def _stalled(self, blocked: float | None = None) -> bool:
        blk = self._blocked_age if blocked is None else float(blocked)
        return bool(
            self.no_gain >= 3
            or (self.stopped >= 2 and self.no_gain >= 2)
            or (self.no_gain >= 2 and len(self.wrist_steep) >= 2)
            or blk >= 10.0
        )

    def is_active(self, policy=None) -> bool:
        blk = self._blocked_age
        if policy is not None and "blocked_age" in policy.state:
            blk = float(policy.state["blocked_age"][0, 0].item())
            self._blocked_age = blk
        return bool(self.wrist_disordered() or self.front_disordered or self._stalled(blk))

    def update_front(self, policy, p, source_used, lazy_upright_map, base_plan, need_multigap: bool) -> None:
        """Cache front-RGB hints for survey prioritization and detect multi-fallen disorder."""
        st = policy.state
        if "blocked_age" in st:
            self._blocked_age = float(st["blocked_age"][0, 0].item())
        used_np = source_used.reshape(4, 20).detach().cpu().numpy() > 0.5
        init_np = st["source_initial_inventory"][0].reshape(4, 20).detach().cpu().numpy()
        score_np = (
            p["source_score"].reshape(4, 20).detach().cpu().numpy()
            if "source_score" in p
            else p["source_occupancy"].reshape(4, 20).detach().cpu().numpy()
        )
        stable_np = (
            p["source_stable"].reshape(4, 20).detach().cpu().numpy()
            if "source_stable" in p
            else score_np
        )
        raw_ev_np = (
            p["source_raw_evidence"].reshape(4, 20).detach().cpu().numpy()
            if "source_raw_evidence" in p
            else (
                p["source_evidence"].reshape(4, 20).detach().cpu().numpy()
                if "source_evidence" in p
                else score_np
            )
        )
        tipped_np = (
            p["source_tipped"].reshape(4, 20).detach().cpu().numpy()
            if "source_tipped" in p
            else np.zeros((4, 20), dtype=np.float32)
        )
        self._front_cache = dict(
            score=score_np,
            stable=stable_np,
            raw_ev=raw_ev_np,
            tipped=tipped_np,
            used=used_np,
            initial=init_np,
        )

        # Dual-consensus front-camera detection of multiple fallen cookies (wide non-uniform trays only).
        wide = float(p["source_layout_choice"][0, 1].item()) > 0.5
        if (
            (not self.front_disordered)
            and wide
            and (not getattr(policy, "_all_cols_leaning", False))
            and ("source_tipped" in p)
            and ("source_stable" in p)
        ):
            unused = ~used_np
            n_stable_hi = int((unused & (stable_np > 0.90)).sum())
            tip_mask = unused & (tipped_np > 0.70) & (stable_np < 0.35) & (raw_ev_np > 0.20)
            n_tip = int(tip_mask.sum())
            n_tip_cols = int((tip_mask.sum(axis=-1) >= 2).sum())
            if n_stable_hi < 24 and n_tip >= 6 and n_tip_cols >= 2:
                umap = lazy_upright_map()
                if umap is not None:
                    vis_ok = np.asarray(umap["visible"], dtype=np.float32).reshape(4, 20) >= 0.35
                    fa_ok = np.asarray(umap["fallen"], dtype=np.float32).reshape(4, 20) >= 0.35
                    st_lo = np.asarray(umap["standing"], dtype=np.float32).reshape(4, 20) < 0.32
                    if int((unused & vis_ok & fa_ok & st_lo).sum()) >= 4:
                        self.front_disordered = True

        # On pick 0 of a front-detected disordered tray, allow a pristine k=1..4 upright base_plan
        # to execute immediately, and survey first if base_plan is invalid, k>=5, or sketchy.
        if self.front_disordered and self.picks == 0 and (not need_multigap):
            base_valid = float(base_plan["valid"][0, 0].item()) > 0.5
            base_k = int(round(float(base_plan["count"][0, 0].item()))) if base_valid else 0
            sketchy = (not base_valid) or (base_k >= 5)
            if not sketchy:
                sm_np = base_plan["source_mask"][0].detach().cpu().numpy().reshape(4, 20) > 0.5
                if sm_np.any():
                    if float(stable_np[sm_np].min()) < 0.65 or float(tipped_np[sm_np].max()) > 0.25:
                        sketchy = True
            self._front_base_sketchy = sketchy
        else:
            self._front_base_sketchy = False

        self._refresh_survey_flags()

    def _half_col_has_stock(self, c: int, side: int) -> bool:
        fc = self._front_cache
        if fc is None:
            return True
        rows = slice(0, 10) if side < 0 else slice(10, 20)
        avail = ~fc["used"][c, rows]
        if not np.any(avail):
            return False
        if np.any((fc["initial"][c, rows] > 0.5) & avail):
            return True
        if float(fc["raw_ev"][c, rows][avail].max()) >= 0.12:
            return True
        return False

    def _half_col_covered(self, c: int, side: int) -> bool:
        r0, r1 = (0, 10) if side < 0 else (10, 20)
        ver = self.col_ver[c]
        seen = sum(1 for r in range(r0, r1) if self.obs_ver[20 * c + r] == ver)
        return seen >= 10

    def _refresh_survey_flags(self) -> None:
        if self.checked >= self._max_views():
            self._unvisited_ready = False
            self._resurvey_ready = False
            return
        unvis = False
        resurv = False
        for c in range(4):
            for side in (-1, 1):
                if not self._half_col_has_stock(c, side):
                    continue
                if (c, side) not in self.visited and not self._half_col_covered(c, side):
                    unvis = True
                elif (c, side) in self.visited and self.visited_ver.get((c, side), -1) < self.col_ver[c]:
                    if not self._half_col_covered(c, side):
                        resurv = True
        self._unvisited_ready = unvis
        self._resurvey_ready = resurv

    # ------------------------------------------------------------------
    # Wrist Inspection & Opportunity Extraction
    # ------------------------------------------------------------------
    def inspect(self, c, mid, peaks, *, from_survey: bool = False):
        self.observed = (c, mid)
        self.remember(c, mid, peaks, from_survey=from_survey)
        self._refresh_survey_flags()

    def visits(self, delta, phi, n):
        # Associate by the measured cross-section, not the grid row requested
        # by the front camera. Neighbouring requests often resolve to the same
        # leaning piece. A newly tilted or displaced piece gets a fresh attempt.
        if self.observed is None:
            return 0
        col, mid = self.observed
        y = mid + delta
        return sum(
            1
            for c, pos, beta, k in self.misses
            if c == col and k == n and abs(pos - y) < 4.2 and abs(phi - beta) < 12.0
        )

    def _opp_misses(self, opp) -> int:
        c, y, phi, k = opp["col"], opp["y"], opp["phi"], opp["k"]
        return sum(
            1
            for mc, pos, beta, mk in self.misses
            if mc == c and mk == k and abs(pos - y) < 4.5 and abs(phi - beta) < 14.0
        )

    def _opp_is_dry(self, opp, source_xy_mm) -> bool:
        if not self.dry:
            return False
        c, y_mm, k = opp["col"], opp["y"], opp["k"]
        for _dx, _dy, yaw, dk, _age, dcol, dy_rel in self.dry:
            if dcol != c or dk != k:
                continue
            if abs(dy_rel - y_mm) < 6.4 and abs(yaw) < 12.0:
                return True
        return False

    def _record_failed_spot(self, col: int, y_mm: float, hard: int) -> None:
        ver = self.col_ver[col]
        for i, (fc, fy, fver, fhard) in enumerate(self.failed_spots):
            if fc == col and fver == ver and abs(fy - y_mm) < 1.5:
                if hard > fhard:
                    self.failed_spots[i] = (fc, fy, fver, hard)
                return
        self.failed_spots.append((int(col), float(y_mm), int(ver), int(hard)))
        del self.failed_spots[:-96]

    def _opp_blocked_spatially(self, opp: dict, ver: int) -> bool:
        c = int(opp["col"])
        lo, hi = float(opp["y_lo"]) - 5.0, float(opp["y_hi"]) + 5.0
        for fc, fy, fver, hard in self.failed_spots:
            if fc == c and fver == ver and lo <= fy <= hi:
                if hard or opp["kind"] > 0 or opp["k"] > 1:
                    return True
        return False

    def _active_opps(self, used_80=None, source_xy_mm=None, max_kind: int = 3) -> list[dict]:
        cand = []
        for opp in self.opps:
            if opp["kind"] > max_kind:
                continue
            c = opp["col"]
            if self._opp_blocked_spatially(opp, self.col_ver[c]):
                continue
            if self._opp_misses(opp) >= (1 if (opp["kind"] > 0 or opp["k"] > 1) else 2):
                continue
            if source_xy_mm is not None and self._opp_is_dry(opp, source_xy_mm):
                continue
            if used_80 is not None:
                if any(used_80[s] > 0.5 and self.attempted_at[s] >= opp["born"] for s in opp["slots"]):
                    continue
            cand.append(opp)
        has_fresh_upright = any(o["kind"] == 0 and self._opp_misses(o) == 0 for o in cand)
        if not has_fresh_upright:
            return cand
        return [o for o in cand if not (o["kind"] == 0 and self._opp_misses(o) >= 1)]

    def has_good_upright(self) -> bool:
        fc = self._front_cache
        used_80 = fc["used"].reshape(80).astype(np.float32) if fc is not None else None
        return bool(self._active_opps(used_80=used_80, max_kind=0))

    def has_any_opp(self) -> bool:
        fc = self._front_cache
        used_80 = fc["used"].reshape(80).astype(np.float32) if fc is not None else None
        return bool(self._active_opps(used_80=used_80, max_kind=3))

    def aim(self, policy, delta, phi, n):
        if self.observed is None:
            return
        c, mid = self.observed
        y = mid + delta
        self.focus = (c, y, float(phi), n)
        self.last_aim_info = (c, y, float(phi), n)
        # Only carry the source slot that the wrist actually chose. A large
        # correction used to consume the original slot even when it stayed full.
        if n == 1:
            s = policy.state
            index = 20 * c + int(np.clip(round(9.5 + y / PITCH), 0, 19))
            old = int(s["selected_source"][0].argmax())
            if old // 20 == c and index != old and s["source_used"][0, index] < 0.5:
                sel = s["selected_source"].clone()
                if int((sel > 0.5).sum()) == 1:
                    sel.zero_()
                    sel[0, index] = 1.0
                    s["selected_source"] = sel
                    self.attempts.discard(old)
                    self.attempts.add(index)
                    self.sites.pop(index, None)
                    policy._active_recheck_slot = None

    def trial(self, policy):
        """Link unproductive descents to the observed pad position, not to a grid index."""
        mc = policy._motion_cache
        if mc.count > 4.5 or policy._rolling is not None or policy._bracing is not None:
            return
        # The lateral pinch uses different geometry and its own per-angle history.
        if policy._test_grip is not None:
            return
        tgt = mc.pick + _qrot_np(mc.pick_q, mc.group_local)
        x, y = tgt[:2] * 1e3
        angle = policy._grasp_reading
        yaw = float(angle[0]) if angle and isinstance(angle[0], (int, float)) else 0.0
        k = int(round(mc.count))
        if angle and angle[0] == "skip":
            return
        col = int(policy.state["selected_source"][0].argmax()) // 20
        sy_mm = float(policy.state["source_xy"][0, 1].item()) * 1e3
        if self.last_aim_info is None:
            self.last_aim_info = (col, float(y) - sy_mm, yaw, k)
        # Each failed empty pinch suppresses that same trajectory immediately.
        # A wider packet, a tilt or a different approach direction remains available.
        same = [
            r
            for r in self.dry
            if abs(r[0] - x) < 15.0
            and abs(r[1] - y) < 6.4
            and abs(r[2] - yaw) < 11.0
            and r[3] == k
        ]
        if same:
            policy._align_single = None
            self.focus = None
            policy._grasp_reading = ("change", round(float(x), 1), round(float(y), 1))
            from .prop import abort

            abort(policy)
            self.deflect(policy)
            self.note = "changing approach"
            return
        self.pending = self.requested = (float(x), float(y), yaw, k, col, float(y) - sy_mm)

    def contact(self, policy, obs):
        if self.pending is None:
            return
        eef = obs["observation.eef_pose"]
        if float(eef[2]) > 0.790:
            return
        mc = policy._motion_cache
        xy = (eef[:3] + _qrot_np(eef[3:7], mc.group_local))[:2] * 1000.0
        if abs(float(xy[1]) - self.pending[1]) < 11.0:
            new_y = float(xy[1])
            new_yr = self.pending[5] + (new_y - self.pending[1])
            self.pending = (float(xy[0]), new_y, self.pending[2], self.pending[3], self.pending[4], new_yr)

    def avoid(self, p, used, rejected):
        # For one or two selections prefer a different patch. When disordered/stalled,
        # keep failed dry pinches suppressed until changed evidence in that column.
        if not self.dry:
            return None
        active = self.wrist_disordered() or self.front_disordered or self._stalled()
        if (not active) and (self.picks - self.dry[-1][4] > 2):
            return None
        xyz = p["source_xyz"].reshape(1, 80, 3)
        bad = torch.zeros_like(used, dtype=torch.bool)
        records = self.dry[-16:] if active else self.dry[-4:]
        for x, y, a, k, age, _c, _yr in records:
            if (not active) and (self.picks - age > 2):
                continue
            bad |= (abs(xyz[:, :, 0] - x * 0.001) < 0.019) & (abs(xyz[:, :, 1] - y * 0.001) < 0.0064)
        occ = p["source_occupancy"].reshape(1, 80) > 0.5
        if bool((occ & ~bad & (used < 0.5) & (rejected < 0.5)).any()):
            return bad
        return None

    def suppressed_mask(self, policy, p, used, rejected):
        """When disordered/stalled, suppress wrist-confirmed empty/flat and failed slots."""
        if not self.is_active(policy):
            return None
        occ = p["source_occupancy"].reshape(1, 80) > 0.5
        avail_base = occ & (used < 0.5) & (rejected < 0.5)
        if not bool(avail_base.any()):
            return None

        ledge_slots = {s for o in self.opps if o["kind"] == 2 for s in o["slots"]}
        empty_bad = []
        flat_bad = []
        fail_bad = []
        for s in range(80):
            c = s // 20
            if self.obs_ver[s] == self.col_ver[c]:
                st = self.slot_state[s]
                if st == "empty":
                    empty_bad.append(s)
                elif st == "flat" and s not in ledge_slots:
                    flat_bad.append(s)
            if self.failed_slots.get(s, -1) == self.col_ver[c]:
                fail_bad.append(s)

        if not (empty_bad or flat_bad or fail_bad):
            return None

        # Prefer suppressing all three (empty + non-ledge flat + failed). If that leaves
        # zero front-occupied slots, relax flats first, then failed, keeping confirmed empties.
        for groups in (
            (empty_bad, flat_bad, fail_bad),
            (empty_bad, fail_bad),
            (empty_bad,),
        ):
            idxs = [s for g in groups for s in g]
            if not idxs:
                continue
            mask = torch.zeros_like(used, dtype=torch.bool)
            mask[0, idxs] = True
            if bool((avail_base & ~mask).any()):
                return mask
        return None

    def carried(self):
        self.no_gain = 0
        self.pending = self.requested = None
        self.focus = None
        self.stopped = 0
        self.active_kind = None
        self._pending_opp = None
        self.carried_count += 1

        # Changed evidence: lifting a cookie physically changes ONLY its local neighborhood
        # in the lifted column (~+-26 mm). Never wipe failure/flat memory in untouched regions!
        if self.last is not None:
            col = int(self.last)
            old_ver = self.col_ver[col]
            new_ver = old_ver + 1
            self.col_ver[col] = new_ver
            if self.last_pick_span is not None and self.last_pick_span[0] == col:
                y_lo, y_hi = self.last_pick_span[1], self.last_pick_span[2]
            elif self.orig_slots:
                ys = [(int(s) % 20 - 9.5) * PITCH for s in self.orig_slots if int(s) // 20 == col]
                y_lo, y_hi = (min(ys), max(ys)) if ys else (-100.0, 100.0)
            else:
                y_lo, y_hi = (-100.0, 100.0)

            # Invalidate immediate neighborhood (+-26 mm) in the lifted column so changed
            # neighbors can be re-evaluated with fresh evidence, while advancing untouched
            # rows and the untouched half-column to new_ver so their memory stays valid.
            lo_chg, hi_chg = y_lo - 26.0, y_hi + 26.0
            for r in range(20):
                yr = (r - 9.5) * PITCH
                s = 20 * col + r
                if lo_chg <= yr <= hi_chg:
                    self.obs_ver[s] = -1
                    self.slot_state[s] = ""
                    self.avoid_until.pop(s, None)
                    self.looks.pop(s, None)
                    self.failed_slots.pop(s, None)
                else:
                    if self.obs_ver[s] == old_ver:
                        self.obs_ver[s] = new_ver
                    if self.failed_slots.get(s, -1) == old_ver:
                        self.failed_slots[s] = new_ver
            if lo_chg >= 0.0 and self.visited_ver.get((col, -1), -1) == old_ver:
                self.visited_ver[(col, -1)] = new_ver
            if hi_chg <= 0.0 and self.visited_ver.get((col, 1), -1) == old_ver:
                self.visited_ver[(col, 1)] = new_ver
            # Prune misses, dry-pinch, and failed-spot records in the changed +-26 mm patch only;
            # keep failure memory intact for all other columns and distant rows.
            self.misses = [
                m for m in self.misses if not (m[0] == col and lo_chg <= m[1] <= hi_chg)
            ]
            self.dry = [
                d for d in self.dry if not (d[5] == col and lo_chg <= d[6] <= hi_chg)
            ]
            next_spots = []
            for fc, fy, fver, fhard in self.failed_spots:
                if fc == col and lo_chg <= fy <= hi_chg:
                    continue
                if fc == col and fver == old_ver:
                    fver = new_ver
                next_spots.append((fc, fy, fver, fhard))
            self.failed_spots = next_spots
            # Remove opportunities that overlapped the lifted cookie(s) or immediate +-11 mm neighbor.
            self.opps = [
                o
                for o in self.opps
                if not (o["col"] == col and o["y_lo"] <= y_hi + 11.0 and o["y_hi"] >= y_lo - 11.0)
            ]
            # Keep distant untouched opps in this column valid by updating their ver tag.
            for o in self.opps:
                if o["col"] == col:
                    o["ver"] = new_ver
        else:
            self.avoid_until.clear()
            self.looks.clear()
        self.last_aim_info = None
        self.last_pick_span = None
        self._refresh_survey_flags()

    def deflect(self, policy):
        # A close view can move the aim by a row. Cool down both the
        # original request and the destination if the plan was abandoned.
        self.stopped += 1
        active = self.is_active(policy)
        slots = np.flatnonzero(policy.state["selected_source"][0].detach().cpu().numpy() > 0.5)
        reading = policy._grasp_reading
        code = reading[0] if reading else ""
        for i in set((*self.orig_slots, *slots)):
            ii = int(i)
            prev = self.looks.get(ii)
            self.looks[ii] = self.picks
            if active:
                # In disordered/stalled mode, immediately suppress skipped/changed slots
                # until changed evidence or long cooldown (never loop back on next pick!).
                self.avoid_until[ii] = self.picks + (24 if code in ("skip", "change") else 14)
                self.failed_slots[ii] = self.col_ver[ii // 20]
                self.sites.pop(ii, None)
            else:
                if (prev is None or self.picks - prev > 8) and code != "change":
                    continue
                self.avoid_until[ii] = self.picks + min(12, 4 + self.stopped)
                self.sites.pop(ii, None)
        if self.observed is not None and code == "skip" and len(reading) >= 2 and isinstance(reading[1], (int, float)):
            col, mid = self.observed
            y_sk = mid + float(reading[1])
            phi_sk = float(reading[2]) if len(reading) >= 3 and isinstance(reading[2], (int, float)) else 90.0
            self._record_failed_spot(col, y_sk, hard=1)
            self.last_aim_info = (col, float(y_sk), phi_sk, max(1, len(slots)))
            if active:
                self.opps = [
                    o for o in self.opps if not (o["col"] == col and abs(o["y"] - y_sk) < 7.5)
                ]
        elif self.last_aim_info is not None:
            self._record_failed_spot(self.last_aim_info[0], self.last_aim_info[1], hard=1)
        elif slots.size > 0:
            for ii in slots:
                self._record_failed_spot(int(ii) // 20, (int(ii) % 20 - 9.5) * PITCH, hard=1)

    def on_replan(self, sel_tensor) -> None:
        self.active_kind = None
        self._pending_opp = None
        self.no_gain += 1
        slots = np.flatnonzero(sel_tensor.detach().cpu().numpy() > 0.5).tolist()
        for s in slots:
            si = int(s)
            self.avoid_until[si] = self.picks + 12
            self.failed_slots[si] = self.col_ver[si // 20]
            self.sites.pop(si, None)
        if self.last_aim_info is not None:
            self._record_failed_spot(self.last_aim_info[0], self.last_aim_info[1], hard=1)
        elif slots:
            for s in slots:
                si = int(s)
                self._record_failed_spot(si // 20, (si % 20 - 9.5) * PITCH, hard=1)
        if slots:
            col = int(slots[0]) // 20
            ys = [(int(s) % 20 - 9.5) * PITCH for s in slots]
            lo, hi = min(ys) - 4.5, max(ys) + 4.5
            self.opps = [
                o for o in self.opps if not (o["col"] == col and o["y_lo"] <= hi and o["y_hi"] >= lo)
            ]
        self.last_aim_info = None
        self._refresh_survey_flags()

    def retired(self, used):
        leave = [k for k, t in self.avoid_until.items() if t >= self.picks]
        if not leave:
            return None
        mask = used.new_zeros(used.shape)
        mask[0, leave] = 1.0
        return mask > 0.5

    def search_now(self):
        if self.checked >= self._max_views():
            self._force_survey = False
            return False
        if self._force_survey and (self._unvisited_ready or self._resurvey_ready):
            return True
        self._force_survey = False
        # Active disordered mode: survey unvisited half-columns proactively whenever
        # memory has no clean upright strip to harvest right now.
        if self.wrist_disordered() or self.front_disordered:
            if self.picks == 0 and self.front_disordered and (not self.wrist_disordered()) and (not self._front_base_sketchy):
                return False
            if (not self.has_good_upright()) and self._unvisited_ready:
                return True
            if (not self.has_any_opp()) and self._resurvey_ready:
                return True
            return False
        # Endgame stall after repeated failures: survey remaining unvisited/disturbed half-columns.
        if self._stalled() and self.last_probe != self.picks:
            if (not self.has_good_upright()) and self._unvisited_ready:
                return True
            if (not self.has_any_opp()) and self._resurvey_ready:
                return True
        # Ordinary easy-case fallback: identical stall threshold to baseline.
        stale = self.no_gain >= 4 or (self.avoid_until and self.no_gain >= 3)
        return bool(stale and self.last_probe != self.picks and len(self.visited) < 8)

    def ledges(self, policy, obs, center, peaks):
        """Detect recoverable flat-cookie ledges (prop/seam/stack) and isolated wall-rail flats."""
        from .prop import pairs

        if not peaks or self.observed is None:
            return
        col, mid = self.observed
        rgb = obs.get("observation.images.left_wrist")
        if rgb is None:
            return
        eef = obs["observation.eef_pose"]

        # Query prop.pairs() centered on each flat peak (since pairs() filters |y - ref_y| <= 10mm).
        flat_peaks = [p for p in peaks if _is_flat_peak(p) and p[3] >= 0.45 and abs(p[0]) <= 38.0]
        probe_dys = [0.0]
        seen_bins = {0}
        for fp in flat_peaks:
            b = int(round(fp[0] / 12.0))
            if b not in seen_bins:
                seen_bins.add(b)
                probe_dys.append(float(fp[0]))

        found_y = []
        for pdy in probe_dys:
            shifted_center = np.array([float(center[0]), float(center[1]) + pdy * 0.001], dtype=float)
            shifted_peaks = (
                peaks
                if abs(pdy) < 1e-6
                else [(q[0] - pdy, q[1], q[2], q[3], q[4], q[5]) for q in peaks]
            )
            for _dist, x, y, _edge, _side, gap in pairs(rgb, eef, policy.state, shifted_center, shifted_peaks):
                if any(abs(xx - x) < 8.0 and abs(yy - y) < 6.0 for xx, yy in policy._braced_at):
                    continue
                dy_rel = mid + (y - 1000.0 * float(center[1]))
                if abs(dy_rel) > 84.0:
                    continue
                if any(abs(fy - dy_rel) < 9.0 for fy in found_y):
                    continue
                found_y.append(dy_rel)
                idx = int(np.clip(round(9.5 + dy_rel / PITCH), 0, 19)) + col * 20
                if self.avoid_until.get(idx, -1) >= self.picks:
                    continue
                val = 1.6 + min(8.0, max(0.0, float(gap))) * 0.085
                if idx not in self.sites:
                    self.sites[idx] = (dy_rel, val, 2, self.picks)
                self._add_opp(
                    dict(
                        col=col,
                        y=float(dy_rel),
                        y_lo=float(dy_rel),
                        y_hi=float(dy_rel),
                        k=1,
                        kind=2,
                        phi=90.0,
                        score=float(val),
                        conf=0.85,
                        clear=float(max(0.0, gap)),
                        ver=self.col_ver[col],
                        born=self.picks,
                        slots=(idx,),
                    )
                )

        # Also index isolated flat cookies with a clear corridor to a tray end wall (rail / distant_rail).
        sy_mm = float(policy.state["source_xy"][0, 1].item()) * 1000.0
        for fp in flat_peaks:
            if fp[3] < 0.55 or abs(fp[0]) > 36.0:
                continue
            y_rel = mid + float(fp[0])
            if abs(y_rel) > 82.0 or any(abs(fy - y_rel) < 12.0 for fy in found_y):
                continue
            y_world = sy_mm + y_rel
            x_world = 1000.0 * float(center[0])
            if any(abs(xx - x_world) < 8.0 and abs(yy - y_world) < 8.0 for xx, yy in policy._braced_at):
                continue
            # Must be isolated from other visible cookies by at least 20 mm.
            if any(q is not fp and q[3] > 0.36 and abs(q[0] - fp[0]) < 20.0 for q in peaks):
                continue
            # Check corridor toward nearer tray wall (+-95 mm): no visible cookie between fp and wall.
            side_w = 1.0 if y_rel < 0.0 else -1.0
            wall_rel = -side_w * 95.0
            dist_wall = (y_rel - wall_rel) * side_w
            if not (17.9 < dist_wall < 96.0):
                continue
            # A short pivot directly at the rim is useful on the near
            # side. At long reach, preserve the alternative interior pick.
            if dist_wall <= 28. and (x_world > 155. or y_world > 397.):
                continue
            blocked_corridor = any(
                q is not fp and q[3] > 0.34 and 0.0 < (fp[0] - q[0]) * side_w < dist_wall
                for q in peaks
            )
            if blocked_corridor:
                continue
            idx = int(np.clip(round(9.5 + y_rel / PITCH), 0, 19)) + col * 20
            if self.avoid_until.get(idx, -1) >= self.picks:
                continue
            val = 1.15 if x_world <= 144.0 else 0.95
            if idx not in self.sites:
                self.sites[idx] = (y_rel, val, 2, self.picks)
            self._add_opp(
                dict(
                    col=col,
                    y=float(y_rel),
                    y_lo=float(y_rel),
                    y_hi=float(y_rel),
                    k=1,
                    kind=2,
                    phi=90.0,
                    score=float(val),
                    conf=float(fp[3]),
                    clear=float(dist_wall),
                    ver=self.col_ver[col],
                    born=self.picks,
                    slots=(idx,),
                )
            )

    def failed(self):
        self.no_gain += 1
        self.active_kind = None
        self._pending_opp = None
        if self.pending is not None:
            # Motion under contact can shift the fingers a full row. Both
            # the requested approach and the actual empty pinch failed.
            if self.requested is not None and (
                abs(self.requested[1] - self.pending[1]) > 1.0
                or abs(self.requested[0] - self.pending[0]) > 2.0
            ):
                rx, ry, ryaw, rk, rcol, ryr = self.requested
                self.dry.append((rx, ry, ryaw, rk, self.picks, rcol, ryr))
            px, py, pyaw, pk, pcol, pyr = self.pending
            self.dry.append((px, py, pyaw, pk, self.picks, pcol, pyr))
            del self.dry[:-32]
            self.pending = self.requested = None
        if self.focus is not None:
            self.misses.append(self.focus)
            del self.misses[:-64]
            fc, fy, _fphi, fk = self.focus
            self._record_failed_spot(fc, fy, hard=0)
            if self.wrist_disordered() or self.front_disordered or self._stalled():
                self.opps = [
                    o
                    for o in self.opps
                    if not (o["col"] == fc and o["k"] == fk and abs(o["y"] - fy) < 6.0)
                ]
            self.focus = None
        elif self.last_aim_info is not None:
            self.misses.append(self.last_aim_info)
            del self.misses[:-64]
            fc, fy, _fphi, fk = self.last_aim_info
            self._record_failed_spot(fc, fy, hard=0)
            if self.wrist_disordered() or self.front_disordered or self._stalled():
                self.opps = [
                    o
                    for o in self.opps
                    if not (o["col"] == fc and o["k"] == fk and abs(o["y"] - fy) < 6.0)
                ]
        elif self.orig_slots:
            for s in self.orig_slots:
                si = int(s)
                self._record_failed_spot(si // 20, (si % 20 - 9.5) * PITCH, hard=0)
        if self.orig_slots:
            for s in self.orig_slots:
                si = int(s)
                self.failed_slots[si] = self.col_ver[si // 20]
        self.last_aim_info = None
        self._refresh_survey_flags()

    def skip(self, policy, values, n):
        if self.observed is None:
            return
        active = self.is_active(policy)
        local = [v for v in values if abs(v[0]) < 10.5 + 4.42 * (n - 1) and v[3] > 0.32]
        if not local:
            if active and (len(values) > 0 or self.no_gain >= 1):
                # Confirmed empty air at pinch center in a valid wrist view: abort immediately
                # instead of burning ~70 steps closing on nothing.
                from .prop import abort

                policy._grasp_reading = ("skip", 0.0, 99.0)
                self.deflect(policy)
                abort(policy)
                return
            if not (policy._source_memory.has_failures and any(p[3] > 0.58 for p in values)):
                return
            # If only a gap is centered and both neighbours lie low, avoid
            # closing on the seam. No visible support for the current pinch.
            near = [p for p in values if abs(p[0]) < 26.0 and p[3] > 0.50]
            if not near or not all(abs(p[1]) > 70.0 or p[4][4] > 0.72 for p in near):
                return
            local = near
        v = min(local, key=lambda p: abs(p[0]))
        visit_lim = 1 if (active and abs(v[1]) >= 15.0 and (self.has_any_opp() or self._unvisited_ready)) else 2
        repeated = self.visits(v[0], v[1], n) >= visit_lim
        flat = any(p[3] > 0.50 for p in local) and all(
            (p[4][4] > 0.64 or abs(p[1]) >= 74.0) and p[2] < 765.9 for p in local
        )
        if flat or repeated:
            # No ledge or angled alternative was feasible in this view.
            # Retire the stale approach before touching the surrounding row.
            from .prop import abort

            policy._grasp_reading = ("skip", round(float(v[0]), 2), round(float(v[1]), 1))
            self.deflect(policy)
            abort(policy)
        else:
            self.aim(policy, v[0], v[1], n)

    def _add_opp(self, opp: dict) -> None:
        for i, old in enumerate(self.opps):
            if (
                old["col"] == opp["col"]
                and old["kind"] == opp["kind"]
                and old["k"] == opp["k"]
                and abs(old["y"] - opp["y"]) < 5.0
            ):
                if opp["score"] >= old["score"]:
                    self.opps[i] = opp
                return
        self.opps.append(opp)

    def remember(self, c, mid, v, *, from_survey: bool = False):
        # All distances relative to the source tray center in millimetres.
        # A new observation of the same patch replaces its older estimates.
        peaks = sorted(v, key=lambda p: p[0])
        if any(q[3] > 0.45 and (q[4][4] > 0.55 or abs(q[1]) > 74.0 or q[2] < 762.5) for q in peaks):
            peaks = refine_leaning_on_flat(peaks, mid)
        ver = self.col_ver[c]

        # Track wrist-confirmed disorder evidence (zero false positives on upright/mild-leaning rows).
        for p in peaks:
            y_abs = mid + float(p[0])
            if p[3] >= 0.55 and (p[4][4] >= 0.62 or (abs(p[1]) >= 74.0 and p[2] < 766.0)):
                self.wrist_flats.add((c, int(round(y_abs / 14.0))))
            elif p[3] >= 0.58 and 42.0 <= abs(p[1]) < 74.0 and float(p[4][1:4].sum()) >= 0.65:
                self.wrist_steep.add((c, int(round(y_abs / 14.0))))

        # Replace older estimates in the freshly observed strip. On non-survey approach passes
        # (which do not re-run ledges()), preserve kind==2 ledge opps while a flat peak remains there.
        strip_r = 45.5 if from_survey else 38.0
        for idx, site in list(self.sites.items()):
            if idx // 20 == c and abs(site[0] - mid) < strip_r:
                del self.sites[idx]
        flat_ys = [mid + float(q[0]) for q in peaks if q[3] >= 0.40 and _is_flat_peak(q)]
        kept_opps = []
        for o in self.opps:
            if o["col"] == c and abs(o["y"] - mid) < strip_r:
                if (not from_survey) and o["kind"] == 2 and any(abs(fy - o["y"]) < 10.0 for fy in flat_ys):
                    kept_opps.append(o)
                continue
            kept_opps.append(o)
        self.opps = kept_opps

        # Classify every grid row inside the reliable FOV [mid - 41.5, mid + 41.5].
        for r in range(20):
            yr = (r - 9.5) * PITCH
            if abs(yr - mid) > 41.5:
                continue
            s = 20 * c + r
            self.obs_ver[s] = ver
            self.obs_at[s] = self.picks
            near = [p for p in peaks if p[3] >= 0.30 and abs((mid + p[0]) - yr) <= 7.0]
            if not near:
                self.slot_state[s] = "empty"
            else:
                p0 = min(near, key=lambda q: abs((mid + q[0]) - yr))
                if _is_flat_peak(p0):
                    self.slot_state[s] = "flat"
                elif _is_upright_peak(p0):
                    self.slot_state[s] = "upright"
                elif _is_tilt_good_peak(p0):
                    self.slot_state[s] = "tilt_good"
                else:
                    self.slot_state[s] = "tilt_hard"

        # Helper to find nearest real obstacle peak outside [a, b), aligned with reselect.py.
        def _outer_clearance(a: int, b: int, upright_grp: bool, phi_grp: float):
            lo_dy = peaks[a][0]
            hi_dy = peaks[b - 1][0]
            left = next((peaks[j] for j in range(a - 1, -1, -1) if peaks[j][3] >= 0.34), None)
            right = next((peaks[j] for j in range(b, len(peaks)) if peaks[j][3] >= 0.34), None)
            min_clr = 45.0
            caution = 0.0
            for direction, q, edge in ((-1, left, lo_dy), (1, right, hi_dy)):
                if q is None:
                    continue
                d = abs(edge - q[0])
                if upright_grp:
                    if _is_flat_peak(q):
                        req_f = 9.0 if q[2] < 764.5 else 15.0
                        if d < req_f:
                            return None
                        if d < 12.0:
                            caution += 0.30
                    elif abs(q[1]) <= 15.0:
                        if d < 8.35:
                            return None
                    else:
                        if _lean_intrudes_upright(direction, q, d) or d < 9.3:
                            return None
                        if d < 13.0:
                            caution += 0.45
                else:
                    if _is_flat_peak(q):
                        if d < 7.5:
                            return None
                    elif direction * phi_grp < 0.0 and q[1] * phi_grp > 0.0 and abs(q[1]) >= abs(phi_grp) + 8.0:
                        if d < 10.5:
                            return None
                    else:
                        req = 11.5 if (direction * phi_grp < 0.0) else 15.0
                        if d < req:
                            return None
                if d < min_clr:
                    min_clr = d
            return min_clr, caution

        # 1) Extract clean UPRIGHT runs (k = 1..4) — highest priority!
        n_pk = len(peaks)
        for a in range(n_pk):
            if not _is_upright_peak(peaks[a]):
                continue
            for k in range(1, min(4, n_pk - a) + 1):
                b = a + k
                grp = peaks[a:b]
                if not all(_is_upright_peak(p) for p in grp):
                    break
                if k > 1:
                    diffs = [grp[j + 1][0] - grp[j][0] for j in range(k - 1)]
                    if min(diffs) < 5.6 or max(diffs) > 10.6:
                        break
                lo_dy, hi_dy = grp[0][0], grp[-1][0]
                if abs(lo_dy) > 46.0 or abs(hi_dy) > 46.0:
                    continue
                y_lo, y_hi = mid + lo_dy, mid + hi_dy
                if abs(y_lo) > 91.5 or abs(y_hi) > 91.5:
                    continue
                clr_res = _outer_clearance(a, b, True, 0.0)
                if clr_res is None:
                    continue
                min_clr, caution = clr_res
                min_conf = min(p[3] for p in grp)
                phi_mean = float(np.mean([p[1] for p in grp]))
                y_mid = 0.5 * (y_lo + y_hi)
                r0 = int(np.clip(round(9.5 + y_mid / PITCH - 0.5 * (k - 1)), 0, 20 - k))
                slots = tuple(20 * c + r0 + j for j in range(k))
                val = float(2.6 * min_conf + 0.05 * min(24.0, min_clr) - 0.015 * abs(phi_mean) - caution)
                self._add_opp(
                    dict(
                        col=c,
                        y=float(y_mid),
                        y_lo=float(y_lo),
                        y_hi=float(y_hi),
                        k=k,
                        kind=0,
                        phi=phi_mean,
                        score=val,
                        conf=float(min_conf),
                        clear=float(min_clr),
                        ver=ver,
                        born=self.picks,
                        slots=slots,
                    )
                )
                if k == 1:
                    ix = slots[0]
                    if ix not in self.attempts or (min_clr > 10.0 and min_conf > 0.82 and self.visits(lo_dy, phi_mean, 1) < 2):
                        if ix not in self.sites or self.sites[ix][1] < val:
                            self.sites[ix] = (float(y_mid), val, 0, self.picks)

        # 2) Extract clean MODERATE TILTED singles (k=1) and clean TILTED GROUPS (k=2..3).
        for a in range(n_pk):
            p = peaks[a]
            dy, phi, z, score, cat, dx = p
            y_abs = mid + dy
            if abs(dy) <= 45.5 and abs(y_abs) <= 91.0 and not _wall_blocked(mid, dy, phi):
                if _is_tilt_good_peak(p):
                    clr_res = _outer_clearance(a, a + 1, False, phi)
                    if clr_res is not None:
                        min_clr, _ = clr_res
                        ix = 20 * c + int(np.clip(round(9.5 + y_abs / PITCH), 0, 19))
                        val = float(2.2 * score + 0.04 * min(22.0, min_clr) - 0.025 * abs(phi))
                        self._add_opp(
                            dict(
                                col=c,
                                y=float(y_abs),
                                y_lo=float(y_abs),
                                y_hi=float(y_abs),
                                k=1,
                                kind=1,
                                phi=float(phi),
                                score=val,
                                conf=float(score),
                                clear=float(min_clr),
                                ver=ver,
                                born=self.picks,
                                slots=(ix,),
                            )
                        )
                        if ix not in self.attempts and (ix not in self.sites or self.sites[ix][1] < val):
                            self.sites[ix] = (float(y_abs), val, 1, self.picks)
                elif _is_tilt_hard_peak(p) or (_is_tilt_guide_peak(p) and _guide_clear(peaks, dy, phi, mid)):
                    clr_res = _outer_clearance(a, a + 1, False, phi)
                    if clr_res is not None:
                        min_clr, _ = clr_res
                        ix = 20 * c + int(np.clip(round(9.5 + y_abs / PITCH), 0, 19))
                        val = float(1.8 * score + 0.03 * min(20.0, min_clr) - 0.03 * abs(phi))
                        self._add_opp(
                            dict(
                                col=c,
                                y=float(y_abs),
                                y_lo=float(y_abs),
                                y_hi=float(y_abs),
                                k=1,
                                kind=3,
                                phi=float(phi),
                                score=val,
                                conf=float(score),
                                clear=float(min_clr),
                                ver=ver,
                                born=self.picks,
                                slots=(ix,),
                            )
                        )

            # Tilted bundles k=2..3 matching bundle.py geometry & feasibility.
            for k in (2, 3):
                b = a + k
                if b > n_pk:
                    break
                grp = peaks[a:b]
                if any(abs(q[0]) > 45.0 for q in grp):
                    break
                a_med = _valid_run(grp, True, mid)
                if a_med is None:
                    continue
                lo_dy, hi_dy = grp[0][0], grp[-1][0]
                y_lo, y_hi = mid + lo_dy, mid + hi_dy
                if abs(y_lo) > 91.0 or abs(y_hi) > 91.0:
                    continue
                nbrs = []
                if a > 0:
                    nbrs.append((-1, peaks[a - 1], lo_dy - peaks[a - 1][0]))
                if b < n_pk:
                    nbrs.append((1, peaks[b], peaks[b][0] - hi_dy))
                clear_b, under_flat_b = _neighbor_clear(nbrs, a_med, True)
                if not clear_b:
                    continue
                z_med = float(np.median([q[2] for q in grp]))
                if not bundle_geometry(k, a_med, lo_dy, hi_dy, z_med, toppled=True, under_flat=under_flat_b)["feasible"]:
                    continue
                y_mid = 0.5 * (y_lo + y_hi)
                r0 = int(np.clip(round(9.5 + y_mid / PITCH - 0.5 * (k - 1)), 0, 20 - k))
                slots = tuple(20 * c + r0 + j for j in range(k))
                min_conf = float(min(q[3] for q in grp))
                val = float(2.1 * min_conf + 0.5 * k - 0.02 * abs(a_med))
                self._add_opp(
                    dict(
                        col=c,
                        y=float(y_mid),
                        y_lo=float(y_lo),
                        y_hi=float(y_hi),
                        k=k,
                        kind=1,
                        phi=float(a_med),
                        score=val,
                        conf=min_conf,
                        clear=14.0,
                        ver=ver,
                        born=self.picks,
                        slots=slots,
                    )
                )

        # 3) Overhanging-end single peels from valid multi-cookie leaning stacks (m >= 2).
        seen_peel = set()
        for a in range(n_pk - 1):
            for m in range(n_pk - a, 1, -1):
                grp = peaks[a : a + m]
                a_med = _valid_run(grp, True, mid)
                if a_med is None:
                    continue
                if a_med > 0.0:
                    end_idx = a
                    end_v = grp[0]
                    d_nbr = grp[1][0] - grp[0][0]
                    open_nbrs = [(-1, peaks[a - 1], end_v[0] - peaks[a - 1][0])] if a > 0 else []
                else:
                    end_idx = a + m - 1
                    end_v = grp[-1]
                    d_nbr = grp[-1][0] - grp[-2][0]
                    open_nbrs = [(1, peaks[a + m], peaks[a + m][0] - end_v[0])] if a + m < n_pk else []
                if end_idx in seen_peel:
                    continue
                dy0, z0 = float(end_v[0]), float(end_v[2])
                y_abs = mid + dy0
                if abs(dy0) > 45.0 or abs(y_abs) > 91.0:
                    continue
                clear_p, _ = _neighbor_clear(open_nbrs, a_med, True)
                if not clear_p:
                    continue
                if not any(peel_geometry(a_med, d_nbr, dy0, z0, Q0, roll_cap=rc) is not None for rc in (40.0, 35.0)):
                    continue
                seen_peel.add(end_idx)
                ix = 20 * c + int(np.clip(round(9.5 + y_abs / PITCH), 0, 19))
                val = float(1.75 * float(end_v[3]) + 0.15 * min(m, 4) - 0.022 * abs(a_med))
                self._add_opp(
                    dict(
                        col=c,
                        y=float(y_abs),
                        y_lo=float(y_abs),
                        y_hi=float(y_abs),
                        k=1,
                        kind=1,
                        phi=float(a_med),
                        score=val,
                        conf=float(end_v[3]),
                        clear=12.2,
                        ver=ver,
                        born=self.picks,
                        slots=(ix,),
                    )
                )
                break

        # Mark half-column visited only when the pass actually covered all 10 rows (including Row 0/19).
        if abs(abs(mid) - SURVEY_MID_MM) < 3.0:
            side = 1 if mid > 0.0 else -1
            self.visited.add((c, side))
            self.visited_ver[(c, side)] = ver
        for side in (-1, 1):
            if self._half_col_covered(c, side):
                self.visited.add((c, side))
                self.visited_ver[(c, side)] = ver

    def take(self, slots):
        self.avoid_until = {i: t for i, t in self.avoid_until.items() if t > self.picks}
        self.orig_slots = tuple(slots)
        self.pending = self.requested = None
        self.focus = None
        self.observed = None
        if not slots:
            self._pending_opp = None
            self.active_kind = None
            return
        self.picks += 1
        self.pair_hits = 0
        self.cooldown = 0
        col = int(slots[0]) // 20
        self.last = col

        if self._pending_opp is not None and self._pending_opp["col"] == col:
            opp = self._pending_opp
            self.active_kind = int(opp["kind"])
            self.last_aim_info = (col, opp["y"], opp["phi"], opp["k"])
            self.last_pick_span = (col, opp["y_lo"], opp["y_hi"])
        else:
            self.active_kind = None
            ys = [(int(s) % 20 - 9.5) * PITCH for s in slots]
            self.last_pick_span = (col, min(ys), max(ys))
            self.last_aim_info = (col, float(np.mean(ys)), 0.0, len(slots))
        self._pending_opp = None

        for s in slots:
            si = int(s)
            self.attempts.add(si)
            self.attempted_at[si] = self.picks
            self.sites.pop(si, None)

        # Only prune sites/opps in the immediate neighborhood of this pick; NEVER expire
        # untouched columns after a fixed pick count!
        if self.last_pick_span is not None:
            _, p_lo, p_hi = self.last_pick_span
            self.opps = [
                o
                for o in self.opps
                if not (o["col"] == col and o["y_lo"] <= p_hi + 10.5 and o["y_hi"] >= p_lo - 10.5)
            ]
        for s in list(self.sites):
            if s // 20 == col and min(abs(s - int(j)) for j in slots) <= 1:
                del self.sites[s]
        self._refresh_survey_flags()

    # ------------------------------------------------------------------
    # Direct Opportunity-Driven Selection for Disordered / Stalled Trays
    # ------------------------------------------------------------------
    def _can_start_view(self, policy) -> bool:
        st = policy.state
        return bool(
            st["phase"][0, 0] > 0.5
            and st["calibration_locked"][0, 0] > 0.5
            and st["source_geometry_known"][0, 0] > 0.5
            and st["initial_target_known"][0, 0] > 0.5
            and st["halt_request"][0, 0] < 0.5
            and self.remaining(policy)
        )

    def plan_pick(
        self,
        policy,
        p,
        base_plan,
        source_used,
        source_rejected,
        source_hazard,
        incomplete_cols,
        committed,
        trows_np,
        thalf_np,
        tpose_np,
        target_fill_edge,
        *,
        need_multigap: bool,
        two_boxes: bool,
        is_narrow_src: bool,
        col_world_center,
        rp_info,
    ):
        """Return a verified pick plan from wrist opportunity memory when disordered/stalled."""
        if not self.is_active(policy):
            return None
        if need_multigap or float(p["source_valid"].reshape(-1)[0].item()) <= 0.5:
            return None

        # If we have no clean upright strip in memory yet and can survey an unvisited half-column,
        # hold select for this single step so act() immediately launches a 25-step wrist survey.
        if self.search_now() and self._can_start_view(policy):
            return dict(base_plan, valid=torch.zeros_like(base_plan["valid"]))

        used_80 = source_used.reshape(80).detach().cpu().numpy()
        rej_80 = source_rejected.reshape(80).detach().cpu().numpy()
        source_xy_mm = p["source_xy"][0].detach().cpu().numpy() * 1000.0
        active_opps = self._active_opps(used_80=used_80, source_xy_mm=source_xy_mm, max_kind=3)
        if is_narrow_src:
            active_opps = [o for o in active_opps if o["k"] == 1]
        if not active_opps:
            if (
                (self._unvisited_ready or self._resurvey_ready)
                and self._can_start_view(policy)
                and not (
                    self.picks == 0
                    and self.front_disordered
                    and (not self.wrist_disordered())
                    and (not self._front_base_sketchy)
                )
            ):
                self._force_survey = True
                return dict(base_plan, valid=torch.zeros_like(base_plan["valid"]))
            return None

        device = p["source_occupancy"].device
        dtype = p["source_occupancy"].dtype
        s_xyz_80 = p["source_xyz"].reshape(1, 80, 3)
        tfe_np = target_fill_edge[0].detach().cpu().numpy().reshape(2, 2)

        # Precompute target placement geometry for each (b, c, k) in incomplete_cols.
        tgt_slots = {}
        for bi, ci, rem, _ in incomplete_cols:
            rows_b = int(round(float(trows_np[bi])))
            inner_hy = float(thalf_np[bi, 1]) - 0.006
            n_placed = int(round(float(committed[bi, ci, :rows_b].sum())))
            if n_placed >= rows_b:
                continue
            edge = float(tfe_np[bi, ci]) if n_placed > 0 else -inner_hy
            empty_r = [r for r in range(rows_b) if committed[bi, ci, r] < 0.5]
            for k in range(1, min(4, rem) + 1):
                pkt_w = k * COOKIE_THICK
                over_gap = False
                phys_gap = 0.050
                if k == 1:
                    end_margin = (0.0160 if inner_hy > 0.055 else 0.0102) if rows_b >= 8 else 0.0124
                    pitch_s = (2.0 * inner_hy - end_margin) / max(1, rows_b - 1)
                    py = float(np.clip((-inner_hy + 0.5 * end_margin) + n_placed * pitch_s, -inner_hy + 0.0046, inner_hy - 0.0046))
                    nbr_clear = pitch_s - 0.0032
                    if n_placed == rows_b - 1 and -inner_hy < edge < inner_hy - 0.0092:
                        py = float(np.clip(0.5 * (edge + inner_hy), -inner_hy + 0.0046, inner_hy - 0.0046))
                        nbr_clear = py - edge
                    if n_placed > 0 and edge > -inner_hy + 0.001 and py < edge + 0.0064:
                        rem_span = inner_hy - edge
                        rem_slack = rem_span - rem * COOKIE_THICK
                        gap_s = rem_slack / float(rem + 1)
                        if gap_s >= 0.0018:
                            max_y = inner_hy - (0.0080 if (rows_b >= 8 and inner_hy > 0.055) else 0.0046)
                            py = min(max_y, max(py, edge + gap_s + 0.5 * COOKIE_THICK))
                            nbr_clear = min(nbr_clear, py - edge)
                        elif edge > py - 0.0052:
                            if rem <= 1:
                                py = 0.5 * (edge + inner_hy)
                            elif rem_slack >= 0.0:
                                py = edge + gap_s + 0.5 * COOKIE_THICK
                            else:
                                py = edge + 0.0034
                            over_gap = min(py - edge, inner_hy - py) < 0.0052
                            hi_s = inner_hy - (0.0032 if over_gap else 0.0046)
                            lo_s = min(hi_s, edge + 0.0032)
                            py = float(np.clip(py, lo_s, hi_s))
                            nbr_clear = py - edge
                    wall_dist = inner_hy - abs(py)
                    phys_gap = float(max(0.007, min(2.0 * wall_dist, pitch_s)))
                    if n_placed > 0 and edge > -inner_hy + 0.001:
                        nbr_clear = min(nbr_clear, py - edge)
                    safe_gap = min(
                        0.0096,
                        max(COOKIE_THICK + 0.0014, min(max(0.0, 2.0 * (wall_dist - 0.0022)), max(0.0, 2.0 * (nbr_clear - 0.0028)))),
                    )
                    rl = float(np.clip((safe_gap - 0.0053616) / 0.085, 0.0279, 0.052))
                else:
                    slack = inner_hy - edge - rem * COOKIE_THICK
                    if n_placed > 0:
                        if k == rem:
                            py = 0.5 * (edge + inner_hy)
                        else:
                            py = edge + slack / float(max(1, rem + 1)) + 0.5 * pkt_w
                        obs_d = min(py - edge, inner_hy - py)
                        free_g = 2.0 * max(0.0, obs_d - 0.003)
                        if free_g < pkt_w + 0.0008:
                            continue
                        free_g = min(free_g, 2.0 * max(0.0, inner_hy - abs(py) - 0.003))
                    else:
                        if k == rem:
                            py = 0.0
                            free_g = 2.0 * max(0.0, inner_hy - 0.003)
                        elif inner_hy < 0.055:
                            slk_p = max(0.0, 2.0 * inner_hy - rows_b * COOKIE_THICK)
                            pad_p = max(0.0044 if k >= 4 else 0.0040, slk_p / float(rows_b + 1))
                            py_p = -inner_hy + pad_p + 0.5 * pkt_w
                            fg_p = 2.0 * max(0.0, inner_hy - abs(py_p) - 0.003)
                            min_pl = 0.0026 if k >= 4 else 0.0018
                            if fg_p >= pkt_w + min_pl:
                                py, free_g = py_p, fg_p
                            else:
                                py = -inner_hy + slack / float(max(1, rem + 1)) + 0.5 * pkt_w
                                free_g = 2.0 * max(0.0, inner_hy - abs(py) - 0.003)
                        else:
                            py = -inner_hy + slack / float(max(1, rem + 1)) + 0.5 * pkt_w
                            free_g = 2.0 * max(0.0, inner_hy - abs(py) - 0.003)
                    if free_g < pkt_w + 0.0008:
                        continue
                    rl = float(np.clip((free_g - 0.0053616) / 0.085, 0.0, 1.0))
                tc_t, ty_t = col_world_center(bi, ci, py)
                tgt_slots[(bi, ci, k)] = (py, rl, over_gap, phys_gap, tc_t, ty_t, empty_r[:k])

        if not tgt_slots:
            return None

        # Only consider the highest-priority available kind tier first, falling through
        # only if no opportunity in that tier is IK-reachable / target-compatible.
        src_y_m = float(p["source_xy"][0, 1].item())
        candidates = []
        direct_supply = {}
        for opp in active_opps:
            c = int(opp["col"])
            k = int(opp["k"])
            # Map to closest unused contiguous slots in column c when possible.
            r0 = int(np.clip(round(9.5 + opp["y"] / PITCH - 0.5 * (k - 1)), 0, 20 - k))
            if k == 1 and used_80[20 * c + r0] > 0.5:
                alt_rs = [
                    rr
                    for rr in (r0 - 1, r0 + 1)
                    if 0 <= rr < 20
                    and used_80[20 * c + rr] < 0.5
                    and abs((rr - 9.5) * PITCH - opp["y"]) < 11.0
                ]
                if alt_rs:
                    r0 = min(alt_rs, key=lambda rr: abs((rr - 9.5) * PITCH - opp["y"]))
            slot_ids = [20 * c + r0 + j for j in range(k)]
            sm = torch.zeros((1, 80), device=device, dtype=dtype)
            sm[0, slot_ids] = 1.0
            slot_center = (s_xyz_80 * sm[..., None]).sum(1) / float(k)
            y_tgt = src_y_m + opp["y"] * 0.001
            y_slot = float(slot_center[0, 1].item())
            y_clamped = float(np.clip(y_tgt, y_slot - 0.011, y_slot + 0.011))
            src_c = slot_center.clone()
            src_c[0, 1] = y_clamped
            scol_t = torch.full((1, 1), float(c), device=device, dtype=dtype)

            for (bi, ci, tk), tinfo in tgt_slots.items():
                if tk != k:
                    continue
                py, rl, over_gap, phys_gap, tc_t, ty_t, empty_r = tinfo
                v_ok, d_ok, pitch_val = rp_info(src_c, scol_t, tc_t, ty_t)
                if not v_ok:
                    continue
                if opp["kind"] == 0 and d_ok:
                    direct_supply[(bi, ci)] = direct_supply.get((bi, ci), 0) + k
                candidates.append(
                    (opp, bi, ci, slot_ids, sm, src_c, scol_t, py, rl, over_gap, phys_gap, tc_t, ty_t, empty_r, d_ok, pitch_val)
                )

        if not candidates:
            if (self._unvisited_ready or self._resurvey_ready) and self._can_start_view(policy):
                self._force_survey = True
                return dict(base_plan, valid=torch.zeros_like(base_plan["valid"]))
            return None

        if (
            (not any(item[0]["kind"] == 0 for item in candidates))
            and self._unvisited_ready
            and self._can_start_view(policy)
        ):
            self._force_survey = True
            return dict(base_plan, valid=torch.zeros_like(base_plan["valid"]))

        def _rank_key(item):
            opp, bi, ci, _sids, _sm, _sc, _scol, _py, _rl, _og, _pg, _tc, _ty, _er, d_ok, pitch_val = item
            k_pref = opp["k"] if opp["kind"] == 0 else min(opp["k"], 2)
            # On two-box trays, prefer servicing the more kinematically constrained target column first.
            sup_key = direct_supply.get((bi, ci), 99) if (two_boxes and opp["kind"] == 0) else 0
            return (
                int(opp["kind"]),
                0 if d_ok else 1,
                0 if abs(pitch_val) <= 22.0 else 1,
                -int(k_pref),
                int(sup_key),
                round(-float(opp["score"]) + 0.14 * float(opp["col"]), 4),
                int(bi),
                int(ci),
            )

        best = min(candidates, key=_rank_key)
        opp, bi, ci, slot_ids, sm, src_c, scol_t, py, rl, over_gap, phys_gap, tc_t, ty_t, empty_r, _d_ok, _pv = best

        tm_arr = np.zeros((1, 2, 2, 10), dtype=np.float32)
        for r in empty_r:
            tm_arr[0, bi, ci, r] = 1.0
        tm = torch.from_numpy(tm_arr.reshape(1, 40)).to(device=device, dtype=dtype)

        out = dict(base_plan)
        out.update(
            {
                "valid": p["source_valid"].reshape(1, 1).to(dtype),
                "count": torch.tensor([[float(opp["k"])]], device=device, dtype=dtype),
                "source_mask": sm,
                "target_mask": tm,
                "source_center": src_c,
                "source_col": scol_t,
                "target_center": tc_t,
                "target_yaw": ty_t,
                "placement_local_y": torch.tensor([[float(py)]], device=device, dtype=dtype),
                "release_limit": torch.tensor([[float(rl)]], device=device, dtype=dtype),
            }
        )
        if opp["k"] == 1:
            policy._single_phys_gap = phys_gap
            if over_gap:
                policy._over_gap = True
        policy._pending_relax_avoid_col = int(opp["col"])
        rej_slots = [s for s in slot_ids if rej_80[s] > 0.5]
        if rej_slots:
            policy._pending_survey_unreject = rej_slots
        policy._pending_selection_meta = {"visual_fallen": False}
        self._pending_opp = opp
        return out

    def offer(self, policy, candidates, used, rejected, avoid):
        active = self.is_active(policy)
        if self.avoid_until:
            filtered = [p for p in candidates if self.avoid_until.get(int(p["slot"]), -1) < self.picks]
            if filtered or active:
                candidates = filtered
        if active:
            ledge_slots = {s for o in self.opps if o["kind"] == 2 for s in o["slots"]}
            clean_cands = []
            for cand in candidates:
                s = int(cand["slot"])
                c = s // 20
                if self.obs_ver[s] == self.col_ver[c] and self.slot_state[s] in ("empty", "flat") and s not in ledge_slots:
                    continue
                if self.failed_slots.get(s, -1) == self.col_ver[c]:
                    continue
                clean_cands.append(cand)
            if clean_cands or self.opps:
                candidates = clean_cands
        if not self.sites and not self.opps:
            return candidates
        st = policy.state
        if not bool(st["phase"][0, 0] > 0.5):
            return candidates
        blocked = float(st["blocked_age"][0, 0])
        if (not active) and blocked < 3 and policy._source_memory.total_failures < 2:
            return candidates

        out = []
        used_80 = used.reshape(80).detach().cpu().numpy()
        seen_slots = set()
        for opp in self._active_opps(used_80=used_80, max_kind=3):
            if opp["k"] != 1:
                continue
            c = int(opp["col"])
            s = int(opp["slots"][0])
            if used[0, s] > 0.5:
                r0 = s % 20
                alt_rs = [
                    rr
                    for rr in (r0 - 1, r0 + 1)
                    if 0 <= rr < 20
                    and used[0, 20 * c + rr] < 0.5
                    and abs((rr - 9.5) * PITCH - opp["y"]) < 11.0
                ]
                if alt_rs:
                    s = 20 * c + min(alt_rs, key=lambda rr: abs((rr - 9.5) * PITCH - opp["y"]))
            if s in seen_slots or used[0, s] > 0.5:
                continue
            if rejected[0, s] > 0.5 and (not active) and (blocked < 4 or policy._source_memory.wrist_reconfirmed_empty[s]) and not (opp["kind"] == 2 and self.no_gain >= 3):
                continue
            tier = -1 if opp["kind"] == 0 else (1 if opp["kind"] == 1 else (2 if opp["kind"] == 2 else 3))
            seen_slots.add(s)
            out.append(
                dict(
                    slot=s,
                    col=opp["col"],
                    tier=tier,
                    score=float(opp["score"]) - 0.02 * (self.picks - opp["born"]),
                    needs_unreject=bool(rejected[0, s] > 0.5),
                    needs_relax_avoid=True,
                    dy=float(opp["y"]),
                )
            )
        if not out:
            return candidates
        out.extend(p for p in candidates if int(p["slot"]) not in seen_slots)
        return sorted(out, key=lambda d: (d["tier"], -d["score"], d["slot"]))

    def remaining(self, policy):
        s = policy.state
        q = _quota_mask(policy).reshape(-1)
        ledger = np.maximum.reduce(
            [
                s[k][0].detach().cpu().numpy()
                for k in ("initial_target_mask", "target_committed", "target_reserved")
            ]
        )
        return float(q @ (1.0 - ledger)) > 0.5

    def next_view(self, policy, obs):
        st = policy.state
        if not self._can_start_view(policy):
            return None
        blocked = int(st["blocked_age"][0, 0])
        if blocked < self.cooldown and not self.search_now():
            return None
        if self.checked >= self._max_views():
            self._unvisited_ready = False
            self._resurvey_ready = False
            return None
        forced = bool(self._force_survey)
        self._force_survey = False
        self.last_probe = self.picks
        sy = st["source_xy"][0].detach().cpu().numpy().copy()
        eef = np.asarray(obs["observation.eef_pose"][:7])
        avail = (1.0 - st["source_used"][0]).detach().cpu().numpy().reshape(4, 20)
        initial = st["source_initial_inventory"][0].detach().cpu().numpy().reshape(4, 20)
        fc = self._front_cache
        col_step = 0.0504 if st["source_layout"][0, 0] > 0.5 else 0.0544

        def _collect(resurvey: bool, wall_fallback: bool = False):
            items = []
            for c in range(4):
                for side in (-1, 1):
                    if not resurvey:
                        if (c, side) in self.visited or self._half_col_covered(c, side):
                            continue
                    else:
                        if (c, side) not in self.visited or self.visited_ver.get((c, side), -1) >= self.col_ver[c]:
                            continue
                        if self._half_col_covered(c, side):
                            continue
                    rows = slice(0, 10) if side < 0 else slice(10, 20)
                    if not np.any(avail[c, rows] > 0.5):
                        continue
                    if fc is not None and not self._half_col_has_stock(c, side):
                        if not (
                            wall_fallback
                            and side < 0
                            and (
                                avail[c, 0] > 0.5
                                or float(fc["raw_ev"][c, rows][avail[c, rows] > 0.5].max()) >= 0.06
                            )
                        ):
                            continue
                    xy = sy + np.array([(c - 1.5) * col_step, side * (SURVEY_MID_MM * 0.001)])
                    amt = float(initial[c, rows] @ avail[c, rows])
                    up_hint = 0.0
                    if fc is not None:
                        av_r = avail[c, rows] > 0.5
                        up_hint = float(
                            ((fc["stable"][c, rows] > 0.55) | ((fc["score"][c, rows] > 0.55) & (fc["tipped"][c, rows] < 0.45)))[av_r].sum()
                        )
                    far_pen = 0.075 if (c == 3 and xy[0] > 0.215) else 0.0
                    cost = (
                        float(np.linalg.norm(xy - eef[:2]))
                        + c * 0.022
                        + far_pen
                        - min(6.0, up_hint) * 0.035
                        - min(6.0, amt) * 0.015
                    )
                    items.append((cost, c, side, xy))
            return items

        todo = _collect(resurvey=False)
        if not todo and (forced or not self.has_any_opp()):
            todo = _collect(resurvey=True)
        if not todo and (not self.has_any_opp()) and self._stalled():
            todo = _collect(resurvey=False, wall_fallback=True)
        if not todo:
            self._unvisited_ready = False
            self._resurvey_ready = False
            self.note = "survey complete"
            return None
        _, c, side, xy = min(todo, key=lambda x: x[0])
        alpha = math.radians(0.0 if xy[0] < 0.110 else -15.0 if xy[0] < 0.175 else -26.0)
        quat = _qmul_np(np.array([math.cos(alpha * 0.5), 0.0, math.sin(alpha * 0.5), 0.0]), Q0)
        self.view = dict(c=c, side=side, xy=xy, q=quat, capture=False, hi=None, n=0, stage=0)
        self.visited.add((c, side))
        self.visited_ver[(c, side)] = self.col_ver[c]
        self.note = f"looking at C{c + 1}"
        self._refresh_survey_flags()
        return self.view

    def _middle_view(self, policy, obs):
        # A seam at the centre is at the edge of both normal wrist scans.
        # If ordinary recovery is exhausted, view that seam head-on once.
        st = policy.state
        age = int(st["blocked_age"][0, 0])
        if age < 42 or age < self.cooldown or not self.wrist_disordered() or not self._can_start_view(policy):
            return None
        candidates = {c for c, y in self.wrist_flats if abs(y) <= 3 and (c, 0) not in self.visited}
        if not candidates:
            return None
        c = min(candidates)
        step = .0504 if st["source_layout"][0, 0] > .5 else .0544
        xy = st["source_xy"][0].detach().cpu().numpy().copy() + np.array([(c - 1.5) * step, 0.])
        alpha = math.radians(0.0 if xy[0] < .110 else -15.0 if xy[0] < .175 else -26.)
        quat = _qmul_np(np.array([math.cos(alpha * .5), 0., math.sin(alpha * .5), 0.]), Q0)
        self.view = dict(c=c, side=0, xy=xy, q=quat, capture=False, hi=None, n=0, stage=0)
        self.visited.add((c, 0))
        self.note = f"checking centre of C{c + 1}"
        return self.view

    def step(self, policy, obs):
        v = self.view or self.next_view(policy, obs) or self._middle_view(policy, obs)
        if not v:
            return None
        policy.forward_count += 1
        cmd = np.zeros(14, dtype=float)
        cmd[6] = 1.0
        cmd[13] = 1.0
        ee = np.asarray(obs["observation.eef_pose"][:7], float)
        if v["stage"] == 3:
            v["n"] += 1
            if ee[2] > 0.848 or v["n"] > 24:
                self.view = None
                self._refresh_survey_flags()
                return cmd
            cmd[2] = min(0.58, (0.862 - ee[2]) * 0.57 / (0.025 * max(1.0, policy._hw_speed)))
            return cmd
        if v["capture"]:
            v["capture"] = False
            rgb = obs.get("observation.images.left_wrist")
            g = camera_grid(obs, policy.state, v["xy"])
            if g is None or rgb is None or rgb.shape != (256, 256, 3):
                self.view = None
                self._refresh_survey_flags()
                return cmd
            frame = sample(rgb, g), g[1]
            if v["hi"] is None:
                v["hi"] = frame
                v["stage"] = 2
                return cmd
            v["stage"] = 3
            v["n"] = 0
            self.checked += 1
            self.cooldown = int(policy.state["blocked_age"][0, 0]) + 6
            if v["hi"][1][2] - frame[1][2] < 25.0:
                return cmd
            from .lean_grip import _floor_check

            values = _floor_check(predict([frame[0], v["hi"][0]], [frame[1], v["hi"][1]], limit=46.5))
            self.inspect(v["c"], SURVEY_MID_MM * v["side"], values, from_survey=True)
            if values:
                self.ledges(policy, obs, v["xy"], values)
            self._refresh_survey_flags()
            self.note = f"C{v['c'] + 1} checked"
            return cmd
        v["n"] += 1
        # Reach the high station first so the open pads clear all stock.
        delta = np.r_[v["xy"] + [0.005, 0.0], (0.850 if v["stage"] < 2 else 0.794)] - ee[:3]
        omega = _qerr_local_np(ee[3:7], v["q"])
        dist = float(np.linalg.norm(delta))
        angle = float(np.linalg.norm(omega))
        if v["n"] > 66:
            self.view = None
            self._refresh_survey_flags()
            return cmd
        if v["stage"] == 0 and ee[2] < 0.845 and (float(np.linalg.norm(delta[:2])) > 0.012 or angle > 0.1):
            delta = np.array([0.0, 0.0, 0.870 - ee[2]])
            omega[:] = 0.0
        elif dist < 0.004 and angle < 0.044:
            v["capture"] = True
            return cmd
        else:
            v["stage"] = max(v["stage"], 1)
        speed = max(1.0, policy._hw_speed)
        if v["stage"] == 2:
            step_v = 0.010 if dist > 0.014 else 0.006
            cmd[:3] = delta * min(0.55, step_v / max(0.0001, dist)) / (0.025 * speed)
        else:
            cmd[:3] = delta * min(0.62, 0.018 * speed / max(0.0001, float(np.linalg.norm(delta)))) / (0.025 * speed)
        cmd[3:6] = omega * min(0.7, 0.064 * speed / max(0.0001, angle)) / (0.10 * speed)
        return cmd
