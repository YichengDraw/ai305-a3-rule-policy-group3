// Dependency-free exact 2D YZ OBB SAT source-column spacing & projection for
// the scene editor. Kept mathematically aligned with demo/source_spacing.py.
(() => {
  "use strict";

  const { abs, cos, sin, min, max, PI } = Math;
  const COOKIE_HY = 0.019 / 6.0;
  const COOKIE_HZ = 0.0125;
  const DEFAULT_INNER_HALF_Y = 0.09508333333333334;
  const DEFAULT_SOURCE_PITCH_M = 0.008833333333333333;
  const OVERLAP_TOL_M = 1e-7;
  const PRUNE_EPS = 1e-10;
  const RAD = PI / 180.0;

  function foldHalfTurnDeg(deg) {
    const d = Number(deg) || 0;
    const val = ((((d + 90) % 180) + 180) % 180) - 90;
    if (val === -90 && d > 0) return 90;
    return val;
  }

  function circDegDist(a, b) {
    const d = abs(a - b) % 180;
    return d > 90 ? 180 - d : d;
  }

  function tiltLabelToDeg(label, lean) {
    if (label === "fallen") return 90.0;
    if (label === "mild") return 26.0;
    return 10.0 * (lean | 0);
  }

  function yzObbHalfExtents(tiltDeg, hy = COOKIE_HY, hz = COOKIE_HZ) {
    const rad = foldHalfTurnDeg(tiltDeg) * RAD;
    const c = abs(cos(rad));
    const s = abs(sin(rad));
    return [c * hy + s * hz, s * hy + c * hz];
  }

  function pairYZCollisionInterval(degA, zA, degB, zB, hy = COOKIE_HY, hz = COOKIE_HZ, margin = 0.0) {
    const ra = foldHalfTurnDeg(degA) * RAD;
    const rb = foldHalfTurnDeg(degB) * RAD;
    const ca = cos(ra), sa = sin(ra);
    const cb = cos(rb), sb = sin(rb);
    const dz = zB - zA;
    const m = margin > 0 ? margin : 0;
    let dyLo = -Infinity;
    let dyHi = Infinity;
    const axes = [
      [ca, sa],
      [-sa, ca],
      [cb, sb],
      [-sb, cb],
      [1.0, 0.0],
    ];
    for (let idx = 0; idx < 5; idx++) {
      let ny = axes[idx][0];
      let nz = axes[idx][1];
      if (ny < 0) {
        ny = -ny;
        nz = -nz;
      }
      const supA = hy * abs(ny * ca + nz * sa) + hz * abs(-ny * sa + nz * ca);
      const supB = hy * abs(ny * cb + nz * sb) + hz * abs(-ny * sb + nz * cb);
      const rad = supA + supB + m;
      const cn = nz * dz;
      if (ny <= 1e-12) {
        if (abs(cn) >= rad - 1e-12) return null;
        continue;
      }
      const loN = (-rad - cn) / ny;
      const hiN = (rad - cn) / ny;
      if (loN > dyLo) dyLo = loN;
      if (hiN < dyHi) dyHi = hiN;
      if (dyLo >= dyHi - 1e-12) return null;
    }
    if (!Number.isFinite(dyLo) || !Number.isFinite(dyHi)) return null;
    return [dyLo, dyHi];
  }

  function effectivePrefillCount(spec) {
    const mode = String(spec?.mode || "2x5");
    if (mode === "two-boxes" || mode === "two-boxes-20") return 0;
    const cap = (mode === "2x10" || mode === "2x10-sparse") ? 20 : 10;
    const raw = Array.isArray(spec?.target_prefill) ? spec.target_prefill : [];
    const seen = new Set();
    for (let i = 0; i < raw.length; i++) {
      const s = Number(raw[i]);
      if (Number.isInteger(s) && s >= 0 && s < cap) seen.add(s);
    }
    return min(seen.size, cap - 1);
  }

  function computeReservedSlots(spec) {
    const prefillN = effectivePrefillCount(spec);
    if (prefillN <= 0) return new Set();
    const mask = spec?.source_mask;
    const empty = [];
    const occupied = [];
    for (let ci = 0; ci < 4; ci++) {
      const col = Array.isArray(mask) && Array.isArray(mask[ci]) ? mask[ci] : null;
      for (let ri = 0; ri < 20; ri++) {
        const on = col ? Boolean(col[ri]) : true;
        const id = ci * 20 + ri;
        if (on) occupied.push(id);
        else empty.push(id);
      }
    }
    occupied.reverse();
    const out = new Set();
    const pool = empty.concat(occupied);
    const lim = min(prefillN, pool.length);
    for (let i = 0; i < lim; i++) out.add(pool[i]);
    return out;
  }

  function makeItem(row, deg, pinned = false, yRel = null, zRel = null, hy = COOKIE_HY, hz = COOKIE_HZ) {
    const [ey, ez] = yzObbHalfExtents(deg, hy, hz);
    return {
      row: row | 0,
      deg: Number(deg),
      zRel: zRel !== null && zRel !== undefined ? Number(zRel) : (ez + 0.0001),
      extY: ey,
      pinned: Boolean(pinned),
      yRel: yRel !== null && yRel !== undefined ? Number(yRel) : ((row - 9.5) * DEFAULT_SOURCE_PITCH_M),
    };
  }

  function columnItemsMinSlack(items, innerHalfY = DEFAULT_INNER_HALF_Y, hy = COOKIE_HY, hz = COOKIE_HZ) {
    const m = items.length;
    if (m === 0) return 2.0 * innerHalfY;
    const yMin = -innerHalfY;
    const yMax = innerHalfY;
    const lo = new Array(m);
    const hi = new Array(m);
    for (let i = 0; i < m; i++) {
      const it = items[i];
      if (it.pinned) {
        lo[i] = it.yRel;
        hi[i] = it.yRel;
      } else {
        lo[i] = yMin + it.extY;
        hi[i] = yMax - it.extY;
      }
    }
    const adj = new Array(max(0, m - 1)).fill(0.0);
    for (let i = 0; i < m - 1; i++) {
      const iv = pairYZCollisionInterval(items[i].deg, items[i].zRel, items[i + 1].deg, items[i + 1].zRel, hy, hz, 0.0);
      if (iv !== null) {
        const dyLo = iv[0], dyHi = iv[1];
        const dyCurr = items[i + 1].yRel - items[i].yRel;
        if (dyLo < 0.0 || dyCurr > dyLo) {
          adj[i] = dyHi > 0.0 ? dyHi : 0.0;
        }
      }
    }
    const prefix = new Array(m).fill(0.0);
    for (let i = 1; i < m; i++) prefix[i] = prefix[i - 1] + adj[i - 1];

    const extraByJ = new Map();
    const extraByI = new Map();
    for (let i = 0; i < m - 2; i++) {
      for (let j = i + 2; j < m; j++) {
        const chainMin = prefix[j] - prefix[i];
        if (items[i].extY + items[j].extY <= chainMin + 1e-12) continue;
        const iv = pairYZCollisionInterval(items[i].deg, items[i].zRel, items[j].deg, items[j].zRel, hy, hz, 0.0);
        if (iv !== null) {
          const dyLo = iv[0], dyHi = iv[1];
          const dyCurr = items[j].yRel - items[i].yRel;
          if ((dyLo < 0.0 || dyCurr > dyLo) && dyHi > chainMin + 1e-12) {
            if (!extraByJ.has(j)) extraByJ.set(j, []);
            extraByJ.get(j).push([i, dyHi]);
            if (!extraByI.has(i)) extraByI.set(i, []);
            extraByI.get(i).push([j, dyHi]);
          }
        }
      }
    }

    const L = lo.slice();
    for (let j = 1; j < m; j++) {
      const v = L[j - 1] + adj[j - 1];
      if (v > L[j]) L[j] = v;
      const listJ = extraByJ.get(j);
      if (listJ) {
        for (let t = 0; t < listJ.length; t++) {
          const cand = L[listJ[t][0]] + listJ[t][1];
          if (cand > L[j]) L[j] = cand;
        }
      }
    }
    const U = hi.slice();
    for (let i = m - 2; i >= 0; i--) {
      const v = U[i + 1] - adj[i];
      if (v < U[i]) U[i] = v;
      const listI = extraByI.get(i);
      if (listI) {
        for (let t = 0; t < listI.length; t++) {
          const cand = U[listI[t][0]] - listI[t][1];
          if (cand < U[i]) U[i] = cand;
        }
      }
    }
    let minSlack = Infinity;
    for (let k = 0; k < m; k++) {
      const s = U[k] - L[k];
      if (s < minSlack) minSlack = s;
    }
    return minSlack;
  }

  function normalizeSpec(spec) {
    const out = { ...spec };
    const rawMask = spec?.source_mask;
    const mask = [];
    for (let ci = 0; ci < 4; ci++) {
      const col = Array.isArray(rawMask) && Array.isArray(rawMask[ci]) && rawMask[ci].length === 20
        ? rawMask[ci] : null;
      const arr = new Array(20);
      for (let ri = 0; ri < 20; ri++) arr[ri] = col ? (col[ri] ? 1 : 0) : 1;
      mask.push(arr);
    }
    out.source_mask = mask;

    const rawLean = spec?.lean_cols;
    if (Array.isArray(rawLean) && rawLean.length === 4) {
      out.lean_cols = rawLean.map(v => max(-1, min(1, Math.trunc(Number(v) || 0))));
    } else {
      out.lean_cols = [0, 0, 0, 0];
    }

    const tilts = {};
    const rawTilts = spec?.tilted_slots || {};
    for (const [k, v] of Object.entries(rawTilts)) {
      if (v !== "mild" && v !== "fallen") continue;
      const parts = String(k).split(",");
      if (parts.length !== 2) continue;
      const ci = Number(parts[0]), ri = Number(parts[1]);
      if (Number.isInteger(ci) && Number.isInteger(ri) && ci >= 0 && ci < 4 && ri >= 0 && ri < 20 && mask[ci][ri]) {
        tilts[`${ci},${ri}`] = v;
      }
    }
    out.tilted_slots = tilts;
    if (Array.isArray(spec?.target_prefill)) out.target_prefill = spec.target_prefill.slice();
    return out;
  }

  function toIntSet(src) {
    const s = new Set();
    if (!src) return s;
    for (const v of src) {
      const n = Number(v);
      if (Number.isInteger(n)) s.add(n);
    }
    return s;
  }

  function buildColItems(spec, ci, opts) {
    const {
      reservedSlots,
      lockedSlots,
      heldSlots,
      inactiveSlots,
      pinnedMap,
      physTiltsDeg,
      inEpisode,
      previous,
      leanOverride = null,
      tiltsOverride = null,
      activeRowsOverride = null,
    } = opts;
    const lean = leanOverride === null ? (spec.lean_cols[ci] | 0) : (leanOverride | 0);
    const prevLean = previous ? (previous.lean_cols[ci] | 0) : lean;
    const leanChanged = Boolean(previous) && lean !== prevLean;
    const rowFilter = activeRowsOverride ? new Set(activeRowsOverride) : null;

    const items = [];
    const editableRows = [];
    for (let ri = 0; ri < 20; ri++) {
      const slotId = ci * 20 + ri;
      const key = `${ci},${ri}`;
      if (reservedSlots.has(slotId) || lockedSlots.has(slotId)) continue;
      if (heldSlots.has(slotId)) {
        const pinfo = pinnedMap[key];
        let yRel, pDeg, zRel = null;
        if (Array.isArray(pinfo) && pinfo.length >= 2) {
          yRel = Number(pinfo[0]);
          pDeg = Number(pinfo[1]);
          if (pinfo.length >= 3 && Number.isFinite(Number(pinfo[2]))) zRel = Number(pinfo[2]);
        } else {
          const prevT = previous ? (previous.tilted_slots[key] || null) : (spec.tilted_slots[key] || null);
          pDeg = tiltLabelToDeg(prevT, prevLean);
          yRel = (ri - 9.5) * DEFAULT_SOURCE_PITCH_M;
        }
        items.push(makeItem(ri, pDeg, true, yRel, zRel));
        continue;
      }

      let on;
      if (rowFilter !== null) {
        on = rowFilter.has(ri);
      } else {
        on = Boolean(spec.source_mask[ci][ri]);
        if (on && inEpisode && inactiveSlots.has(slotId)) {
          const prevOn = previous ? Boolean(previous.source_mask[ci][ri]) : true;
          if (prevOn) on = false;
        }
      }
      if (!on) continue;

      editableRows.push(ri);
      let tLbl;
      if (tiltsOverride && Object.prototype.hasOwnProperty.call(tiltsOverride, ri)) {
        tLbl = tiltsOverride[ri];
      } else {
        tLbl = spec.tilted_slots[key] || null;
      }

      let deg;
      if (tLbl === "mild" || tLbl === "fallen") {
        deg = tiltLabelToDeg(tLbl, lean);
      } else {
        let usePhys = false;
        if (inEpisode && !leanChanged && Object.prototype.hasOwnProperty.call(physTiltsDeg, key)) {
          if (!previous) {
            usePhys = true;
          } else {
            const prevOnR = Boolean(previous.source_mask[ci][ri]) && !inactiveSlots.has(slotId);
            const prevTR = previous.tilted_slots[key] || null;
            if (prevOnR && prevTR === null) usePhys = true;
          }
        }
        deg = usePhys ? Number(physTiltsDeg[key]) : (10.0 * lean);
      }
      items.push(makeItem(ri, deg, false));
    }
    return { items, editableRows };
  }

  function dpProjectColumnTilts(spec, ci, keptRows, editableSet, candLean, params) {
    const {
      desLean,
      prevLean,
      desTilts,
      prevTilts,
      hasPrev,
      reservedSlots,
      lockedSlots,
      heldSlots,
      inactiveSlots,
      pinnedMap,
      physTiltsDeg,
      inEpisode,
      previous,
      innerHalfY,
    } = params;

    const { items: baseItems } = buildColItems(spec, ci, {
      reservedSlots,
      lockedSlots,
      heldSlots,
      inactiveSlots,
      pinnedMap,
      physTiltsDeg,
      inEpisode,
      previous,
      leanOverride: candLean,
      tiltsOverride: desTilts,
      activeRowsOverride: keptRows,
    });
    if (baseItems.length === 0) return {};

    const chainItems = [];
    for (let i = 0; i < baseItems.length; i++) {
      const it = baseItems[i];
      if (it.pinned) {
        const [, ezP] = yzObbHalfExtents(it.deg);
        if (it.zRel - ezP > 2.0 * COOKIE_HZ + 0.002) continue;
      }
      chainItems.push(it);
    }
    if (chainItems.length === 0) {
      const copy = {};
      for (const r of keptRows) copy[r] = desTilts[r] ?? null;
      return copy;
    }

    const baseDeg = 10.0 * candLean;
    const [baseEy, baseEz] = yzObbHalfExtents(baseDeg);
    const [mildEy, mildEz] = yzObbHalfExtents(26.0);
    const [fallEy, fallEz] = yzObbHalfExtents(90.0);
    const leanChanged = Boolean(previous) && candLean !== prevLean;

    const m = chainItems.length;
    const opts = new Array(m);
    for (let k = 0; k < m; k++) {
      const it = chainItems[k];
      if (it.pinned || !editableSet.has(it.row)) {
        const lbl = it.pinned ? null : (desTilts[it.row] ?? null);
        opts[k] = [[lbl, it.deg, it.zRel, it.extY, 0.0, it.pinned, it.yRel]];
      } else {
        const key = `${ci},${it.row}`;
        const slotId = ci * 20 + it.row;
        const dLbl = desTilts[it.row] ?? null;
        const dDeg = tiltLabelToDeg(dLbl, desLean);
        const pLbl = hasPrev ? (prevTilts[it.row] ?? null) : dLbl;
        const pDeg = hasPrev ? tiltLabelToDeg(pLbl, prevLean) : dDeg;
        let noneDeg = baseDeg, noneZ = baseEz + 0.0001, noneEy = baseEy;
        if (inEpisode && !leanChanged && Object.prototype.hasOwnProperty.call(physTiltsDeg, key)) {
          let usePhysNone = false;
          if (!previous) {
            usePhysNone = true;
          } else {
            const prevOnR = Boolean(previous.source_mask[ci][it.row]) && !inactiveSlots.has(slotId);
            usePhysNone = prevOnR && (previous.tilted_slots[key] || null) === null;
          }
          if (usePhysNone) {
            noneDeg = Number(physTiltsDeg[key]);
            const [pey, pez] = yzObbHalfExtents(noneDeg);
            noneEy = pey;
            noneZ = pez + 0.0001;
          }
        }
        const templates = [
          [null, noneDeg, noneZ, noneEy],
          ["mild", 26.0, mildEz + 0.0001, mildEy],
          ["fallen", 90.0, fallEz + 0.0001, fallEy],
        ];
        const rowOpts = [];
        for (let ti = 0; ti < 3; ti++) {
          const [lbl, deg, zR, ey] = templates[ti];
          const cost =
            circDegDist(deg, dDeg)
            + 1e-3 * circDegDist(deg, pDeg)
            + (lbl !== dLbl ? 1e-6 * (20 - it.row) : 0.0);
          rowOpts.push([lbl, deg, zR, ey, cost, false, 0.0]);
        }
        opts[k] = rowOpts;
      }
    }

    const H = innerHalfY;
    const tol = OVERLAP_TOL_M;
    const frontier = new Array(m);
    const f0 = new Array(opts[0].length);
    for (let o = 0; o < opts[0].length; o++) {
      const opt = opts[0][o];
      const ey = opt[3], cost = opt[4], isPin = opt[5], yPin = opt[6];
      const lo0 = isPin ? yPin : (-H + ey);
      const hi0 = isPin ? yPin : (H - ey);
      f0[o] = lo0 <= hi0 + tol ? [[cost, lo0, -1, -1]] : [];
    }
    frontier[0] = f0;

    const gapCache = new Map();
    function pairGap(da, za, db, zb) {
      const gk = `${da}|${za}|${db}|${zb}`;
      let val = gapCache.get(gk);
      if (val === undefined) {
        const iv = pairYZCollisionInterval(da, za, db, zb, COOKIE_HY, COOKIE_HZ, 0.0);
        val = (iv !== null && iv[0] < 0.0) ? (iv[1] > 0.0 ? iv[1] : 0.0) : 0.0;
        gapCache.set(gk, val);
      }
      return val;
    }

    for (let k = 1; k < m; k++) {
      const fk = new Array(opts[k].length);
      const prevFk = frontier[k - 1];
      for (let o = 0; o < opts[k].length; o++) {
        const opt = opts[k][o];
        const deg = opt[1], zR = opt[2], ey = opt[3], cost = opt[4], isPin = opt[5], yPin = opt[6];
        const loK = isPin ? yPin : (-H + ey);
        const hiK = isPin ? yPin : (H - ey);
        if (loK > hiK + tol) {
          fk[o] = [];
          continue;
        }
        const cands = [];
        for (let po = 0; po < prevFk.length; po++) {
          const plist = prevFk[po];
          if (plist.length === 0) continue;
          const pdeg = opts[k - 1][po][1];
          const pz = opts[k - 1][po][2];
          const gap = pairGap(pdeg, pz, deg, zR);
          for (let pidx = 0; pidx < plist.length; pidx++) {
            const pcost = plist[pidx][0];
            const pL = plist[pidx][1];
            const newL = loK > pL + gap ? loK : (pL + gap);
            if (newL <= hiK + tol) {
              cands.push([pcost + cost, newL, po, pidx]);
            }
          }
        }
        if (cands.length === 0) {
          fk[o] = [];
          continue;
        }
        cands.sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
        const pruned = [];
        let bestL = Infinity;
        for (let c = 0; c < cands.length; c++) {
          if (cands[c][1] < bestL - PRUNE_EPS) {
            pruned.push(cands[c]);
            bestL = cands[c][1];
          }
        }
        fk[o] = pruned;
      }
      frontier[k] = fk;
    }

    let bestEnd = null;
    const lastF = frontier[m - 1];
    for (let o = 0; o < lastF.length; o++) {
      if (lastF[o].length === 0) continue;
      const ec = lastF[o][0][0];
      const eL = lastF[o][0][1];
      if (bestEnd === null || ec < bestEnd[0] - 1e-12 || (abs(ec - bestEnd[0]) <= 1e-12 && eL < bestEnd[1])) {
        bestEnd = [ec, eL, o, 0];
      }
    }
    if (bestEnd === null) return null;

    const chosen = {};
    for (const r of keptRows) chosen[r] = desTilts[r] ?? null;
    let curO = bestEnd[2], curIdx = bestEnd[3];
    for (let k = m - 1; k >= 0; k--) {
      const it = chainItems[k];
      if (!it.pinned && editableSet.has(it.row)) {
        chosen[it.row] = opts[k][curO][0];
      }
      const entry = frontier[k][curO][curIdx];
      curO = entry[2];
      curIdx = entry[3];
    }

    const { items: verifyItems } = buildColItems(spec, ci, {
      reservedSlots,
      lockedSlots,
      heldSlots,
      inactiveSlots,
      pinnedMap,
      physTiltsDeg,
      inEpisode,
      previous,
      leanOverride: candLean,
      tiltsOverride: chosen,
      activeRowsOverride: keptRows,
    });
    if (columnItemsMinSlack(verifyItems, innerHalfY) < -tol) return null;
    return chosen;
  }

  function columnFeasible(spec, ci, context = null, previous = null) {
    const norm = normalizeSpec(spec);
    if (norm.kind === "preset" || ci < 0 || ci >= 4) return true;
    const ctx = context || {};
    const ihY = Number.isFinite(ctx.inner_half_y) ? Number(ctx.inner_half_y) : DEFAULT_INNER_HALF_Y;
    const ep = Boolean(ctx.in_episode);
    const prevNorm = previous ? normalizeSpec(previous) : null;
    const reserved = ep ? toIntSet(ctx.reserved_slots) : computeReservedSlots(norm);
    const locked = ep ? toIntSet(ctx.locked_slots) : new Set();
    const held = ep ? toIntSet(ctx.held_slots) : new Set();
    const inactive = ep ? toIntSet(ctx.inactive_slots) : new Set();
    const pinnedMap = ep && ctx.pinned ? ctx.pinned : {};
    const physDeg = ep && ctx.physical_tilts_deg ? ctx.physical_tilts_deg : {};
    const { items } = buildColItems(norm, ci | 0, {
      reservedSlots: reserved,
      lockedSlots: locked,
      heldSlots: held,
      inactiveSlots: inactive,
      pinnedMap,
      physTiltsDeg: physDeg,
      inEpisode: ep,
      previous: prevNorm,
    });
    return columnItemsMinSlack(items, ihY) >= -OVERLAP_TOL_M;
  }

  function specFeasible(spec, context = null, previous = null) {
    const norm = normalizeSpec(spec);
    if (norm.kind === "preset") return true;
    const ctx = context || {};
    const ihY = Number.isFinite(ctx.inner_half_y) ? Number(ctx.inner_half_y) : DEFAULT_INNER_HALF_Y;
    const ep = Boolean(ctx.in_episode);
    const prevNorm = previous ? normalizeSpec(previous) : null;
    const reserved = ep ? toIntSet(ctx.reserved_slots) : computeReservedSlots(norm);
    const locked = ep ? toIntSet(ctx.locked_slots) : new Set();
    const held = ep ? toIntSet(ctx.held_slots) : new Set();
    const inactive = ep ? toIntSet(ctx.inactive_slots) : new Set();
    const pinnedMap = ep && ctx.pinned ? ctx.pinned : {};
    const physDeg = ep && ctx.physical_tilts_deg ? ctx.physical_tilts_deg : {};
    for (let ci = 0; ci < 4; ci++) {
      const { items } = buildColItems(norm, ci, {
        reservedSlots: reserved,
        lockedSlots: locked,
        heldSlots: held,
        inactiveSlots: inactive,
        pinnedMap,
        physTiltsDeg: physDeg,
        inEpisode: ep,
        previous: prevNorm,
      });
      if (columnItemsMinSlack(items, ihY) < -OVERLAP_TOL_M) return false;
    }
    return true;
  }

  function projectSpec(previous, desired, context = null) {
    const desNorm = normalizeSpec(desired);
    if (desNorm.kind === "preset") {
      return { spec: desNorm, clamped: false, columns: [], notice: null };
    }
    const ctx = context || {};
    const ihY = Number.isFinite(ctx.inner_half_y) ? Number(ctx.inner_half_y) : DEFAULT_INNER_HALF_Y;
    const ep = Boolean(ctx.in_episode);
    const prevNorm = previous ? normalizeSpec(previous) : null;
    const locked = ep ? toIntSet(ctx.locked_slots) : new Set();
    const held = ep ? toIntSet(ctx.held_slots) : new Set();
    const inactive = ep ? toIntSet(ctx.inactive_slots) : new Set();
    const pinnedMap = ep && ctx.pinned ? ctx.pinned : {};
    const physDeg = ep && ctx.physical_tilts_deg ? ctx.physical_tilts_deg : {};
    const ctxReserved = ep ? toIntSet(ctx.reserved_slots) : new Set();
    const orderRank = new Map();
    if (Array.isArray(ctx.edit_order)) {
      for (let i = 0; i < ctx.edit_order.length; i++) {
        const pair = ctx.edit_order[i];
        if (Array.isArray(pair) && pair.length === 2) {
          orderRank.set(`${pair[0] | 0},${pair[1] | 0}`, i);
        }
      }
    }

    const out = normalizeSpec(desNorm);
    if (ep && prevNorm) {
      const immutable = new Set([...ctxReserved, ...locked, ...held]);
      for (const slotId of immutable) {
        if (slotId >= 0 && slotId < 80) {
          const ci = Math.floor(slotId / 20), ri = slotId % 20, k = `${ci},${ri}`;
          out.source_mask[ci][ri] = prevNorm.source_mask[ci][ri];
          const pt = prevNorm.tilted_slots[k];
          if ((pt === "mild" || pt === "fallen") && out.source_mask[ci][ri]) out.tilted_slots[k] = pt;
          else delete out.tilted_slots[k];
        }
      }
    }

    const prevReserved = ep ? ctxReserved : (prevNorm ? computeReservedSlots(prevNorm) : new Set());
    const maxPasses = ep ? 1 : 25;

    for (let pass = 0; pass < maxPasses; pass++) {
      const desReserved = ep ? ctxReserved : computeReservedSlots(out);
      let anyMaskChanged = false;

      for (let ci = 0; ci < 4; ci++) {
        const { items: desItems, editableRows: desActiveRows } = buildColItems(out, ci, {
          reservedSlots: desReserved,
          lockedSlots: locked,
          heldSlots: held,
          inactiveSlots: inactive,
          pinnedMap,
          physTiltsDeg: physDeg,
          inEpisode: ep,
          previous: prevNorm,
        });
        if (columnItemsMinSlack(desItems, ihY) >= -OVERLAP_TOL_M) continue;

        const desLean = out.lean_cols[ci] | 0;
        const desTilts = {};
        for (const r of desActiveRows) desTilts[r] = out.tilted_slots[`${ci},${r}`] || null;

        let prevLean, prevTilts, keptRows, addedRows, leanChanged, tiltChangedRows;
        if (prevNorm) {
          const { editableRows: prevActiveList } = buildColItems(prevNorm, ci, {
            reservedSlots: prevReserved,
            lockedSlots: locked,
            heldSlots: held,
            inactiveSlots: inactive,
            pinnedMap,
            physTiltsDeg: physDeg,
            inEpisode: ep,
            previous: null,
          });
          const prevActiveSet = new Set(prevActiveList);
          prevLean = prevNorm.lean_cols[ci] | 0;
          prevTilts = {};
          for (const r of prevActiveList) prevTilts[r] = prevNorm.tilted_slots[`${ci},${r}`] || null;
          keptRows = desActiveRows.filter(r => prevActiveSet.has(r));
          addedRows = desActiveRows.filter(r => !prevActiveSet.has(r));
          if (orderRank.size > 0) {
            addedRows.sort((a, b) => {
              const ra = orderRank.has(`${ci},${a}`) ? orderRank.get(`${ci},${a}`) : 1e9;
              const rb = orderRank.has(`${ci},${b}`) ? orderRank.get(`${ci},${b}`) : 1e9;
              return ra !== rb ? ra - rb : a - b;
            });
          }
          leanChanged = desLean !== prevLean;
          tiltChangedRows = new Set(keptRows.filter(r => (desTilts[r] || null) !== (prevTilts[r] || null)));
          if (ep && !leanChanged && addedRows.length === 0 && tiltChangedRows.size === 0) {
            continue;
          }
        } else {
          prevLean = desLean;
          prevTilts = {};
          keptRows = desActiveRows.slice();
          addedRows = [];
          leanChanged = false;
          tiltChangedRows = new Set(keptRows);
        }

        let chosenLean = desLean;
        let chosenTilts = {};
        for (const r of keptRows) chosenTilts[r] = desTilts[r] ?? null;

        const { items: keptItems } = buildColItems(out, ci, {
          reservedSlots: desReserved,
          lockedSlots: locked,
          heldSlots: held,
          inactiveSlots: inactive,
          pinnedMap,
          physTiltsDeg: physDeg,
          inEpisode: ep,
          previous: prevNorm,
          leanOverride: chosenLean,
          tiltsOverride: chosenTilts,
          activeRowsOverride: keptRows,
        });

        const dpParams = {
          desLean,
          prevLean,
          desTilts,
          prevTilts,
          hasPrev: Boolean(prevNorm),
          reservedSlots: desReserved,
          lockedSlots: locked,
          heldSlots: held,
          inactiveSlots: inactive,
          pinnedMap,
          physTiltsDeg: physDeg,
          inEpisode: ep,
          previous: prevNorm,
          innerHalfY: ihY,
        };

        if (columnItemsMinSlack(keptItems, ihY) < -OVERLAP_TOL_M) {
          let resolved = false;
          if (leanChanged && tiltChangedRows.size === 0) {
            const { items: altItems } = buildColItems(out, ci, {
              reservedSlots: desReserved,
              lockedSlots: locked,
              heldSlots: held,
              inactiveSlots: inactive,
              pinnedMap,
              physTiltsDeg: physDeg,
              inEpisode: ep,
              previous: prevNorm,
              leanOverride: prevLean,
              tiltsOverride: chosenTilts,
              activeRowsOverride: keptRows,
            });
            if (columnItemsMinSlack(altItems, ihY) >= -OVERLAP_TOL_M) {
              chosenLean = prevLean;
              resolved = true;
            }
          }
          if (!resolved && tiltChangedRows.size > 0) {
            const dpRes = dpProjectColumnTilts(out, ci, keptRows, tiltChangedRows, desLean, dpParams);
            if (dpRes !== null) {
              chosenTilts = dpRes;
              resolved = true;
            }
          }
          if (!resolved && leanChanged) {
            const dpRes = dpProjectColumnTilts(out, ci, keptRows, tiltChangedRows, prevLean, dpParams);
            if (dpRes !== null) {
              chosenLean = prevLean;
              chosenTilts = dpRes;
              resolved = true;
            }
          }
          if (!resolved) {
            const candLeans = [desLean];
            if (!candLeans.includes(prevLean)) candLeans.push(prevLean);
            if (!candLeans.includes(0)) candLeans.push(0);
            const allKeptSet = new Set(keptRows);
            for (const cl of candLeans) {
              const dpRes = dpProjectColumnTilts(out, ci, keptRows, allKeptSet, cl, dpParams);
              if (dpRes !== null) {
                chosenLean = cl;
                chosenTilts = dpRes;
                resolved = true;
                break;
              }
            }
          }
          out.lean_cols[ci] = chosenLean;
          for (const r of keptRows) {
            const k = `${ci},${r}`;
            const tv = chosenTilts[r];
            if (tv === "mild" || tv === "fallen") out.tilted_slots[k] = tv;
            else delete out.tilted_slots[k];
          }
        }

        let curRows = keptRows.slice();
        const curTilts = { ...chosenTilts };
        for (let ai = 0; ai < addedRows.length; ai++) {
          const r = addedRows[ai];
          const k = `${ci},${r}`;
          const wantT = desTilts[r] || null;
          const candsT = wantT === "fallen" ? ["fallen", "mild", null]
            : wantT === "mild" ? ["mild", null] : [null];
          let accepted = false;
          for (let ti = 0; ti < candsT.length; ti++) {
            const candT = candsT[ti];
            const trialRows = curRows.concat([r]).sort((a, b) => a - b);
            const trialTilts = { ...curTilts, [r]: candT };
            const { items: trialItems } = buildColItems(out, ci, {
              reservedSlots: desReserved,
              lockedSlots: locked,
              heldSlots: held,
              inactiveSlots: inactive,
              pinnedMap,
              physTiltsDeg: physDeg,
              inEpisode: ep,
              previous: prevNorm,
              leanOverride: chosenLean,
              tiltsOverride: trialTilts,
              activeRowsOverride: trialRows,
            });
            if (columnItemsMinSlack(trialItems, ihY) >= -OVERLAP_TOL_M) {
              curRows = trialRows;
              curTilts[r] = candT;
              out.source_mask[ci][r] = 1;
              if (candT === "mild" || candT === "fallen") out.tilted_slots[k] = candT;
              else delete out.tilted_slots[k];
              accepted = true;
              break;
            }
          }
          if (!accepted) {
            out.source_mask[ci][r] = 0;
            delete out.tilted_slots[k];
            anyMaskChanged = true;
          }
        }
      }

      if (ep || !anyMaskChanged) break;
    }

    const clampedCols = [];
    const notices = [];
    for (let ci = 0; ci < 4; ci++) {
      const changedSlots = [];
      for (let ri = 0; ri < 20; ri++) {
        const k = `${ci},${ri}`;
        if (out.source_mask[ci][ri] !== desNorm.source_mask[ci][ri]
            || (out.tilted_slots[k] || null) !== (desNorm.tilted_slots[k] || null)) {
          changedSlots.push(k);
        }
      }
      const leanClamped = out.lean_cols[ci] !== desNorm.lean_cols[ci];
      if (changedSlots.length > 0 || leanClamped) {
        const leanDeg = out.lean_cols[ci] * 10;
        const leanTxt = leanDeg >= 0 ? `+${leanDeg}°` : `${leanDeg}°`;
        const msg = (leanClamped && changedSlots.length === 0)
          ? `C${ci + 1} spacing limit: kept lean ${leanTxt}`
          : changedSlots.length === 1
            ? `C${ci + 1} spacing limit: adjusted slot ${changedSlots[0]} to nearest fit`
            : `C${ci + 1} spacing limit: adjusted ${changedSlots.length} slots to nearest fit`;
        clampedCols.push({ column: ci, changed_slots: changedSlots, lean_clamped: leanClamped, message: msg });
        notices.push(msg);
      }
    }
    return {
      spec: out,
      clamped: clampedCols.length > 0,
      columns: clampedCols,
      notice: notices.length > 0 ? notices.join(" | ") : null,
    };
  }

  globalThis.SourceSpacing = Object.freeze({
    COOKIE_HY,
    COOKIE_HZ,
    DEFAULT_INNER_HALF_Y,
    DEFAULT_SOURCE_PITCH_M,
    OVERLAP_TOL_M,
    computeReservedSlots,
    yzObbHalfExtents,
    pairYZCollisionInterval,
    columnItemsMinSlack,
    columnFeasible,
    specFeasible,
    projectSpec,
  });
})();
