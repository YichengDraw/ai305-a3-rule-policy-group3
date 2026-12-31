"""Optional acceleration for the desktop studio's custom scenes only.

The course package and its module globals remain untouched. A private copy of
the course control loop links only mj_step to the local sparse matrix kernel.
Position, velocity and contact checks still run at every millisecond.
"""
from __future__ import annotations
import ctypes
import sys
import os
import platform
from pathlib import Path
from types import FunctionType
from functools import lru_cache

import mujoco
import numpy as np
from a3_dual_arm_sim.sim.env import A3DualArmEnv
from a3_dual_arm_sim.tasks.cookie_scenarios import A3CookieScenarioEnv


@lru_cache(maxsize=1)
def custom_env_class():
    if os.environ.get('A3_MAC_LOCAL') != '1' or mujoco.mj_version()!=3017000:
        return A3CookieScenarioEnv
    windows = sys.platform == 'win32'
    if windows:
        binary = Path(__file__).parent / 'studio-win64.dll'
        if not binary.exists() and os.getenv('A3_REQUIRE_ACCEL') == '1':
            raise FileNotFoundError(binary)
        if not binary.exists() or os.getenv('A3_WIN_ACCEL') == '0':
            return cached_scene(A3CookieScenarioEnv)
    elif sys.platform == 'darwin' and platform.machine() == 'arm64':
        binary = Path(__file__).parent / 'mac' / 'studio.dylib'
    else:
        return A3CookieScenarioEnv
    try:
        lib = ctypes.CDLL(str(binary))
        advance = lib.a3_step
        advance.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        advance.restype = ctypes.c_int
    except (OSError, AttributeError) as e:
        if windows and os.getenv('A3_REQUIRE_ACCEL') == '1':
            raise
        print('Using standard MuJoCo', e, flush=True)
        return cached_scene(A3CookieScenarioEnv) if windows else A3CookieScenarioEnv

    class Runtime:
        @staticmethod
        def mj_step(model, data):
            advance(model._address, data._address)
        def __getattr__(self, name):
            return getattr(mujoco, name)

    # Isolate the binding in this subclass. In particular it does not affect
    # resets, the solver used by the policy, or make_cookie_benchmark().
    loop = A3DualArmEnv.step
    class Driver(A3DualArmEnv):
        step = FunctionType(loop.__code__, dict(loop.__globals__, mujoco=Runtime()),
                            loop.__name__, loop.__defaults__, loop.__closure__)

    class NativeScene(A3CookieScenarioEnv, Driver):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            mujoco.mju_threadpool(self.data, 2)

        def open_studio_cameras(self):
            # Set up the camera context while the scene loads, before Start.
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=self.config.image_height,
                                                 width=self.config.image_width)
                self._renderer.update_scene(self.data, camera=self._camera_ids["front"])
                self._renderer.render()

    print('Studio · native', 'Windows' if windows else 'Mac', 'contact projection · 50 substeps per frame', flush=True)
    return cached_scene(NativeScene)


def cached_scene(base):
    # Reuse final-pose checks on either engine without changing the physics driver.
    class Studio(base):
        _step_cache = None

        def step(self,action):
            # The parent and scenario score the same final poses in succession.
            # Cache only inside this call; edits and resets must see fresh poses.
            self._step_cache = {}
            try:
                return super().step(action)
            finally:
                self._step_cache = None

        def _finger_contacts(self,index,finger_geoms):
            cache = self._step_cache
            if cache is None:
                return super()._finger_contacts(index,finger_geoms)
            key = tuple(finger_geoms)
            if key not in cache:
                pairs = self.data.contact.geom
                cache[key] = tuple(set(pairs[(pairs[:,0]==f)|(pairs[:,1]==f)].ravel().tolist())
                                   for f in finger_geoms)
            a,b = cache[key]
            ids = self._cookie_collision_geoms[index]
            return not a.isdisjoint(ids), not b.isdisjoint(ids)

        def _positions(self):
            cache = self._step_cache
            if 'pos' not in cache:
                cache['pos'] = self.data.xpos[list(self._cookie_bodies)]
            return cache['pos']

        def _cookie_inside_source(self,index):
            cache = self._step_cache
            if cache is None:
                return super()._cookie_inside_source(index)
            # The source has no settling or tilt test. Apply the course's six
            # bounding planes together, with scalar evaluation at a boundary.
            if 'src' not in cache:
                p = self._positions()
                r = self.data.xmat[list(self._cookie_bodies)].reshape(-1,3,3)
                radius = np.abs(r) @ self.COOKIE_HALF_SIZE
                origin = self.data.xpos[self._source_bin_body,:2]
                tol = self.CONTACT_CONTAINMENT_TOLERANCE_M
                lo = origin - self.SOURCE_INNER_HALF_SIZE - tol
                hi = origin + self.SOURCE_INNER_HALF_SIZE + tol
                bottom = p[:,2] - radius[:,2]
                slack = np.minimum.reduce((
                    np.min(p[:,:2] - radius[:,:2] - lo,axis=1),
                    np.min(hi - (p[:,:2] + radius[:,:2]),axis=1),
                    bottom - (self.SOURCE_FLOOR_TOP_Z - .003),
                    self.SOURCE_WALL_TOP_Z + tol - bottom))
                inside = (slack >= 0).tolist()
                for i in np.flatnonzero(np.abs(slack) < 1e-10):
                    inside[i] = super()._cookie_inside_source(int(i))
                cache['src'] = inside
            return cache['src'][index]

        def _near_target(self,index,body):
            # A centre outside the walls cannot be fully inside. Only remove
            # definite misses. Every candidate is scored by the original code.
            cache = self._step_cache
            if cache is None:
                return True
            key = ('near',body)
            if key not in cache:
                mat = self.data.xmat[body].reshape(3,3)
                xy = (self._positions()-self.data.xpos[body]) @ mat[:,:2]
                limit = self.TARGET_INNER_HALF_SIZE + self.CONTACT_CONTAINMENT_TOLERANCE_M
                cache[key] = np.all(np.abs(xy) <= limit + 1e-9,axis=1).tolist()
            return cache[key][index]

        def _inside_bin_region(self,index,body):
            return self._near_target(index,body) and super()._inside_bin_region(index,body)

        def _cookie_inside_target(self,index):
            cache = self._step_cache
            if cache is None:
                return super()._cookie_inside_target(index)
            if not self._near_target(index,self._target_bin_body):
                return False
            key = ('bin',self._target_bin_body,index)
            if key not in cache:
                cache[key] = super()._cookie_inside_target(index)
            return cache[key]

    return Studio
