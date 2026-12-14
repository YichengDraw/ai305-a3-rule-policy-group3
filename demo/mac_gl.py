"""Retry creation of the offscreen OpenGL surface on a Mac without accelerated CGL."""
import ctypes

def allow_software_surface():
    from mujoco.cgl import cgl
    choose = cgl.CGLChoosePixelFormat
    attributes = cgl.CGLPixelFormatAttribute
    rgb_depth = (ctypes.c_int * 9)(attributes.CGLPFAColorSize, 24, attributes.CGLPFAAlphaSize, 8,
                                 attributes.CGLPFADepthSize, 24, attributes.CGLPFAStencilSize, 8, 0)
    def choose_surface(request, pixel_format, count):
        try:
            choose(request, pixel_format, count)
        except cgl.CGLError as exc:
            if "invalid pixel format" not in str(exc).lower():
                raise
        else:
            if ctypes.cast(count, ctypes.POINTER(cgl.GLint))[0]:
                return
        print("Accelerated CGL unavailable. Requesting a compatible offscreen surface.", flush=True)
        choose(rgb_depth, pixel_format, count)
        if not ctypes.cast(count, ctypes.POINTER(cgl.GLint))[0]:
            raise RuntimeError("No compatible CGL surface on this Mac")
    cgl.CGLChoosePixelFormat = choose_surface
