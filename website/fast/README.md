This directory contains a modified MuJoCo 3.17.0 web engine. Its sparse projection is a port of demo/mac/contact.c. It preserves the original fallback, integration, solver settings, and 50 substeps per action.

To reproduce the bundled binary, run rebuild.py here with Python 3, Zig 0.14.1, wabt 1.0.37 and binaryen 123.0 in PATH. Set INC to the MuJoCo 3.17.0 include directory and INPUT to the absolute path to the original mujoco.wasm from the package pinned by website/browser_build.py. This helper links by function index for that exact binary. Never reuse it with another engine build.
