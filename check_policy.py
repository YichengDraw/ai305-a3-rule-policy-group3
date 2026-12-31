"""Extra static check for interactive inference modules."""

from pathlib import Path
import ast
from demo.public_contract import CONTROL_MODULES, check_source

for path in (Path("demo/demo_policy.py"), Path("demo/transport_geometry.py"), Path("demo/slot_reader.py"), Path("demo/live_source.py"), Path("demo/source_edge.py"), Path("demo/inspect_tray.py"), Path("demo/wrist_slots.py"), Path("demo/tray_reader.py"), Path("demo/live_tracking.py"), Path("demo/source_reader.py"), Path("demo/packet_alignment.py"), Path("demo/reselect.py"), Path("demo/bundle.py"), Path("demo/stock_survey.py"), Path("demo/lean_grip.py"), Path("demo/lean_assist.py"), Path("demo/roll_pinch.py"), Path("demo/scan_features.py"), Path("demo/stand.py"), Path("demo/prop.py"), Path("demo/angled_source.py"), Path("demo/pair_rims.py"), Path("demo/target_stocktake.py")):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.ImportFrom, ast.Import)):
            items = (
                [node.module]
                if isinstance(node, ast.ImportFrom)
                else [a.name for a in node.names]
            )
            for item in items:
                # The existing native CPU projection path only needs a platform
                # check and these two image operators. Keep other sys uses out.
                if path == Path("demo/demo_policy.py"):
                    if item == "sys" and isinstance(node, ast.Import):
                        assert all(not a.asname for a in node.names if a.name == "sys")
                        platform_reads = {n.value for n in ast.walk(tree)
                                          if isinstance(n, ast.Attribute) and n.attr == "platform"}
                        for name in ast.walk(tree):
                            if isinstance(name, ast.Name) and name.id == "sys":
                                assert name in platform_reads, (path, name.lineno, "sys")
                        continue
                    if item == "cpu_edges" and isinstance(node, ast.ImportFrom):
                        assert node.level == 1 and all(a.name in {"make_projector", "make_silhouette"}
                                                       for a in node.names), (path, node.lineno, item)
                        continue
                assert item.split(".")[0] in {
                    "__future__",
                    "pathlib",
                    "math",
                    "functools",
                    "typing",
                    "itertools",
                    "native_nn",
                    "torch",
                    "plugin_spec",
                    "numpy",
                    "reselect", "bundle", "stock_survey", "lean_grip", "lean_assist", "roll_pinch", "scan_features", "stand", "prop", "angled_source", "packet_alignment", "slot_reader", "demo_policy", "transport_geometry", "source_reader", "pair_rims", "source_edge", "inspect_tray", "wrist_slots", "tray_reader", "live_source", "live_tracking", "target_stocktake", "cv2",
                }, (path, node.lineno, item)
        if isinstance(node, ast.Attribute):
            assert node.attr not in {
                "env",
                "qpos",
                "qvel",
                "xpos",
                "xquat",
                "cookies_in_target",
                "cookie_positions",
                "scenario_metrics",
                "randomization_metadata",
                "bind_env",
            }, (path, node.lineno, node.attr)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert node.value not in {
                "seed",
                "scenario_metrics",
                "cookies_in_target",
                "target_counts",
                "target_column_counts",
                "prefilled_remaining",
                "target_prefill",
                "cookie_positions",
            }, (path, node.lineno, node.value)
    print(path, "PASS")

for folder, modules in CONTROL_MODULES.items():
    for module in modules:
        path = Path(folder, module + ".py")
        check_source(path.read_text(encoding="utf-8-sig"), path)
print("Controller source bundle PASS")
