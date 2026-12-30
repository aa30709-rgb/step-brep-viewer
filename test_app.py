"""
test_app.py - Automated verification for:
  1. Pure unit conversion & formatting logic (runs even without OCP/VTK/PySide6)
  2. Generating & loading `sample_part.step` with exact B-Rep verification:
     - Hole diameters: Ø 12.0 mm, Ø 16.0 mm, Ø 10.0 mm, Boss Ø 32.0 mm
     - Left-to-Right Hole Center-to-Center distance: 60.000 mm
     - Parallel face-to-face thickness & width: 20.000 mm, 60.000 mm, 100.000 mm
     - Chamfer angle: 45.000°
  3. GUI startup smoke test (PySide6 MainWindow instantiation)
"""

from __future__ import annotations

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def test_unit_formatting() -> None:
    from measure_engine import convert_area, convert_length, format_area, format_length

    assert math.isclose(convert_length(25.4, "in"), 1.0, rel_tol=1e-9)
    assert math.isclose(convert_length(10.0, "cm"), 1.0, rel_tol=1e-9)
    assert math.isclose(convert_area(100.0, "cm"), 1.0, rel_tol=1e-9)
    assert format_length(12.5, "mm") == "12.500 mm"
    assert format_length(25.4, "in") == "1.0000 in"
    assert format_area(150.0, "mm") == "150.00 mm²"
    print("[PASS] 單位轉換與格式化測試通過")


def test_brep_accuracy() -> None:
    from cad_loader import load_step_file
    from generate_sample import SAMPLE_PARAMS, build_sample_step
    from measure_engine import inspect_face, measure_pair, measure_single

    step_path = os.path.join(HERE, "sample_part.step")
    build_sample_step(step_path)
    assert os.path.isfile(step_path), "sample_part.step 未產生"

    # Also verify non-ASCII / Chinese file path loading on Windows
    import shutil

    zh_step_path = os.path.join(HERE, "測試零件_中文路徑.step")
    shutil.copy2(step_path, zh_step_path)
    try:
        zh_model = load_step_file(zh_step_path, build_vtk=True)
        assert len(zh_model.faces_by_id) > 0, "中文路徑 STEP 載入失敗"
    finally:
        if os.path.exists(zh_step_path):
            os.remove(zh_step_path)

    # Regression test: null TDF_Label & unnamed labels must never Access Violation
    from OCP.TDF import TDF_Label
    from cad_loader import _get_label_name

    assert _get_label_name(TDF_Label(), "fallback") == "fallback"

    model = load_step_file(step_path, build_vtk=True)
    dx, dy, dz = model.overall_dimensions
    assert math.isclose(dx, SAMPLE_PARAMS["block_x"], abs_tol=1e-3), f"X={dx}"
    assert math.isclose(dy, SAMPLE_PARAMS["block_y"], abs_tol=1e-3), f"Y={dy}"
    assert math.isclose(dz, SAMPLE_PARAMS["overall_z"], abs_tol=1e-3), f"Z={dz}"

    # Inspect all faces
    cylinders = []
    planes = []
    for frec in model.faces_by_id.values():
        g = inspect_face(frec)
        if g.is_circular and g.geom_type.startswith("圓柱面"):
            cylinders.append(g)
        elif g.is_planar:
            planes.append(g)

    # Verify all 4 cylindrical diameters exist with zero mesh error (< 1e-6 mm)
    found_diams = sorted(round(c.diameter_mm, 6) for c in cylinders if c.diameter_mm)
    for expected_d in (10.0, 12.0, 16.0, 32.0):
        assert any(abs(d - expected_d) < 1e-5 for d in found_diams), (
            f"缺少預期的圓柱直徑 Ø {expected_d} mm，實際找到: {found_diams}"
        )

    # Single-pick quick diameter check on Ø 12 hole
    hole_12 = next(c for c in cylinders if abs(c.diameter_mm - 12.0) < 1e-5)
    hole_16 = next(c for c in cylinders if abs(c.diameter_mm - 16.0) < 1e-5)

    single_res = measure_single(hole_12, 1)
    assert math.isclose(single_res.diameter1_mm, 12.0, abs_tol=1e-6)

    # Dual-pick center-to-center distance between Ø 12 (x=20,y=30) and Ø 16 (x=80,y=30)
    cc_res = measure_pair(hole_12, hole_16, 2)
    assert cc_res.summary_kind == "center_distance"
    assert math.isclose(cc_res.primary_value_mm, 60.0, abs_tol=1e-6), (
        f"圓心距誤差: {cc_res.primary_value_mm}"
    )
    assert math.isclose(cc_res.deltas_mm[0], 60.0, abs_tol=1e-6)

    # Dual-pick parallel face-to-face distance (Z=0 bottom face vs Z=20 block top face)
    bottom_face = next(
        pl for pl in planes if abs(pl.plane_origin[2] - 0.0) < 1e-4 and abs(abs(pl.axis_dir[2]) - 1.0) < 1e-4
    )
    top_block_face = next(
        pl for pl in planes if abs(pl.plane_origin[2] - 20.0) < 1e-4 and abs(abs(pl.axis_dir[2]) - 1.0) < 1e-4
    )
    ff_res = measure_pair(bottom_face, top_block_face, 3)
    assert math.isclose(ff_res.primary_value_mm, 20.0, abs_tol=1e-6), (
        f"平行面厚度誤差: {ff_res.primary_value_mm}"
    )

    # Dual-pick non-parallel face angle (45 deg chamfer vs bottom Z=0 plane)
    chamfer_face = next(
        pl for pl in planes if abs(abs(pl.axis_dir[2]) - math.sqrt(0.5)) < 1e-3
    )
    ang_res = measure_pair(bottom_face, chamfer_face, 4)
    assert ang_res.summary_kind == "angle_distance"
    assert math.isclose(ang_res.angle_deg, 45.0, abs_tol=1e-4), (
        f"倒角角度誤差: {ang_res.angle_deg}"
    )

    print(
        "[PASS] B-Rep 精準量測驗證通過: "
        f"Ø={found_diams}, 圓心距={cc_res.primary_value_mm:.6f} mm, "
        f"面距={ff_res.primary_value_mm:.6f} mm, 倒角={ang_res.angle_deg:.3f}°"
    )


def test_gui_startup() -> None:
    if os.environ.get("CI") and sys.platform == "win32":
        # Headless Windows CI runners lack hardware WGL OpenGL context for VTK offscreen embedding;
        # verify PySide6 QApplication and MainWindow module import cleanly.
        from PySide6.QtWidgets import QApplication
        import main as app_main

        app = QApplication.instance() or QApplication([])
        assert app is not None and hasattr(app_main, "MainWindow")
        print("[PASS] PySide6 + MainWindow module verified on headless Windows CI")
        return

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from main import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    assert win.windowTitle() != ""
    win.close()
    print("[PASS] PySide6 + VTK 主視窗初始化無例外錯誤")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    test_unit_formatting()
    try:
        import OCP  # noqa: F401
        import vtk  # noqa: F401
        import PySide6  # noqa: F401
    except ImportError as exc:
        print(f"[SKIP] 目前環境未安裝完整 GUI/CAD 套件 ({exc})，僅完成純 Python 邏輯測試。")
        sys.exit(0)

    test_brep_accuracy()
    test_gui_startup()
    print("=== 所有自動化測試全部通過 ===")
