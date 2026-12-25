"""
generate_sample.py - Procedurally generates `sample_part.step` using OpenCASCADE (OCP)
with exact engineering dimensions for automated B-Rep measurement verification:
  - Base Block:       100.0 x 60.0 x 20.0 mm  (X: 0..100, Y: 0..60, Z: 0..20)
  - Top Boss:         Center (50, 30), Outer Diameter Ø 32.0 mm, Height 15.0 mm (Z: 20..35)
  - Left Through-Hole:  Center (20, 30), Diameter Ø 12.0 mm
  - Right Through-Hole: Center (80, 30), Diameter Ø 16.0 mm
    -> Exact Hole-to-Hole Center Distance: 60.000 mm
  - Center Through-Hole: Center (50, 30), Diameter Ø 10.0 mm
  - Top Block Outer Chamfer: 2.0 mm x 45°
"""

from __future__ import annotations

import os
from typing import Tuple


# Exact ground-truth modeling parameters (in mm)
SAMPLE_PARAMS = {
    "block_x": 100.0,
    "block_y": 60.0,
    "block_z": 20.0,
    "boss_diameter": 32.0,
    "boss_height": 15.0,
    "overall_z": 35.0,
    "left_hole_center": (20.0, 30.0),
    "left_hole_diameter": 12.0,
    "right_hole_center": (80.0, 30.0),
    "right_hole_diameter": 16.0,
    "center_hole_center": (50.0, 30.0),
    "center_hole_diameter": 10.0,
    "hole_cc_distance": 60.0,
    "chamfer_size": 2.0,
    "chamfer_angle_deg": 45.0,
}


def build_sample_step(output_path: str = "sample_part.step") -> str:
    """Create sample_part.step with XCAF name and color metadata."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.STEPControl import STEPControl_AsIs
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_IndexedMapOfShape
    from OCP.XCAFApp import XCAFApp_Application
    from OCP.XCAFDoc import XCAFDoc_ColorSurf, XCAFDoc_DocumentTool

    p = SAMPLE_PARAMS

    # 1. Base block: 100 x 60 x 20 mm
    block = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 0.0), p["block_x"], p["block_y"], p["block_z"]).Shape()

    # 2. Chamfer top 4 outer edges (2.0 mm x 45 deg)
    chamfer = BRepFilletAPI_MakeChamfer(block)
    edge_face_map = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(block, TopAbs_EDGE, TopAbs_FACE, edge_face_map)
    edge_map = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(block, TopAbs_EDGE, edge_map)

    from OCP.BRepAdaptor import BRepAdaptor_Curve

    for i in range(1, edge_map.Extent() + 1):
        edge = TopoDS.Edge_s(edge_map.FindKey(i))
        curve = BRepAdaptor_Curve(edge)
        p0 = curve.Value(curve.FirstParameter())
        p1 = curve.Value(curve.LastParameter())
        # Select edges lying on top face Z = 20.0
        if abs(p0.Z() - p["block_z"]) < 1e-4 and abs(p1.Z() - p["block_z"]) < 1e-4:
            adj_faces = edge_face_map.FindFromKey(edge)
            if adj_faces.Extent() >= 1:
                try:
                    chamfer.Add(p["chamfer_size"], edge)
                except TypeError:
                    chamfer.Add(p["chamfer_size"], edge, TopoDS.Face_s(adj_faces.First()))

    chamfer.Build()
    shape = chamfer.Shape() if chamfer.IsDone() else block

    # 3. Fuse central cylindrical boss: center (50, 30, 20), Ø 32 mm, H = 15 mm
    boss_ax = gp_Ax2(gp_Pnt(50.0, 30.0, p["block_z"]), gp_Dir(0.0, 0.0, 1.0))
    boss = BRepPrimAPI_MakeCylinder(boss_ax, p["boss_diameter"] / 2.0, p["boss_height"]).Shape()
    shape = BRepAlgoAPI_Fuse(shape, boss).Shape()

    # 4. Cut three precision through-holes
    holes: Tuple[Tuple[float, float, float], ...] = (
        (p["left_hole_center"][0], p["left_hole_center"][1], p["left_hole_diameter"]),
        (p["right_hole_center"][0], p["right_hole_center"][1], p["right_hole_diameter"]),
        (p["center_hole_center"][0], p["center_hole_center"][1], p["center_hole_diameter"]),
    )
    for hx, hy, diam in holes:
        h_ax = gp_Ax2(gp_Pnt(hx, hy, -5.0), gp_Dir(0.0, 0.0, 1.0))
        cyl = BRepPrimAPI_MakeCylinder(h_ax, diam / 2.0, p["overall_z"] + 15.0).Shape()
        shape = BRepAlgoAPI_Cut(shape, cyl).Shape()

    # 5. Write STEP with XCAF part name & CAD metallic blue color
    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    app.NewDocument(TCollection_ExtendedString("MDTV-XCAF"), doc)

    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())

    label = shape_tool.AddShape(shape, False)
    TDataStd_Name.Set_s(label, TCollection_ExtendedString("Sample_Machined_Block"))
    color = Quantity_Color(0.26, 0.52, 0.78, Quantity_TOC_RGB)
    color_tool.SetColor(label, color, XCAFDoc_ColorSurf)

    writer = STEPCAFControl_Writer()
    writer.SetColorMode(True)
    writer.SetNameMode(True)
    writer.Transfer(doc, STEPControl_AsIs)
    status = writer.Write(os.path.abspath(output_path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"寫出 STEP 失敗 (status={status})")

    return os.path.abspath(output_path)


if __name__ == "__main__":
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out = build_sample_step(os.path.join(os.path.dirname(__file__), "sample_part.step"))
    print(f"Generated sample STEP file: {out}")
