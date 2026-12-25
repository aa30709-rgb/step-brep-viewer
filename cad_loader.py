"""
cad_loader.py - STEP / STP assembly parser, B-Rep topology indexer, color extractor,
and VTK mesh builder using OpenCASCADE (cadquery-ocp / OCP).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

DEFAULT_PART_COLOR: Tuple[float, float, float] = (0.64, 0.71, 0.78)


@dataclass
class FaceRecord:
    """Indexed B-Rep Face with cached triangulation and boundary edges."""

    face_id: int
    part_id: int
    part_name: str
    shape: Any  # OCP.TopoDS.TopoDS_Face
    color: Tuple[float, float, float]
    vertices: Any = None  # np.ndarray shape (N, 3) float32
    triangles: Any = None  # np.ndarray shape (M, 3) int64
    boundary_edge_ids: List[int] = field(default_factory=list)


@dataclass
class EdgeRecord:
    """Indexed B-Rep Edge with cached 3D curve polyline."""

    edge_id: int
    part_id: int
    part_name: str
    shape: Any  # OCP.TopoDS.TopoDS_Edge
    points: List[Tuple[float, float, float]] = field(default_factory=list)


@dataclass
class PartNode:
    """Node in the STEP assembly tree (either an assembly group or a leaf solid/part)."""

    node_id: int
    name: str
    is_assembly: bool = False
    color: Tuple[float, float, float] = DEFAULT_PART_COLOR
    shape: Any = None  # OCP.TopoDS.TopoDS_Shape
    bbox: Tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    children: List["PartNode"] = field(default_factory=list)
    face_ids: List[int] = field(default_factory=list)
    edge_ids: List[int] = field(default_factory=list)
    face_polydata: Any = None  # vtkPolyData
    edge_polydata: Any = None  # vtkPolyData

    @property
    def dimensions(self) -> Tuple[float, float, float]:
        xmin, ymin, zmin, xmax, ymax, zmax = self.bbox
        return (
            max(0.0, xmax - xmin),
            max(0.0, ymax - ymin),
            max(0.0, zmax - zmin),
        )


@dataclass
class LoadedModel:
    """Complete parsed STEP model with assembly hierarchy and B-Rep topology maps."""

    filepath: str
    root_nodes: List[PartNode] = field(default_factory=list)
    parts_by_id: Dict[int, PartNode] = field(default_factory=dict)
    faces_by_id: Dict[int, FaceRecord] = field(default_factory=dict)
    edges_by_id: Dict[int, EdgeRecord] = field(default_factory=dict)
    overall_bbox: Tuple[float, float, float, float, float, float] = (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )

    @property
    def overall_dimensions(self) -> Tuple[float, float, float]:
        xmin, ymin, zmin, xmax, ymax, zmax = self.overall_bbox
        return (
            max(0.0, xmax - xmin),
            max(0.0, ymax - ymin),
            max(0.0, zmax - zmin),
        )


def _compute_shape_bbox(shape: Any) -> Tuple[float, float, float, float, float, float]:
    """Compute tight axis-aligned bounding box for an OCCT TopoDS_Shape."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    box = Bnd_Box()
    try:
        BRepBndLib.AddOptimal_s(shape, box, True, False)
    except Exception:
        BRepBndLib.Add_s(shape, box)

    if box.IsVoid():
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return box.Get()


def _merge_bboxes(
    bboxes: List[Tuple[float, float, float, float, float, float]]
) -> Tuple[float, float, float, float, float, float]:
    valid = [b for b in bboxes if b != (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)]
    if not valid:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return (
        min(b[0] for b in valid),
        min(b[1] for b in valid),
        min(b[2] for b in valid),
        max(b[3] for b in valid),
        max(b[4] for b in valid),
        max(b[5] for b in valid),
    )


def _get_label_name(label: Any, fallback: str) -> str:
    """Extract UTF-8 name from an XCAF TDF_Label."""
    from OCP.TDataStd import TDataStd_Name

    name_attr = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), name_attr):
        text = name_attr.Get().ToExtString().strip()
        if text:
            return text
    return fallback


def _extract_color_from_label(
    color_tool: Any, label: Any
) -> Optional[Tuple[float, float, float]]:
    """Query surface/general/curve color from an XCAF label (compatible with OCP 7.7/7.8)."""
    from OCP.Quantity import Quantity_Color
    from OCP.XCAFDoc import (
        XCAFDoc_ColorCurv,
        XCAFDoc_ColorGen,
        XCAFDoc_ColorSurf,
        XCAFDoc_ColorTool,
    )

    c = Quantity_Color()
    # Direct color label (2-arg static overload in OCCT)
    try:
        if XCAFDoc_ColorTool.GetColor_s(label, c):
            return (float(c.Red()), float(c.Green()), float(c.Blue()))
    except Exception:
        pass

    # Shape label color lookup via shape tool or 3-arg overload if exposed
    for ctype in (XCAFDoc_ColorSurf, XCAFDoc_ColorGen, XCAFDoc_ColorCurv):
        try:
            if color_tool.GetColor(label, ctype, c):
                return (float(c.Red()), float(c.Green()), float(c.Blue()))
        except TypeError:
            break
        except Exception:
            pass
    return None


def _extract_color_from_shape(
    color_tool: Any, shape: Any
) -> Optional[Tuple[float, float, float]]:
    """Query surface/general/curve color directly from a TopoDS_Shape (e.g. Face)."""
    from OCP.Quantity import Quantity_Color
    from OCP.XCAFDoc import XCAFDoc_ColorCurv, XCAFDoc_ColorGen, XCAFDoc_ColorSurf

    c = Quantity_Color()
    for ctype in (XCAFDoc_ColorSurf, XCAFDoc_ColorGen, XCAFDoc_ColorCurv):
        if color_tool.GetColor(shape, ctype, c):
            return (float(c.Red()), float(c.Green()), float(c.Blue()))
    return None


def _sample_edge_points(
    edge: Any, deflection: float
) -> List[Tuple[float, float, float]]:
    """Sample 3D polyline points along a TopoDS_Edge using exact B-Rep curve adaptor."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_QuasiUniformDeflection
    from OCP.GeomAbs import GeomAbs_Line

    pts: List[Tuple[float, float, float]] = []
    try:
        curve = BRepAdaptor_Curve(edge)
        u0 = curve.FirstParameter()
        u1 = curve.LastParameter()
        if not (math.isfinite(u0) and math.isfinite(u1)) or abs(u1 - u0) < 1e-12:
            return pts

        if curve.GetType() == GeomAbs_Line:
            p0 = curve.Value(u0)
            p1 = curve.Value(u1)
            return [(p0.X(), p0.Y(), p0.Z()), (p1.X(), p1.Y(), p1.Z())]

        discretizer = GCPnts_QuasiUniformDeflection(curve, max(deflection * 0.5, 1e-3))
        if discretizer.IsDone() and discretizer.NbPoints() >= 2:
            for i in range(1, discretizer.NbPoints() + 1):
                p = discretizer.Value(i)
                pts.append((p.X(), p.Y(), p.Z()))
            return pts

        # Fallback uniform parameter sampling
        steps = 32
        for i in range(steps + 1):
            u = u0 + (u1 - u0) * (i / steps)
            p = curve.Value(u)
            pts.append((p.X(), p.Y(), p.Z()))
    except Exception:
        pass
    return pts


def _build_part_vtk_geometry(
    part: PartNode,
    color_tool: Any,
    linear_deflection: float,
    angular_deflection: float,
    next_face_id: List[int],
    next_edge_id: List[int],
    faces_by_id: Dict[int, FaceRecord],
    edges_by_id: Dict[int, EdgeRecord],
) -> None:
    """Tessellate a leaf part shape, index all B-Rep faces/edges, and batch-build VTK polydata via NumPy."""
    import numpy as np
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedMapOfShape

    shape = part.shape
    if shape is None or shape.IsNull():
        return

    # Run OCCT incremental mesher in parallel
    BRepMesh_IncrementalMesh(shape, linear_deflection, False, angular_deflection, True)

    # 1. Index all unique edges in this part first so faces can link boundary edge IDs
    edge_map = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_EDGE, edge_map)

    local_edge_index_to_global: Dict[int, int] = {}

    edge_pts_chunks: List[np.ndarray] = []
    edge_conn_chunks: List[np.ndarray] = []
    edge_id_chunks: List[np.ndarray] = []

    edge_pt_cursor = 0
    for idx in range(1, edge_map.Extent() + 1):
        edge = TopoDS.Edge_s(edge_map.FindKey(idx))
        if BRep_Tool.Degenerated_s(edge):
            continue

        pts = _sample_edge_points(edge, linear_deflection)
        n_pts = len(pts)
        if n_pts < 2:
            continue

        gid = next_edge_id[0]
        next_edge_id[0] += 1
        local_edge_index_to_global[idx] = gid

        rec = EdgeRecord(
            edge_id=gid,
            part_id=part.node_id,
            part_name=part.name,
            shape=edge,
            points=pts,
        )
        edges_by_id[gid] = rec
        part.edge_ids.append(gid)

        pts_arr = np.asarray(pts, dtype=np.float32)
        n_segs = n_pts - 1
        seg_starts = np.arange(edge_pt_cursor, edge_pt_cursor + n_segs, dtype=np.int64)
        seg_conn = np.column_stack((seg_starts, seg_starts + 1))

        edge_pts_chunks.append(pts_arr)
        edge_conn_chunks.append(seg_conn)
        edge_id_chunks.append(np.full(n_segs, gid, dtype=np.int32))
        edge_pt_cursor += n_pts

    edge_poly = vtk.vtkPolyData()
    if edge_pts_chunks:
        all_edge_pts = np.ascontiguousarray(np.vstack(edge_pts_chunks), dtype=np.float32)
        all_edge_conn = np.ascontiguousarray(
            np.vstack(edge_conn_chunks).ravel(), dtype=np.int64
        )
        n_lines = all_edge_conn.size // 2
        edge_offsets = np.arange(0, 2 * n_lines + 1, 2, dtype=np.int64)
        all_edge_ids = np.ascontiguousarray(
            np.concatenate(edge_id_chunks), dtype=np.int32
        )

        edge_vtk_points = vtk.vtkPoints()
        edge_vtk_points.SetData(numpy_to_vtk(all_edge_pts, deep=1))

        edge_vtk_lines = vtk.vtkCellArray()
        edge_vtk_lines.SetData(
            numpy_to_vtkIdTypeArray(edge_offsets, deep=1),
            numpy_to_vtkIdTypeArray(all_edge_conn, deep=1),
        )

        edge_id_array = numpy_to_vtk(all_edge_ids, deep=1, array_type=vtk.VTK_INT)
        edge_id_array.SetName("EdgeId")

        edge_poly.SetPoints(edge_vtk_points)
        edge_poly.SetLines(edge_vtk_lines)
        edge_poly.GetCellData().AddArray(edge_id_array)
    part.edge_polydata = edge_poly

    # 2. Index all unique faces in this part and batch-build face mesh via NumPy
    face_map = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, face_map)

    face_pts_chunks: List[np.ndarray] = []
    face_conn_chunks: List[np.ndarray] = []
    face_id_chunks: List[np.ndarray] = []
    face_color_chunks: List[np.ndarray] = []

    pt_offset = 0
    for idx in range(1, face_map.Extent() + 1):
        face = TopoDS.Face_s(face_map.FindKey(idx))
        loc = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, loc)
        if triangulation is None:
            continue

        n_nodes = triangulation.NbNodes()
        n_tris = triangulation.NbTriangles()
        if n_nodes == 0 or n_tris == 0:
            continue

        trsf = loc.Transformation()
        reversed_orient = face.Orientation() == TopAbs_REVERSED

        # Face color overrides part color if present in STEP
        face_rgb = _extract_color_from_shape(color_tool, face) if color_tool is not None else None
        if face_rgb is None:
            face_rgb = part.color
        r_u8 = int(max(0, min(255, round(face_rgb[0] * 255))))
        g_u8 = int(max(0, min(255, round(face_rgb[1] * 255))))
        b_u8 = int(max(0, min(255, round(face_rgb[2] * 255))))

        gid = next_face_id[0]
        next_face_id[0] += 1

        local_verts = np.empty((n_nodes, 3), dtype=np.float32)
        for k in range(1, n_nodes + 1):
            p = triangulation.Node(k).Transformed(trsf)
            local_verts[k - 1, 0] = p.X()
            local_verts[k - 1, 1] = p.Y()
            local_verts[k - 1, 2] = p.Z()

        local_tris = np.empty((n_tris, 3), dtype=np.int64)
        for t in range(1, n_tris + 1):
            n1, n2, n3 = triangulation.Triangle(t).Get()
            if reversed_orient:
                local_tris[t - 1, 0] = n1 - 1
                local_tris[t - 1, 1] = n3 - 1
                local_tris[t - 1, 2] = n2 - 1
            else:
                local_tris[t - 1, 0] = n1 - 1
                local_tris[t - 1, 1] = n2 - 1
                local_tris[t - 1, 2] = n3 - 1

        face_pts_chunks.append(local_verts)
        face_conn_chunks.append(local_tris + pt_offset)
        face_id_chunks.append(np.full(n_tris, gid, dtype=np.int32))
        face_color_chunks.append(
            np.broadcast_to(np.array([r_u8, g_u8, b_u8], dtype=np.uint8), (n_tris, 3))
        )

        pt_offset += n_nodes

        # Collect boundary edge global IDs belonging to this face
        boundary_ids: List[int] = []
        face_edge_map = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(face, TopAbs_EDGE, face_edge_map)
        for fe_i in range(1, face_edge_map.Extent() + 1):
            fe = face_edge_map.FindKey(fe_i)
            mapped_idx = edge_map.FindIndex(fe)
            if mapped_idx > 0 and mapped_idx in local_edge_index_to_global:
                boundary_ids.append(local_edge_index_to_global[mapped_idx])

        f_rec = FaceRecord(
            face_id=gid,
            part_id=part.node_id,
            part_name=part.name,
            shape=face,
            color=face_rgb,
            vertices=local_verts,
            triangles=local_tris,
            boundary_edge_ids=boundary_ids,
        )
        faces_by_id[gid] = f_rec
        part.face_ids.append(gid)

    face_poly = vtk.vtkPolyData()
    if face_pts_chunks:
        all_face_pts = np.ascontiguousarray(np.vstack(face_pts_chunks), dtype=np.float32)
        all_face_conn = np.ascontiguousarray(
            np.vstack(face_conn_chunks).ravel(), dtype=np.int64
        )
        n_total_tris = all_face_conn.size // 3
        face_offsets = np.arange(0, 3 * n_total_tris + 1, 3, dtype=np.int64)
        all_face_ids = np.ascontiguousarray(
            np.concatenate(face_id_chunks), dtype=np.int32
        )
        all_face_colors = np.ascontiguousarray(
            np.vstack(face_color_chunks), dtype=np.uint8
        )

        face_vtk_points = vtk.vtkPoints()
        face_vtk_points.SetData(numpy_to_vtk(all_face_pts, deep=1))

        face_vtk_polys = vtk.vtkCellArray()
        face_vtk_polys.SetData(
            numpy_to_vtkIdTypeArray(face_offsets, deep=1),
            numpy_to_vtkIdTypeArray(all_face_conn, deep=1),
        )

        face_id_array = numpy_to_vtk(all_face_ids, deep=1, array_type=vtk.VTK_INT)
        face_id_array.SetName("FaceId")

        face_color_array = numpy_to_vtk(
            all_face_colors, deep=1, array_type=vtk.VTK_UNSIGNED_CHAR
        )
        face_color_array.SetName("Colors")

        face_poly.SetPoints(face_vtk_points)
        face_poly.SetPolys(face_vtk_polys)
        face_poly.GetCellData().AddArray(face_id_array)
        face_poly.GetCellData().SetScalars(face_color_array)

        # Compute smooth normals per face (splitting sharp edges for crisp CAD shading)
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(face_poly)
        normals.ComputePointNormalsOn()
        normals.ComputeCellNormalsOff()
        normals.SplittingOn()
        normals.SetFeatureAngle(35.0)
        normals.ConsistencyOn()
        normals.AutoOrientNormalsOff()
        normals.Update()
        part.face_polydata = normals.GetOutput()
    else:
        part.face_polydata = face_poly


def load_step_file(
    filepath: str,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> LoadedModel:
    """
    Read a STEP / STP file via OpenCASCADE STEPCAFControl_Reader, extract the
    assembly tree, part names, colors, B-Rep faces/edges, and build VTK meshes.
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"找不到 STEP 檔案: {filepath}")

    def _report(pct: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, msg)

    _report(5, "初始化 OpenCASCADE XCAF 文件...")

    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDF import TDF_Label, TDF_LabelSequence
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopLoc import TopLoc_Location
    from OCP.XCAFApp import XCAFApp_Application
    from OCP.XCAFDoc import XCAFDoc_DocumentTool

    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    app.NewDocument(TCollection_ExtendedString("MDTV-XCAF"), doc)

    reader = STEPCAFControl_Reader()
    reader.SetColorMode(True)
    reader.SetNameMode(True)
    reader.SetLayerMode(True)

    _report(15, f"讀取 STEP 檔案: {os.path.basename(filepath)}...")
    status = reader.ReadFile(str(filepath))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"STEP 檔案解析失敗 (IFSelect status={status})")

    _report(35, "轉換 B-Rep 幾何與裝配體結構...")
    if not reader.Transfer(doc):
        raise RuntimeError("STEPCAF Transfer 失敗，檔案可能損毀或不含有效幾何。")

    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())

    model = LoadedModel(filepath=filepath)
    next_node_id = [1]
    leaf_parts: List[PartNode] = []

    def _traverse_label(
        label: Any,
        parent_loc: Any,
        inherited_color: Tuple[float, float, float],
        depth: int = 0,
    ) -> Optional[PartNode]:
        instance_name = _get_label_name(label, "")
        instance_color = _extract_color_from_label(color_tool, label)

        loc = shape_tool.GetLocation_s(label)
        combined_loc = parent_loc.Multiplied(loc)

        target_label = label
        if shape_tool.IsReference_s(label):
            ref_label = TDF_Label()
            if shape_tool.GetReferredShape_s(label, ref_label):
                target_label = ref_label

        ref_name = _get_label_name(target_label, f"Part_{next_node_id[0]}")
        display_name = instance_name if instance_name else ref_name

        ref_color = _extract_color_from_label(color_tool, target_label)
        effective_color = instance_color or ref_color or inherited_color

        node_id = next_node_id[0]
        next_node_id[0] += 1

        if shape_tool.IsAssembly_s(target_label):
            node = PartNode(
                node_id=node_id,
                name=display_name,
                is_assembly=True,
                color=effective_color,
            )
            comps = TDF_LabelSequence()
            shape_tool.GetComponents_s(target_label, comps)
            child_bboxes: List[Tuple[float, float, float, float, float, float]] = []
            for i in range(1, comps.Length() + 1):
                child = _traverse_label(
                    comps.Value(i), combined_loc, effective_color, depth + 1
                )
                if child is not None:
                    node.children.append(child)
                    child_bboxes.append(child.bbox)
            node.bbox = _merge_bboxes(child_bboxes)
            model.parts_by_id[node.node_id] = node
            return node

        # Leaf part
        raw_shape = shape_tool.GetShape_s(target_label)
        if raw_shape is None or raw_shape.IsNull():
            return None

        located_shape = raw_shape.Moved(combined_loc)
        shape_color = _extract_color_from_shape(color_tool, raw_shape)
        final_color = instance_color or ref_color or shape_color or inherited_color

        bbox = _compute_shape_bbox(located_shape)
        node = PartNode(
            node_id=node_id,
            name=display_name,
            is_assembly=False,
            color=final_color,
            shape=located_shape,
            bbox=bbox,
        )
        model.parts_by_id[node.node_id] = node
        leaf_parts.append(node)
        return node

    _report(50, "建構裝配體零件樹...")
    free_labels = TDF_LabelSequence()
    shape_tool.GetFreeShapes(free_labels)

    identity_loc = TopLoc_Location()
    root_bboxes: List[Tuple[float, float, float, float, float, float]] = []
    for i in range(1, free_labels.Length() + 1):
        root_node = _traverse_label(
            free_labels.Value(i), identity_loc, DEFAULT_PART_COLOR, 0
        )
        if root_node is not None:
            model.root_nodes.append(root_node)
            root_bboxes.append(root_node.bbox)

    if not leaf_parts:
        raise RuntimeError("STEP 檔案中未找到任何可視化 3D 幾何體。")

    model.overall_bbox = _merge_bboxes(root_bboxes)
    dx, dy, dz = model.overall_dimensions
    diag = math.sqrt(dx * dx + dy * dy + dz * dz)
    # Adaptive deflection: crisp curves & holes without excessive triangles on large models
    linear_deflection = max(0.01, min(0.5, diag * 0.0008)) if diag > 0 else 0.05
    angular_deflection = 0.25  # ~14 degrees

    next_face_id = [1]
    next_edge_id = [1]

    total_parts = len(leaf_parts)
    for idx, part in enumerate(leaf_parts):
        pct = 55 + int(42 * (idx / max(1, total_parts)))
        _report(pct, f"建立網格與拓樸索引 ({idx + 1}/{total_parts}): {part.name}")
        _build_part_vtk_geometry(
            part=part,
            color_tool=color_tool,
            linear_deflection=linear_deflection,
            angular_deflection=angular_deflection,
            next_face_id=next_face_id,
            next_edge_id=next_edge_id,
            faces_by_id=model.faces_by_id,
            edges_by_id=model.edges_by_id,
        )

    _report(100, f"載入完成：{total_parts} 個零件，{len(model.faces_by_id)} 個面，{len(model.edges_by_id)} 條邊")
    return model
