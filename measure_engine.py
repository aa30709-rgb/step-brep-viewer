"""
measure_engine.py - Exact OpenCASCADE (OCCT) B-Rep geometry inspection and
precision dimension measurement engine (zero mesh approximation error).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

from cad_loader import EdgeRecord, FaceRecord

UNIT_FACTORS = {
    "mm": 1.0,
    "cm": 0.1,
    "in": 1.0 / 25.4,
}

UNIT_DECIMALS = {
    "mm": 3,
    "cm": 4,
    "in": 4,
}


def convert_length(mm_val: float, unit: str = "mm") -> float:
    return mm_val * UNIT_FACTORS.get(unit, 1.0)


def convert_area(mm2_val: float, unit: str = "mm") -> float:
    f = UNIT_FACTORS.get(unit, 1.0)
    return mm2_val * (f * f)


def format_length(mm_val: float, unit: str = "mm") -> str:
    dec = UNIT_DECIMALS.get(unit, 3)
    return f"{convert_length(mm_val, unit):.{dec}f} {unit}"


def format_area(mm2_val: float, unit: str = "mm") -> str:
    dec = 2 if unit == "mm" else 4
    return f"{convert_area(mm2_val, unit):.{dec}f} {unit}²"


def _vec_sub(
    a: Tuple[float, float, float], b: Tuple[float, float, float]
) -> Tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vec_dot(
    a: Tuple[float, float, float], b: Tuple[float, float, float]
) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vec_norm(a: Tuple[float, float, float]) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _vec_unit(a: Tuple[float, float, float]) -> Tuple[float, float, float]:
    n = _vec_norm(a)
    if n < 1e-12:
        return (0.0, 0.0, 1.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def _dist3d(
    a: Tuple[float, float, float], b: Tuple[float, float, float]
) -> float:
    return _vec_norm(_vec_sub(a, b))


def _format_axis(d: Tuple[float, float, float]) -> str:
    ux, uy, uz = _vec_unit(d)
    # Snap near-canonical axes for clean engineering display
    if abs(abs(ux) - 1.0) < 1e-4:
        return "±X 軸"
    if abs(abs(uy) - 1.0) < 1e-4:
        return "±Y 軸"
    if abs(abs(uz) - 1.0) < 1e-4:
        return "±Z 軸"
    return f"({ux:.3f}, {uy:.3f}, {uz:.3f})"


@dataclass
class EntityGeometry:
    """Exact mathematical B-Rep description of a Face or Edge."""

    kind: str  # "face" or "edge"
    entity_id: int
    part_id: int
    part_name: str
    geom_type: str
    shape: Any
    length_mm: Optional[float] = None
    area_mm2: Optional[float] = None
    radius_mm: Optional[float] = None
    diameter_mm: Optional[float] = None
    center: Optional[Tuple[float, float, float]] = None
    axis_dir: Optional[Tuple[float, float, float]] = None
    plane_origin: Optional[Tuple[float, float, float]] = None
    endpoints: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = None
    is_circular: bool = False
    is_planar: bool = False
    is_linear: bool = False

    def hover_summary(self, unit: str = "mm") -> str:
        """Concise, accurate B-Rep hover readout for HUD / status bar."""
        if self.kind == "edge":
            if self.is_circular and self.diameter_mm is not None and self.radius_mm is not None:
                return (
                    f"[{self.part_name}] {self.geom_type} | "
                    f"Ø {format_length(self.diameter_mm, unit)}  "
                    f"R {format_length(self.radius_mm, unit)}"
                )
            if self.length_mm is not None:
                return (
                    f"[{self.part_name}] {self.geom_type} | "
                    f"長度 L = {format_length(self.length_mm, unit)}"
                )
            return f"[{self.part_name}] {self.geom_type}"

        # Face
        if self.is_circular and self.diameter_mm is not None:
            axis_str = _format_axis(self.axis_dir) if self.axis_dir else ""
            return (
                f"[{self.part_name}] {self.geom_type} | "
                f"Ø {format_length(self.diameter_mm, unit)}  "
                f"R {format_length(self.radius_mm or self.diameter_mm / 2.0, unit)}  "
                f"軸向: {axis_str}"
            )
        if self.is_planar and self.area_mm2 is not None:
            normal_str = _format_axis(self.axis_dir) if self.axis_dir else ""
            return (
                f"[{self.part_name}] {self.geom_type} | "
                f"面積 A = {format_area(self.area_mm2, unit)}  法向: {normal_str}"
            )
        if self.area_mm2 is not None:
            return (
                f"[{self.part_name}] {self.geom_type} | "
                f"面積 A = {format_area(self.area_mm2, unit)}"
            )
        return f"[{self.part_name}] {self.geom_type}"


@dataclass
class MeasurementResult:
    """Structured precision measurement output with dynamic unit formatting."""

    measure_id: int
    mode: str  # "single" or "dual"
    title: str
    summary_kind: str  # "diameter", "length", "area", "distance", "angle_distance", "center_distance"
    primary_value_mm: Optional[float] = None
    secondary_value_mm: Optional[float] = None
    area_mm2: Optional[float] = None
    angle_deg: Optional[float] = None
    diameter1_mm: Optional[float] = None
    diameter2_mm: Optional[float] = None
    axis_distance_mm: Optional[float] = None
    point1: Optional[Tuple[float, float, float]] = None
    point2: Optional[Tuple[float, float, float]] = None
    deltas_mm: Optional[Tuple[float, float, float]] = None
    entity_desc: str = ""
    notes: List[str] = field(default_factory=list)

    def label_3d(self, unit: str = "mm") -> str:
        """Compact label displayed on the 3D viewport annotation."""
        if self.summary_kind == "diameter" and self.diameter1_mm is not None:
            return f"Ø {format_length(self.diameter1_mm, unit)}"
        if self.summary_kind == "length" and self.primary_value_mm is not None:
            return f"L = {format_length(self.primary_value_mm, unit)}"
        if self.summary_kind == "area" and self.area_mm2 is not None:
            return f"A = {format_area(self.area_mm2, unit)}"
        if self.summary_kind == "center_distance" and self.primary_value_mm is not None:
            return f"CC = {format_length(self.primary_value_mm, unit)}"
        if self.summary_kind == "angle_distance" and self.angle_deg is not None:
            if self.primary_value_mm is not None and self.primary_value_mm > 1e-6:
                return f"{self.angle_deg:.2f}° | Min {format_length(self.primary_value_mm, unit)}"
            return f"{self.angle_deg:.2f}°"
        if self.primary_value_mm is not None:
            return format_length(self.primary_value_mm, unit)
        return self.title

    def format_lines(self, unit: str = "mm") -> List[str]:
        """Detailed multi-line breakdown for the measurement panel & clipboard."""
        lines = [f"#{self.measure_id}  {self.title}"]
        if self.entity_desc:
            lines.append(f"  物件: {self.entity_desc}")

        if self.summary_kind == "diameter" and self.diameter1_mm is not None:
            lines.append(f"  直徑 Ø: {format_length(self.diameter1_mm, unit)}")
            lines.append(f"  半徑 R: {format_length(self.diameter1_mm / 2.0, unit)}")
            if self.point1 is not None:
                cx, cy, cz = self.point1
                lines.append(
                    f"  圓心: ({convert_length(cx, unit):.3f}, "
                    f"{convert_length(cy, unit):.3f}, {convert_length(cz, unit):.3f}) {unit}"
                )
        elif self.summary_kind == "length" and self.primary_value_mm is not None:
            lines.append(f"  精準長度: {format_length(self.primary_value_mm, unit)}")
        elif self.summary_kind == "area" and self.area_mm2 is not None:
            lines.append(f"  面積: {format_area(self.area_mm2, unit)}")
        elif self.summary_kind == "center_distance":
            if self.diameter1_mm is not None:
                lines.append(f"  特徵 1 直徑 Ø1: {format_length(self.diameter1_mm, unit)}")
            if self.diameter2_mm is not None:
                lines.append(f"  特徵 2 直徑 Ø2: {format_length(self.diameter2_mm, unit)}")
            if self.primary_value_mm is not None:
                lines.append(f"  圓心距離: {format_length(self.primary_value_mm, unit)}")
            if (
                self.axis_distance_mm is not None
                and self.primary_value_mm is not None
                and abs(self.axis_distance_mm - self.primary_value_mm) > 1e-4
            ):
                lines.append(f"  軸線垂直距: {format_length(self.axis_distance_mm, unit)}")
        elif self.summary_kind == "angle_distance":
            if self.angle_deg is not None:
                lines.append(f"  兩面夾角: {self.angle_deg:.3f}°")
            if self.primary_value_mm is not None:
                lines.append(f"  最小距離: {format_length(self.primary_value_mm, unit)}")
        else:
            if self.primary_value_mm is not None:
                lines.append(f"  精準距離: {format_length(self.primary_value_mm, unit)}")
            if (
                self.secondary_value_mm is not None
                and self.primary_value_mm is not None
                and abs(self.secondary_value_mm - self.primary_value_mm) > 1e-4
            ):
                lines.append(f"  直線距離: {format_length(self.secondary_value_mm, unit)}")
            if self.angle_deg is not None:
                lines.append(f"  夾角: {self.angle_deg:.3f}°")

        if self.deltas_mm is not None:
            dx, dy, dz = self.deltas_mm
            dec = UNIT_DECIMALS.get(unit, 3)
            lines.append(
                f"  ΔX = {convert_length(dx, unit):.{dec}f} | "
                f"ΔY = {convert_length(dy, unit):.{dec}f} | "
                f"ΔZ = {convert_length(dz, unit):.{dec}f} {unit}"
            )

        for n in self.notes:
            lines.append(f"  {n}")
        return lines

    def to_clipboard_text(self, unit: str = "mm") -> str:
        return "\n".join(self.format_lines(unit))


def inspect_edge(edge_rec: EdgeRecord) -> EntityGeometry:
    """Extract exact B-Rep analytical geometry from a TopoDS_Edge."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepGProp import BRepGProp
    from OCP.GeomAbs import (
        GeomAbs_BSplineCurve,
        GeomAbs_Circle,
        GeomAbs_Ellipse,
        GeomAbs_Line,
    )
    from OCP.GProp import GProp_GProps

    edge = edge_rec.shape
    adaptor = BRepAdaptor_Curve(edge)
    ctype = adaptor.GetType()

    props = GProp_GProps()
    BRepGProp.LinearProperties_s(edge, props)
    length_mm = float(props.Mass())

    u0 = adaptor.FirstParameter()
    u1 = adaptor.LastParameter()
    p0 = adaptor.Value(u0)
    p1 = adaptor.Value(u1)
    ep0 = (p0.X(), p0.Y(), p0.Z())
    ep1 = (p1.X(), p1.Y(), p1.Z())

    if ctype == GeomAbs_Circle:
        circ = adaptor.Circle()
        r = float(circ.Radius())
        c = circ.Location()
        d = circ.Axis().Direction()
        is_full = abs((u1 - u0) - 2.0 * math.pi) < 1e-3
        gtype = "圓邊 (Circle)" if is_full else "圓弧邊 (Arc)"
        return EntityGeometry(
            kind="edge",
            entity_id=edge_rec.edge_id,
            part_id=edge_rec.part_id,
            part_name=edge_rec.part_name,
            geom_type=gtype,
            shape=edge,
            length_mm=length_mm,
            radius_mm=r,
            diameter_mm=2.0 * r,
            center=(c.X(), c.Y(), c.Z()),
            axis_dir=(d.X(), d.Y(), d.Z()),
            endpoints=(ep0, ep1),
            is_circular=True,
        )

    if ctype == GeomAbs_Line:
        mid = ((ep0[0] + ep1[0]) * 0.5, (ep0[1] + ep1[1]) * 0.5, (ep0[2] + ep1[2]) * 0.5)
        direction = _vec_unit(_vec_sub(ep1, ep0))
        return EntityGeometry(
            kind="edge",
            entity_id=edge_rec.edge_id,
            part_id=edge_rec.part_id,
            part_name=edge_rec.part_name,
            geom_type="直線邊 (Line)",
            shape=edge,
            length_mm=length_mm,
            center=mid,
            axis_dir=direction,
            endpoints=(ep0, ep1),
            is_linear=True,
        )

    name_map = {
        GeomAbs_Ellipse: "橢圓邊 (Ellipse)",
        GeomAbs_BSplineCurve: "樣條曲線 (B-Spline)",
    }
    com = props.CentreOfMass()
    return EntityGeometry(
        kind="edge",
        entity_id=edge_rec.edge_id,
        part_id=edge_rec.part_id,
        part_name=edge_rec.part_name,
        geom_type=name_map.get(ctype, "曲線邊 (Curve)"),
        shape=edge,
        length_mm=length_mm,
        center=(com.X(), com.Y(), com.Z()),
        endpoints=(ep0, ep1),
    )


def inspect_face(face_rec: FaceRecord) -> EntityGeometry:
    """Extract exact B-Rep analytical geometry from a TopoDS_Face."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp
    from OCP.GeomAbs import (
        GeomAbs_BSplineSurface,
        GeomAbs_Cone,
        GeomAbs_Cylinder,
        GeomAbs_Plane,
        GeomAbs_Sphere,
        GeomAbs_Torus,
    )
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_REVERSED

    face = face_rec.shape
    adaptor = BRepAdaptor_Surface(face, True)
    stype = adaptor.GetType()

    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    area_mm2 = float(props.Mass())
    com = props.CentreOfMass()
    com_pt = (com.X(), com.Y(), com.Z())

    if stype == GeomAbs_Plane:
        pln = adaptor.Plane()
        n = pln.Axis().Direction()
        nx, ny, nz = n.X(), n.Y(), n.Z()
        if face.Orientation() == TopAbs_REVERSED:
            nx, ny, nz = -nx, -ny, -nz
        orig = pln.Location()
        return EntityGeometry(
            kind="face",
            entity_id=face_rec.face_id,
            part_id=face_rec.part_id,
            part_name=face_rec.part_name,
            geom_type="平面 (Plane)",
            shape=face,
            area_mm2=area_mm2,
            center=com_pt,
            axis_dir=(nx, ny, nz),
            plane_origin=(orig.X(), orig.Y(), orig.Z()),
            is_planar=True,
        )

    if stype == GeomAbs_Cylinder:
        cyl = adaptor.Cylinder()
        r = float(cyl.Radius())
        ax = cyl.Axis()
        orig = ax.Location()
        d = ax.Direction()
        ox, oy, oz = orig.X(), orig.Y(), orig.Z()
        dx, dy, dz = _vec_unit((d.X(), d.Y(), d.Z()))
        # Project surface center of mass onto the cylinder axis to obtain exact axial midpoint
        t = _vec_dot(_vec_sub(com_pt, (ox, oy, oz)), (dx, dy, dz))
        axis_center = (ox + t * dx, oy + t * dy, oz + t * dz)
        return EntityGeometry(
            kind="face",
            entity_id=face_rec.face_id,
            part_id=face_rec.part_id,
            part_name=face_rec.part_name,
            geom_type="圓柱面 (Cylinder)",
            shape=face,
            area_mm2=area_mm2,
            radius_mm=r,
            diameter_mm=2.0 * r,
            center=axis_center,
            axis_dir=(dx, dy, dz),
            is_circular=True,
        )

    if stype == GeomAbs_Sphere:
        sph = adaptor.Sphere()
        r = float(sph.Radius())
        c = sph.Location()
        return EntityGeometry(
            kind="face",
            entity_id=face_rec.face_id,
            part_id=face_rec.part_id,
            part_name=face_rec.part_name,
            geom_type="球面 (Sphere)",
            shape=face,
            area_mm2=area_mm2,
            radius_mm=r,
            diameter_mm=2.0 * r,
            center=(c.X(), c.Y(), c.Z()),
            is_circular=True,
        )

    name_map = {
        GeomAbs_Cone: "圓錐面 (Cone)",
        GeomAbs_Torus: "環面 (Torus)",
        GeomAbs_BSplineSurface: "自由曲面 (B-Spline)",
    }
    return EntityGeometry(
        kind="face",
        entity_id=face_rec.face_id,
        part_id=face_rec.part_id,
        part_name=face_rec.part_name,
        geom_type=name_map.get(stype, "曲面 (Surface)"),
        shape=face,
        area_mm2=area_mm2,
        center=com_pt,
    )


def _extrema_min_distance(
    shape1: Any, shape2: Any
) -> Tuple[float, Tuple[float, float, float], Tuple[float, float, float]]:
    """Compute exact minimum B-Rep distance and witness points via BRepExtrema_DistShapeShape."""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    dist_calc = BRepExtrema_DistShapeShape(shape1, shape2)
    dist_calc.Perform()
    if not dist_calc.IsDone() or dist_calc.NbSolution() == 0:
        raise RuntimeError("BRepExtrema_DistShapeShape 無法收斂計算最小距離。")

    d = float(dist_calc.Value())
    p1 = dist_calc.PointOnShape1(1)
    p2 = dist_calc.PointOnShape2(1)
    return d, (p1.X(), p1.Y(), p1.Z()), (p2.X(), p2.Y(), p2.Z())


def measure_single(geom: EntityGeometry, measure_id: int) -> MeasurementResult:
    """Single-pick quick B-Rep inspection measurement."""
    desc = f"{geom.part_name} · {geom.geom_type}"

    if geom.is_circular and geom.diameter_mm is not None:
        notes = []
        if geom.axis_dir is not None:
            notes.append(f"軸向: {_format_axis(geom.axis_dir)}")
        return MeasurementResult(
            measure_id=measure_id,
            mode="single",
            title="圓孔 / 圓柱直徑快查",
            summary_kind="diameter",
            primary_value_mm=geom.diameter_mm,
            diameter1_mm=geom.diameter_mm,
            point1=geom.center,
            entity_desc=desc,
            notes=notes,
        )

    if geom.kind == "edge" and geom.length_mm is not None:
        p1, p2 = geom.endpoints if geom.endpoints else (geom.center, None)
        deltas = None
        if p1 is not None and p2 is not None:
            deltas = (abs(p2[0] - p1[0]), abs(p2[1] - p1[1]), abs(p2[2] - p1[2]))
        return MeasurementResult(
            measure_id=measure_id,
            mode="single",
            title="邊線長度快查",
            summary_kind="length",
            primary_value_mm=geom.length_mm,
            point1=p1,
            point2=p2,
            deltas_mm=deltas,
            entity_desc=desc,
        )

    notes = []
    if geom.is_planar and geom.axis_dir is not None:
        notes.append(f"法向量: {_format_axis(geom.axis_dir)}")
    return MeasurementResult(
        measure_id=measure_id,
        mode="single",
        title="曲面面積快查",
        summary_kind="area",
        area_mm2=geom.area_mm2,
        point1=geom.center,
        entity_desc=desc,
        notes=notes,
    )


def measure_pair(
    g1: EntityGeometry, g2: EntityGeometry, measure_id: int
) -> MeasurementResult:
    """Dual-pick precision B-Rep measurement with automatic geometric dispatch."""
    from OCP.gp import gp_Dir, gp_Lin, gp_Pnt

    desc = f"{g1.geom_type} ↔ {g2.geom_type}"

    # Case 1: Circle / Cylinder <-> Circle / Cylinder
    if g1.is_circular and g2.is_circular and g1.center is not None and g2.center is not None:
        c1, c2 = g1.center, g2.center
        cc_dist = _dist3d(c1, c2)
        deltas = (abs(c2[0] - c1[0]), abs(c2[1] - c1[1]), abs(c2[2] - c1[2]))

        axis_dist: Optional[float] = None
        notes: List[str] = []
        if g1.axis_dir is not None and g2.axis_dir is not None:
            dot = abs(_vec_dot(_vec_unit(g1.axis_dir), _vec_unit(g2.axis_dir)))
            if dot > 1.0 - 1e-4:
                lin1 = gp_Lin(gp_Pnt(*c1), gp_Dir(*g1.axis_dir))
                lin2 = gp_Lin(gp_Pnt(*c2), gp_Dir(*g2.axis_dir))
                axis_dist = float(lin1.Distance(lin2))
                if axis_dist < 1e-4:
                    notes.append("兩軸線同軸 (Coaxial)")
                else:
                    notes.append("兩軸線平行")
            else:
                ang = math.degrees(math.acos(min(1.0, max(-1.0, dot))))
                notes.append(f"軸線夾角: {ang:.3f}°")

        return MeasurementResult(
            measure_id=measure_id,
            mode="dual",
            title="圓孔 / 圓柱 圓心距量測",
            summary_kind="center_distance",
            primary_value_mm=cc_dist,
            diameter1_mm=g1.diameter_mm,
            diameter2_mm=g2.diameter_mm,
            axis_distance_mm=axis_dist,
            point1=c1,
            point2=c2,
            deltas_mm=deltas,
            entity_desc=desc,
            notes=notes,
        )

    # Case 2: Plane <-> Plane
    if (
        g1.is_planar
        and g2.is_planar
        and g1.axis_dir is not None
        and g2.axis_dir is not None
        and g1.plane_origin is not None
        and g2.plane_origin is not None
    ):
        n1 = _vec_unit(g1.axis_dir)
        n2 = _vec_unit(g2.axis_dir)
        cos_a = min(1.0, max(-1.0, abs(_vec_dot(n1, n2))))
        angle_deg = math.degrees(math.acos(cos_a))

        min_dist, p1, p2 = _extrema_min_distance(g1.shape, g2.shape)

        if angle_deg < 1e-3:
            # Analytical perpendicular distance between parallel planes (zero mesh error)
            perp_dist = abs(_vec_dot(_vec_sub(g2.plane_origin, g1.plane_origin), n1))
            # Project p1 along n1 onto plane 2 for a clean perpendicular visual leader
            signed_proj = _vec_dot(_vec_sub(g2.plane_origin, p1), n1)
            vis_p2 = (
                p1[0] + signed_proj * n1[0],
                p1[1] + signed_proj * n1[1],
                p1[2] + signed_proj * n1[2],
            )
            deltas = (
                abs(vis_p2[0] - p1[0]),
                abs(vis_p2[1] - p1[1]),
                abs(vis_p2[2] - p1[2]),
            )
            return MeasurementResult(
                measure_id=measure_id,
                mode="dual",
                title="平行面垂直距離",
                summary_kind="distance",
                primary_value_mm=perp_dist,
                point1=p1,
                point2=vis_p2,
                deltas_mm=deltas,
                entity_desc=desc,
                notes=["兩平面平行 (夾角 0.000°)"],
            )

        deltas = (abs(p2[0] - p1[0]), abs(p2[1] - p1[1]), abs(p2[2] - p1[2]))
        return MeasurementResult(
            measure_id=measure_id,
            mode="dual",
            title="兩平面夾角與最小距離",
            summary_kind="angle_distance",
            primary_value_mm=min_dist,
            angle_deg=angle_deg,
            point1=p1,
            point2=p2,
            deltas_mm=deltas,
            entity_desc=desc,
        )

    # Case 3: General Face / Edge / Point pair via BRepExtrema_DistShapeShape
    min_dist, p1, p2 = _extrema_min_distance(g1.shape, g2.shape)
    deltas = (abs(p2[0] - p1[0]), abs(p2[1] - p1[1]), abs(p2[2] - p1[2]))

    straight_dist: Optional[float] = None
    if g1.center is not None and g2.center is not None:
        straight_dist = _dist3d(g1.center, g2.center)

    angle_deg: Optional[float] = None
    if g1.is_linear and g2.is_linear and g1.axis_dir and g2.axis_dir:
        cos_a = min(1.0, max(-1.0, abs(_vec_dot(_vec_unit(g1.axis_dir), _vec_unit(g2.axis_dir)))))
        angle_deg = math.degrees(math.acos(cos_a))

    title = "幾何最短距離量測"
    if g1.kind == "edge" and g2.kind == "edge":
        title = "邊 ↔ 邊 距離量測"
    elif g1.kind == "face" and g2.kind == "face":
        title = "面 ↔ 面 距離量測"

    return MeasurementResult(
        measure_id=measure_id,
        mode="dual",
        title=title,
        summary_kind="distance",
        primary_value_mm=min_dist,
        secondary_value_mm=straight_dist,
        angle_deg=angle_deg,
        point1=p1,
        point2=p2,
        deltas_mm=deltas,
        entity_desc=desc,
    )
