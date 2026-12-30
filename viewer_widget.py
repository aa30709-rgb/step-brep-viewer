"""
viewer_widget.py - High-performance VTK 3D CAD viewport embedded in PySide6.
Provides smooth CAD navigation, edge-priority hover highlighting (zero Z-fighting),
3D B-Rep measurement annotations, display modes, standard views, clipping plane,
reference ground grid, and overall bounding box visualization.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

# Ensure VTK binds to PySide6 on Windows & Linux before importing QVTKRenderWindowInteractor
os.environ.setdefault("QT_API", "pyside6")

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

import vtk
import vtkmodules.qt

vtkmodules.qt.PyQtImpl = "PySide6"
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

from cad_loader import EdgeRecord, FaceRecord, LoadedModel, PartNode
from measure_engine import (
    EntityGeometry,
    MeasurementResult,
    format_length,
    inspect_edge,
    inspect_face,
)


@dataclass
class _PartActors:
    part_id: int
    face_actor: vtk.vtkActor
    edge_actor: vtk.vtkActor
    face_mapper: vtk.vtkPolyDataMapper
    edge_mapper: vtk.vtkPolyDataMapper
    visible: bool = True


@dataclass
class _AnnotationGroup:
    measure_id: int
    result: MeasurementResult
    actors: List[vtk.vtkProp] = field(default_factory=list)
    text_actor: Optional[vtk.vtkBillboardTextActor3D] = None


def _build_edge_polydata_from_points(
    polylines: List[List[Tuple[float, float, float]]]
) -> vtk.vtkPolyData:
    pts = vtk.vtkPoints()
    lines = vtk.vtkCellArray()
    cursor = 0
    for poly in polylines:
        if len(poly) < 2:
            continue
        start = cursor
        for x, y, z in poly:
            pts.InsertNextPoint(x, y, z)
            cursor += 1
        vtk_poly = vtk.vtkPolyLine()
        vtk_poly.GetPointIds().SetNumberOfIds(len(poly))
        for i in range(len(poly)):
            vtk_poly.GetPointIds().SetId(i, start + i)
        lines.InsertNextCell(vtk_poly)
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    pd.SetLines(lines)
    return pd


def _build_face_polydata(face_rec: FaceRecord) -> vtk.vtkPolyData:
    import numpy as np
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

    pd = vtk.vtkPolyData()
    if face_rec.vertices is None or face_rec.triangles is None:
        return pd
    verts = np.ascontiguousarray(face_rec.vertices, dtype=np.float32)
    tris = np.ascontiguousarray(face_rec.triangles, dtype=np.int64)
    if verts.size == 0 or tris.size == 0:
        return pd

    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(verts, deep=1))

    conn = np.ascontiguousarray(tris.ravel(), dtype=np.int64)
    n_tris = conn.size // 3
    offsets = np.arange(0, 3 * n_tris + 1, 3, dtype=np.int64)
    polys = vtk.vtkCellArray()
    polys.SetData(
        numpy_to_vtkIdTypeArray(offsets, deep=1),
        numpy_to_vtkIdTypeArray(conn, deep=1),
    )

    pd.SetPoints(pts)
    pd.SetPolys(polys)
    return pd


class CADViewerWidget(QWidget):
    """Embedded VTK 3D CAD viewer with B-Rep hover highlighting & precision picking."""

    hoverChanged = Signal(str)  # Emits live B-Rep hover info string (empty when nothing hovered)
    partClicked = Signal(int)  # Emits part_id when a part is clicked in normal mode
    entityPicked = Signal(object)  # Emits EntityGeometry when clicked in measurement mode

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        self._model: Optional[LoadedModel] = None
        self._part_actors: Dict[int, _PartActors] = {}
        self._geom_cache: Dict[Tuple[str, int], EntityGeometry] = {}
        self._annotations: Dict[int, _AnnotationGroup] = {}

        self._dark_theme: bool = True
        self._display_mode: str = "shaded_edges"  # shaded_edges | shaded | wireframe | xray
        self._measure_mode: bool = False
        self._unit: str = "mm"

        # Hover & interaction state
        self._is_dragging: bool = False
        self._press_pos: Tuple[int, int] = (0, 0)
        self._last_click_time: float = 0.0
        self._last_hover_time: float = 0.0
        self._hovered_key: Optional[Tuple[str, int]] = None  # ("edge"|"face", id)
        self._highlighted_part_id: Optional[int] = None

        # Clipping plane state
        self._clip_enabled: bool = False
        self._clip_axis: str = "X"
        self._clip_ratio: float = 0.5
        self._clip_invert: bool = False
        self._clip_plane = vtk.vtkPlane()

        # Auxiliary actors
        self._grid_actor: Optional[vtk.vtkActor] = None
        self._grid_visible: bool = True
        self._bbox_actors: List[vtk.vtkProp] = []
        self._bbox_visible: bool = False

        # Setup layout and VTK interactor widget
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.vtk_widget = QVTKRenderWindowInteractor(self)
        layout.addWidget(self.vtk_widget)

        # Floating HUD overlay in bottom-left for instant B-Rep hover readout
        self._hud_label = QLabel(self)
        self._hud_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._hud_label.setStyleSheet(
            "QLabel {"
            "  background-color: rgba(18, 22, 29, 210);"
            "  color: #e6edf3;"
            "  border: 1px solid rgba(88, 166, 255, 140);"
            "  border-radius: 6px;"
            "  padding: 6px 10px;"
            "  font-family: 'Segoe UI', 'Microsoft JhengHei UI', sans-serif;"
            "  font-size: 12px;"
            "}"
        )
        self._hud_label.hide()

        # Configure renderer & window
        self.renderer = vtk.vtkRenderer()
        self.renderer.UseFXAAOn()
        self.renderer.SetUseDepthPeeling(True)
        self.renderer.SetMaximumNumberOfPeels(4)
        self.renderer.SetOcclusionRatio(0.05)

        self.render_window = self.vtk_widget.GetRenderWindow()
        self.render_window.SetMultiSamples(4)
        self.render_window.AddRenderer(self.renderer)

        self.interactor = self.render_window.GetInteractor()
        self._style = vtk.vtkInteractorStyleTrackballCamera()
        self.interactor.SetInteractorStyle(self._style)

        # Pickers (dedicated edge picker & face picker with PickFromList)
        self._edge_picker = vtk.vtkCellPicker()
        self._edge_picker.PickFromListOn()

        self._face_picker = vtk.vtkCellPicker()
        self._face_picker.SetTolerance(0.002)
        self._face_picker.PickFromListOn()

        # Enable global polygon offset resolution to eliminate Z-fighting
        vtk.vtkMapper.SetResolveCoincidentTopologyToPolygonOffset()

        self._init_lights()
        self._init_orientation_axes()
        self._init_highlight_actors()
        self._bind_interactor_events()
        self.set_theme(dark=True)

        self.interactor.Initialize()

    def _init_lights(self) -> None:
        self.renderer.AutomaticLightCreationOff()
        key = vtk.vtkLight()
        key.SetLightTypeToHeadlight()
        key.SetIntensity(0.85)
        self.renderer.AddLight(key)

        fill1 = vtk.vtkLight()
        fill1.SetLightTypeToCameraLight()
        fill1.SetPosition(1.0, 1.0, 1.0)
        fill1.SetIntensity(0.45)
        self.renderer.AddLight(fill1)

        fill2 = vtk.vtkLight()
        fill2.SetLightTypeToCameraLight()
        fill2.SetPosition(-1.0, -0.8, 0.5)
        fill2.SetIntensity(0.30)
        self.renderer.AddLight(fill2)

    def _init_orientation_axes(self) -> None:
        axes = vtk.vtkAxesActor()
        axes.SetTotalLength(1.2, 1.2, 1.2)
        axes.SetShaftTypeToCylinder()
        axes.SetCylinderRadius(0.04)
        self._orient_widget = vtk.vtkOrientationMarkerWidget()
        self._orient_widget.SetOrientationMarker(axes)
        self._orient_widget.SetInteractor(self.interactor)
        self._orient_widget.SetViewport(0.0, 0.0, 0.14, 0.22)
        self._orient_widget.EnabledOn()
        self._orient_widget.InteractiveOff()

    def _init_highlight_actors(self) -> None:
        # 1. Hover Edge Actor: vivid high-contrast bright orange thick line
        self._hover_edge_mapper = vtk.vtkPolyDataMapper()
        self._hover_edge_mapper.SetResolveCoincidentTopologyToPolygonOffset()
        self._hover_edge_mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-4.0, -4.0)
        self._hover_edge_actor = vtk.vtkActor()
        self._hover_edge_actor.SetMapper(self._hover_edge_mapper)
        prop_e = self._hover_edge_actor.GetProperty()
        prop_e.SetColor(1.0, 0.45, 0.0)  # Bright orange
        prop_e.SetLineWidth(5.5)
        prop_e.LightingOff()
        self._hover_edge_actor.PickableOff()
        self._hover_edge_actor.VisibilityOff()
        self.renderer.AddActor(self._hover_edge_actor)

        # 2. Hover Face Fill Actor: bright cyan semi-transparent with negative polygon offset
        self._hover_face_mapper = vtk.vtkPolyDataMapper()
        self._hover_face_mapper.SetResolveCoincidentTopologyToPolygonOffset()
        self._hover_face_mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-2.0, -2.0)
        self._hover_face_actor = vtk.vtkActor()
        self._hover_face_actor.SetMapper(self._hover_face_mapper)
        prop_f = self._hover_face_actor.GetProperty()
        prop_f.SetColor(0.0, 0.90, 1.0)  # Bright cyan
        prop_f.SetOpacity(0.42)
        prop_f.SetAmbient(0.65)
        prop_f.SetDiffuse(0.35)
        prop_f.SetSpecular(0.0)
        self._hover_face_actor.PickableOff()
        self._hover_face_actor.VisibilityOff()
        self.renderer.AddActor(self._hover_face_actor)

        # 3. Hover Face Outline Actor: crisp white boundary contour
        self._hover_face_outline_mapper = vtk.vtkPolyDataMapper()
        self._hover_face_outline_mapper.SetResolveCoincidentTopologyToPolygonOffset()
        self._hover_face_outline_mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-3.5, -3.5)
        self._hover_face_outline_actor = vtk.vtkActor()
        self._hover_face_outline_actor.SetMapper(self._hover_face_outline_mapper)
        prop_fo = self._hover_face_outline_actor.GetProperty()
        prop_fo.SetColor(1.0, 1.0, 1.0)  # Pure white
        prop_fo.SetLineWidth(2.6)
        prop_fo.LightingOff()
        self._hover_face_outline_actor.PickableOff()
        self._hover_face_outline_actor.VisibilityOff()
        self.renderer.AddActor(self._hover_face_outline_actor)

        # 4. Anchor Selection Actor (1st picked entity in dual measurement mode)
        self._anchor_mapper = vtk.vtkPolyDataMapper()
        self._anchor_mapper.SetResolveCoincidentTopologyToPolygonOffset()
        self._anchor_mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-3.0, -3.0)
        self._anchor_mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-5.0, -5.0)
        self._anchor_actor = vtk.vtkActor()
        self._anchor_actor.SetMapper(self._anchor_mapper)
        prop_a = self._anchor_actor.GetProperty()
        prop_a.SetColor(1.0, 0.85, 0.1)  # Vivid yellow
        prop_a.SetOpacity(0.55)
        prop_a.SetLineWidth(6.0)
        prop_a.LightingOff()
        self._anchor_actor.PickableOff()
        self._anchor_actor.VisibilityOff()
        self.renderer.AddActor(self._anchor_actor)

    def _bind_interactor_events(self) -> None:
        self._style.AddObserver("LeftButtonPressEvent", self._on_left_press, 1.0)
        self._style.AddObserver("LeftButtonReleaseEvent", self._on_left_release, 1.0)
        self._style.AddObserver("RightButtonPressEvent", self._on_right_press, 1.0)
        self._style.AddObserver("RightButtonReleaseEvent", self._on_right_release, 1.0)
        self._style.AddObserver("MiddleButtonPressEvent", self._on_middle_press, 1.0)
        self._style.AddObserver("MiddleButtonReleaseEvent", self._on_middle_release, 1.0)
        self._style.AddObserver("MouseMoveEvent", self._on_mouse_move, 1.0)
        self._style.AddObserver("MouseWheelForwardEvent", self._on_wheel_forward, 1.0)
        self._style.AddObserver("MouseWheelBackwardEvent", self._on_wheel_backward, 1.0)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._reposition_hud()

    def _reposition_hud(self) -> None:
        if self._hud_label.isVisible():
            self._hud_label.adjustSize()
            x = max(16, int(self.width() * 0.15))
            y = self.height() - self._hud_label.height() - 16
            self._hud_label.move(x, max(12, y))

    # ------------------------------------------------------------------
    # Theme & Display Settings
    # ------------------------------------------------------------------
    def set_theme(self, dark: bool) -> None:
        self._dark_theme = dark
        self.renderer.GradientBackgroundOn()
        if dark:
            self.renderer.SetBackground(0.09, 0.11, 0.14)
            self.renderer.SetBackground2(0.16, 0.20, 0.26)
            edge_rgb = (0.10, 0.12, 0.16)
            wire_rgb = (0.78, 0.86, 0.96)
            grid_rgb = (0.28, 0.34, 0.42)
            self._hud_label.setStyleSheet(
                "QLabel { background-color: rgba(18, 22, 29, 215); color: #e6edf3; "
                "border: 1px solid rgba(88, 166, 255, 160); border-radius: 6px; "
                "padding: 6px 10px; font-size: 12px; }"
            )
        else:
            self.renderer.SetBackground(0.84, 0.88, 0.92)
            self.renderer.SetBackground2(0.95, 0.97, 0.99)
            edge_rgb = (0.14, 0.16, 0.20)
            wire_rgb = (0.12, 0.22, 0.36)
            grid_rgb = (0.62, 0.68, 0.75)
            self._hud_label.setStyleSheet(
                "QLabel { background-color: rgba(255, 255, 255, 230); color: #1b222c; "
                "border: 1px solid rgba(30, 110, 220, 160); border-radius: 6px; "
                "padding: 6px 10px; font-size: 12px; }"
            )

        target_edge_rgb = wire_rgb if self._display_mode == "wireframe" else edge_rgb
        for pa in self._part_actors.values():
            pa.edge_actor.GetProperty().SetColor(*target_edge_rgb)
        if self._grid_actor is not None:
            self._grid_actor.GetProperty().SetColor(*grid_rgb)
        self.render_window.Render()

    def set_unit(self, unit: str) -> None:
        self._unit = unit
        # Refresh 3D measurement labels
        for group in self._annotations.values():
            if group.text_actor is not None:
                group.text_actor.SetInput(group.result.label_3d(unit))
        # Refresh bounding box dimension labels if visible
        if self._model is not None and self._bbox_visible:
            self._rebuild_bbox_overlay()
        self.render_window.Render()

    def set_measure_mode(self, enabled: bool) -> None:
        self._measure_mode = enabled
        if not enabled:
            self.clear_anchor_highlight()
        self.vtk_widget.setCursor(
            Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor
        )

    def set_display_mode(self, mode: str) -> None:
        """mode in {'shaded_edges', 'shaded', 'wireframe', 'xray'}"""
        self._display_mode = mode
        edge_rgb = (
            (0.78, 0.86, 0.96)
            if (mode == "wireframe" and self._dark_theme)
            else (0.12, 0.22, 0.36)
            if mode == "wireframe"
            else (0.10, 0.12, 0.16)
        )
        for pa in self._part_actors.values():
            if not pa.visible:
                pa.face_actor.VisibilityOff()
                pa.edge_actor.VisibilityOff()
                continue
            pa.edge_actor.GetProperty().SetColor(*edge_rgb)
            if mode == "shaded_edges":
                pa.face_actor.VisibilityOn()
                pa.face_actor.GetProperty().SetOpacity(1.0)
                pa.edge_actor.VisibilityOn()
                pa.edge_actor.GetProperty().SetLineWidth(1.2)
            elif mode == "shaded":
                pa.face_actor.VisibilityOn()
                pa.face_actor.GetProperty().SetOpacity(1.0)
                pa.edge_actor.VisibilityOff()
            elif mode == "wireframe":
                pa.face_actor.VisibilityOff()
                pa.edge_actor.VisibilityOn()
                pa.edge_actor.GetProperty().SetLineWidth(1.5)
            elif mode == "xray":
                pa.face_actor.VisibilityOn()
                pa.face_actor.GetProperty().SetOpacity(0.28)
                pa.edge_actor.VisibilityOn()
                pa.edge_actor.GetProperty().SetLineWidth(1.2)
        self._rebuild_pick_lists()
        self.render_window.Render()

    # ------------------------------------------------------------------
    # Model Loading & Part Visibility
    # ------------------------------------------------------------------
    def set_model(self, model: LoadedModel) -> None:
        """Clear previous scene and render all parts of the loaded STEP model."""
        from cad_loader import build_vtk_polydata_for_model

        self.clear_scene()
        self._model = model
        # Always construct VTK PolyData on the Qt GUI main thread for full thread safety
        build_vtk_polydata_for_model(model)

        for part_id, part in model.parts_by_id.items():
            if part.is_assembly:
                continue

            has_faces = (
                part.face_polydata is not None
                and part.face_polydata.GetNumberOfCells() > 0
            )
            has_edges = (
                part.edge_polydata is not None
                and part.edge_polydata.GetNumberOfCells() > 0
            )
            if not has_faces and not has_edges:
                continue

            face_pd = part.face_polydata if has_faces else vtk.vtkPolyData()
            edge_pd = part.edge_polydata if has_edges else vtk.vtkPolyData()

            face_mapper = vtk.vtkPolyDataMapper()
            face_mapper.SetInputData(face_pd)
            if has_faces:
                face_mapper.SetScalarModeToUseCellData()
                face_mapper.ScalarVisibilityOn()
            else:
                face_mapper.ScalarVisibilityOff()
            face_mapper.SetResolveCoincidentTopologyToPolygonOffset()
            face_mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(1.0, 1.0)

            face_actor = vtk.vtkActor()
            face_actor.SetMapper(face_mapper)
            fp = face_actor.GetProperty()
            fp.SetAmbient(0.18)
            fp.SetDiffuse(0.75)
            fp.SetSpecular(0.30)
            fp.SetSpecularPower(28.0)

            edge_mapper = vtk.vtkPolyDataMapper()
            edge_mapper.SetInputData(edge_pd)
            edge_mapper.ScalarVisibilityOff()
            edge_mapper.SetResolveCoincidentTopologyToPolygonOffset()
            edge_mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-1.0, -1.0)

            edge_actor = vtk.vtkActor()
            edge_actor.SetMapper(edge_mapper)
            ep = edge_actor.GetProperty()
            ep.SetColor(0.10, 0.12, 0.16)
            ep.SetLineWidth(1.2)
            ep.LightingOff()

            self.renderer.AddActor(face_actor)
            self.renderer.AddActor(edge_actor)

            self._part_actors[part_id] = _PartActors(
                part_id=part_id,
                face_actor=face_actor,
                edge_actor=edge_actor,
                face_mapper=face_mapper,
                edge_mapper=edge_mapper,
                visible=True,
            )

        self._rebuild_grid()
        self._rebuild_bbox_overlay()
        self.set_display_mode(self._display_mode)
        self._apply_clipping_plane()
        self.set_standard_view("iso")

    def clear_scene(self) -> None:
        self.clear_all_annotations()
        self._clear_hover()
        self.clear_anchor_highlight()
        for pa in self._part_actors.values():
            self.renderer.RemoveActor(pa.face_actor)
            self.renderer.RemoveActor(pa.edge_actor)
        self._part_actors.clear()
        self._geom_cache.clear()
        self._edge_picker.InitializePickList()
        self._face_picker.InitializePickList()
        if self._grid_actor is not None:
            self.renderer.RemoveActor(self._grid_actor)
            self._grid_actor = None
        for act in self._bbox_actors:
            self.renderer.RemoveViewProp(act)
        self._bbox_actors.clear()
        self._model = None

    def set_part_visibility(self, part_id: int, visible: bool) -> None:
        pa = self._part_actors.get(part_id)
        if pa is None:
            return
        pa.visible = visible
        self._apply_part_visibility(pa)
        self._rebuild_pick_lists()
        self.render_window.Render()

    def set_parts_visibility_map(self, vis_map: Dict[int, bool]) -> None:
        for pid, vis in vis_map.items():
            pa = self._part_actors.get(pid)
            if pa is not None:
                pa.visible = vis
                self._apply_part_visibility(pa)
        self._rebuild_pick_lists()
        self.render_window.Render()

    def highlight_part(self, part_id: Optional[int]) -> None:
        """Briefly emphasize a selected part from the assembly tree."""
        if self._highlighted_part_id is not None:
            prev = self._part_actors.get(self._highlighted_part_id)
            if prev is not None:
                prev.face_actor.GetProperty().SetAmbient(0.18)
                prev.face_actor.GetProperty().EdgeVisibilityOff()
        self._highlighted_part_id = part_id
        if part_id is not None:
            pa = self._part_actors.get(part_id)
            if pa is not None:
                pa.face_actor.GetProperty().SetAmbient(0.45)
        self.render_window.Render()

    def _apply_part_visibility(self, pa: _PartActors) -> None:
        if not pa.visible:
            pa.face_actor.VisibilityOff()
            pa.edge_actor.VisibilityOff()
            return
        if self._display_mode == "shaded_edges":
            pa.face_actor.VisibilityOn()
            pa.edge_actor.VisibilityOn()
        elif self._display_mode == "shaded":
            pa.face_actor.VisibilityOn()
            pa.edge_actor.VisibilityOff()
        elif self._display_mode == "wireframe":
            pa.face_actor.VisibilityOff()
            pa.edge_actor.VisibilityOn()
        elif self._display_mode == "xray":
            pa.face_actor.VisibilityOn()
            pa.edge_actor.VisibilityOn()

    def _rebuild_pick_lists(self) -> None:
        self._edge_picker.InitializePickList()
        self._face_picker.InitializePickList()
        for pa in self._part_actors.values():
            if not pa.visible:
                continue
            self._edge_picker.AddPickList(pa.edge_actor)
            if self._display_mode != "wireframe":
                self._face_picker.AddPickList(pa.face_actor)

    # ------------------------------------------------------------------
    # Camera & Standard Views
    # ------------------------------------------------------------------
    def fit_all(self) -> None:
        if self._model is None:
            return
        self.renderer.ResetCamera(self._model.overall_bbox)
        self.renderer.GetActiveCamera().Zoom(0.92)
        self.renderer.ResetCameraClippingRange()
        self.render_window.Render()

    def set_standard_view(self, view_name: str) -> None:
        if self._model is None:
            return
        xmin, ymin, zmin, xmax, ymax, zmax = self._model.overall_bbox
        cx = (xmin + xmax) * 0.5
        cy = (ymin + ymax) * 0.5
        cz = (zmin + zmax) * 0.5
        diag = max(1.0, math.sqrt((xmax - xmin) ** 2 + (ymax - ymin) ** 2 + (zmax - zmin) ** 2))

        directions = {
            "iso": ((1.0, -1.0, 0.85), (0.0, 0.0, 1.0)),
            "top": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
            "bottom": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
            "front": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
            "back": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            "left": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            "right": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        }
        vec, up = directions.get(view_name, directions["iso"])
        norm = math.sqrt(vec[0] ** 2 + vec[1] ** 2 + vec[2] ** 2)
        vx, vy, vz = vec[0] / norm, vec[1] / norm, vec[2] / norm

        cam = self.renderer.GetActiveCamera()
        cam.SetFocalPoint(cx, cy, cz)
        cam.SetPosition(cx + vx * diag * 1.8, cy + vy * diag * 1.8, cz + vz * diag * 1.8)
        cam.SetViewUp(*up)
        self.renderer.ResetCamera(self._model.overall_bbox)
        cam.Zoom(0.92)
        self.renderer.ResetCameraClippingRange()
        self.render_window.Render()

    # ------------------------------------------------------------------
    # Clipping Plane
    # ------------------------------------------------------------------
    def set_clipping(
        self, enabled: bool, axis: str = "X", ratio: float = 0.5, invert: bool = False
    ) -> None:
        self._clip_enabled = enabled
        self._clip_axis = axis.upper()
        self._clip_ratio = max(0.0, min(1.0, ratio))
        self._clip_invert = invert
        self._apply_clipping_plane()
        self.render_window.Render()

    def _apply_clipping_plane(self) -> None:
        for pa in self._part_actors.values():
            pa.face_mapper.RemoveAllClippingPlanes()
            pa.edge_mapper.RemoveAllClippingPlanes()

        if not self._clip_enabled or self._model is None:
            return

        xmin, ymin, zmin, xmax, ymax, zmax = self._model.overall_bbox
        cx = (xmin + xmax) * 0.5
        cy = (ymin + ymax) * 0.5
        cz = (zmin + zmax) * 0.5
        sign = -1.0 if self._clip_invert else 1.0

        if self._clip_axis == "X":
            ox = xmin + (xmax - xmin) * self._clip_ratio
            self._clip_plane.SetOrigin(ox, cy, cz)
            self._clip_plane.SetNormal(sign, 0.0, 0.0)
        elif self._clip_axis == "Y":
            oy = ymin + (ymax - ymin) * self._clip_ratio
            self._clip_plane.SetOrigin(cx, oy, cz)
            self._clip_plane.SetNormal(0.0, sign, 0.0)
        else:
            oz = zmin + (zmax - zmin) * self._clip_ratio
            self._clip_plane.SetOrigin(cx, cy, oz)
            self._clip_plane.SetNormal(0.0, 0.0, sign)

        for pa in self._part_actors.values():
            pa.face_mapper.AddClippingPlane(self._clip_plane)
            pa.edge_mapper.AddClippingPlane(self._clip_plane)

    # ------------------------------------------------------------------
    # Reference Grid & Overall Bounding Box
    # ------------------------------------------------------------------
    def set_grid_visible(self, visible: bool) -> None:
        self._grid_visible = visible
        if self._grid_actor is not None:
            self._grid_actor.SetVisibility(1 if visible else 0)
            self.render_window.Render()

    def _rebuild_grid(self) -> None:
        if self._grid_actor is not None:
            self.renderer.RemoveActor(self._grid_actor)
            self._grid_actor = None
        if self._model is None:
            return

        xmin, ymin, zmin, xmax, ymax, zmax = self._model.overall_bbox
        cx = (xmin + xmax) * 0.5
        cy = (ymin + ymax) * 0.5
        span = max(xmax - xmin, ymax - ymin, 20.0) * 1.4
        # Snap grid step to nice 1 / 2 / 5 * 10^n
        raw_step = span / 10.0
        mag = 10.0 ** math.floor(math.log10(max(raw_step, 1e-6)))
        step = mag * (5.0 if raw_step / mag >= 4 else 2.0 if raw_step / mag >= 1.8 else 1.0)
        half_n = max(5, int(math.ceil(span / step)))
        extent = half_n * step

        pts = vtk.vtkPoints()
        lines = vtk.vtkCellArray()
        idx = 0
        for i in range(-half_n, half_n + 1):
            offset = i * step
            # X-parallel line
            pts.InsertNextPoint(cx - extent, cy + offset, zmin - 0.02)
            pts.InsertNextPoint(cx + extent, cy + offset, zmin - 0.02)
            l1 = vtk.vtkLine()
            l1.GetPointIds().SetId(0, idx)
            l1.GetPointIds().SetId(1, idx + 1)
            lines.InsertNextCell(l1)
            idx += 2

            # Y-parallel line
            pts.InsertNextPoint(cx + offset, cy - extent, zmin - 0.02)
            pts.InsertNextPoint(cx + offset, cy + extent, zmin - 0.02)
            l2 = vtk.vtkLine()
            l2.GetPointIds().SetId(0, idx)
            l2.GetPointIds().SetId(1, idx + 1)
            lines.InsertNextCell(l2)
            idx += 2

        pd = vtk.vtkPolyData()
        pd.SetPoints(pts)
        pd.SetLines(lines)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(pd)

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*(0.28, 0.34, 0.42) if self._dark_theme else (0.62, 0.68, 0.75))
        prop.SetOpacity(0.45)
        prop.SetLineWidth(1.0)
        prop.LightingOff()
        actor.PickableOff()
        actor.SetVisibility(1 if self._grid_visible else 0)

        self.renderer.AddActor(actor)
        self._grid_actor = actor

    def set_bbox_visible(self, visible: bool) -> None:
        self._bbox_visible = visible
        for act in self._bbox_actors:
            act.SetVisibility(1 if visible else 0)
        self.render_window.Render()

    def _rebuild_bbox_overlay(self) -> None:
        for act in self._bbox_actors:
            self.renderer.RemoveViewProp(act)
        self._bbox_actors.clear()
        if self._model is None:
            return

        xmin, ymin, zmin, xmax, ymax, zmax = self._model.overall_bbox
        dx, dy, dz = self._model.overall_dimensions

        outline = vtk.vtkOutlineSource()
        outline.SetBounds(xmin, xmax, ymin, ymax, zmin, zmax)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(outline.GetOutputPort())

        box_actor = vtk.vtkActor()
        box_actor.SetMapper(mapper)
        bp = box_actor.GetProperty()
        bp.SetColor(0.35, 0.78, 1.0)
        bp.SetLineWidth(1.6)
        bp.LightingOff()
        box_actor.PickableOff()
        box_actor.SetVisibility(1 if self._bbox_visible else 0)
        self.renderer.AddActor(box_actor)
        self._bbox_actors.append(box_actor)

        # Dimension labels along X, Y, Z edges
        label_specs = [
            (f"X: {format_length(dx, self._unit)}", ((xmin + xmax) * 0.5, ymin, zmin), (1.0, 0.45, 0.45)),
            (f"Y: {format_length(dy, self._unit)}", (xmax, (ymin + ymax) * 0.5, zmin), (0.45, 0.95, 0.55)),
            (f"Z: {format_length(dz, self._unit)}", (xmax, ymax, (zmin + zmax) * 0.5), (0.45, 0.78, 1.0)),
        ]
        for text, pos, rgb in label_specs:
            t_actor = self._create_3d_label(text, pos, text_rgb=rgb)
            t_actor.SetVisibility(1 if self._bbox_visible else 0)
            self.renderer.AddViewProp(t_actor)
            self._bbox_actors.append(t_actor)

    # ------------------------------------------------------------------
    # Hover Highlighting & Picking (Edge Priority 8-10 px over Face)
    # ------------------------------------------------------------------
    def _pick_entity_at(self, x: int, y: int) -> Optional[Tuple[str, int]]:
        """
        Detect B-Rep topology under cursor (x, y).
        Edges within ~9 px take priority over faces (with depth occlusion check).
        """
        if self._model is None or not self._part_actors:
            return None

        w, h = self.render_window.GetSize()
        diag = max(1.0, math.hypot(w, h))
        # ~9 pixels expressed as fraction of viewport diagonal
        self._edge_picker.SetTolerance(9.0 / diag)

        cam_pos = self.renderer.GetActiveCamera().GetPosition()

        # 1. Pick front-most face (if faces are visible)
        face_hit_id: Optional[int] = None
        face_dist = float("inf")
        if self._display_mode != "wireframe" and self._face_picker.Pick(x, y, 0.0, self.renderer):
            f_actor = self._face_picker.GetActor()
            cell_id = self._face_picker.GetCellId()
            if f_actor is not None and cell_id >= 0:
                arr = f_actor.GetMapper().GetInput().GetCellData().GetArray("FaceId")
                if arr is not None:
                    face_hit_id = int(arr.GetValue(cell_id))
                    fp = self._face_picker.GetPickPosition()
                    face_dist = math.dist(cam_pos, fp)

        # 2. Pick edge within ~9 px tolerance
        edge_hit_id: Optional[int] = None
        edge_dist = float("inf")
        if self._edge_picker.Pick(x, y, 0.0, self.renderer):
            e_actor = self._edge_picker.GetActor()
            cell_id = self._edge_picker.GetCellId()
            if e_actor is not None and cell_id >= 0:
                arr = e_actor.GetMapper().GetInput().GetCellData().GetArray("EdgeId")
                if arr is not None:
                    edge_hit_id = int(arr.GetValue(cell_id))
                    ep = self._edge_picker.GetPickPosition()
                    edge_dist = math.dist(cam_pos, ep)

        # 3. Edge wins if visible (not occluded behind front face)
        if edge_hit_id is not None:
            dx, dy, dz = self._model.overall_dimensions
            model_diag = max(1.0, math.sqrt(dx * dx + dy * dy + dz * dz))
            depth_margin = max(0.5, model_diag * 0.015)
            if face_hit_id is None or edge_dist <= face_dist + depth_margin:
                return ("edge", edge_hit_id)

        if face_hit_id is not None:
            return ("face", face_hit_id)

        return None

    def _get_entity_geometry(self, kind: str, entity_id: int) -> Optional[EntityGeometry]:
        key = (kind, entity_id)
        if key in self._geom_cache:
            return self._geom_cache[key]
        if self._model is None:
            return None
        try:
            if kind == "edge":
                rec = self._model.edges_by_id.get(entity_id)
                if rec is None:
                    return None
                geom = inspect_edge(rec)
            else:
                rec = self._model.faces_by_id.get(entity_id)
                if rec is None:
                    return None
                geom = inspect_face(rec)
            self._geom_cache[key] = geom
            return geom
        except Exception:
            return None

    def _update_hover(self, x: int, y: int) -> None:
        hit = self._pick_entity_at(x, y)
        if hit == self._hovered_key:
            return

        self._hovered_key = hit
        if hit is None or self._model is None:
            self._clear_hover()
            return

        kind, eid = hit
        if kind == "edge":
            self._hover_face_actor.VisibilityOff()
            self._hover_face_outline_actor.VisibilityOff()
            rec = self._model.edges_by_id.get(eid)
            if rec is not None and rec.points:
                pd = _build_edge_polydata_from_points([rec.points])
                self._hover_edge_mapper.SetInputData(pd)
                self._hover_edge_actor.VisibilityOn()
        else:
            self._hover_edge_actor.VisibilityOff()
            rec = self._model.faces_by_id.get(eid)
            if (
                rec is not None
                and rec.vertices is not None
                and rec.triangles is not None
                and len(rec.vertices) > 0
                and len(rec.triangles) > 0
            ):
                face_pd = _build_face_polydata(rec)
                self._hover_face_mapper.SetInputData(face_pd)
                self._hover_face_actor.VisibilityOn()

                # White boundary contour from face's exact B-Rep edges
                boundary_polys: List[List[Tuple[float, float, float]]] = []
                for bid in rec.boundary_edge_ids:
                    erec = self._model.edges_by_id.get(bid)
                    if erec is not None and erec.points:
                        boundary_polys.append(erec.points)
                if boundary_polys:
                    outline_pd = _build_edge_polydata_from_points(boundary_polys)
                    self._hover_face_outline_mapper.SetInputData(outline_pd)
                    self._hover_face_outline_actor.VisibilityOn()
                else:
                    self._hover_face_outline_actor.VisibilityOff()

        geom = self._get_entity_geometry(kind, eid)
        if geom is not None:
            summary = geom.hover_summary(self._unit)
            self._hud_label.setText(summary)
            self._hud_label.show()
            self._reposition_hud()
            self.hoverChanged.emit(summary)
        else:
            self._hud_label.hide()
            self.hoverChanged.emit("")

        self.render_window.Render()

    def _clear_hover(self) -> None:
        changed = (
            self._hover_edge_actor.GetVisibility()
            or self._hover_face_actor.GetVisibility()
            or self._hover_face_outline_actor.GetVisibility()
        )
        self._hovered_key = None
        self._hover_edge_actor.VisibilityOff()
        self._hover_face_actor.VisibilityOff()
        self._hover_face_outline_actor.VisibilityOff()
        self._hud_label.hide()
        self.hoverChanged.emit("")
        if changed:
            self.render_window.Render()

    def set_anchor_highlight(self, geom: EntityGeometry) -> None:
        """Keep the first selected entity in dual measurement visibly highlighted."""
        if self._model is None:
            return
        if geom.kind == "edge":
            rec = self._model.edges_by_id.get(geom.entity_id)
            if rec is not None and rec.points:
                self._anchor_mapper.SetInputData(_build_edge_polydata_from_points([rec.points]))
                self._anchor_actor.GetProperty().SetOpacity(1.0)
                self._anchor_actor.VisibilityOn()
        else:
            rec = self._model.faces_by_id.get(geom.entity_id)
            if rec is not None and rec.vertices is not None and len(rec.vertices) > 0:
                self._anchor_mapper.SetInputData(_build_face_polydata(rec))
                self._anchor_actor.GetProperty().SetOpacity(0.50)
                self._anchor_actor.VisibilityOn()
        self.render_window.Render()

    def clear_anchor_highlight(self) -> None:
        if self._anchor_actor.GetVisibility():
            self._anchor_actor.VisibilityOff()
            self.render_window.Render()

    # ------------------------------------------------------------------
    # 3D Measurement Annotations
    # ------------------------------------------------------------------
    def _create_3d_label(
        self,
        text: str,
        pos: Tuple[float, float, float],
        text_rgb: Tuple[float, float, float] = (1.0, 0.96, 0.45),
    ) -> vtk.vtkBillboardTextActor3D:
        actor = vtk.vtkBillboardTextActor3D()
        actor.SetInput(text)
        actor.SetPosition(*pos)
        tp = actor.GetTextProperty()
        tp.SetFontSize(14)
        tp.SetBold(True)
        tp.SetColor(*text_rgb)
        tp.SetBackgroundColor(0.08, 0.10, 0.14)
        tp.SetBackgroundOpacity(0.86)
        tp.SetFrame(True)
        tp.SetFrameColor(*text_rgb)
        tp.SetFrameWidth(1)
        tp.SetJustificationToCentered()
        tp.SetVerticalJustificationToCentered()
        actor.PickableOff()
        return actor

    def add_measurement_annotation(self, result: MeasurementResult) -> None:
        """Draw 3D dimension line, endpoint spheres, axis projection dashes, and text callout."""
        if self._model is None:
            return

        dx, dy, dz = self._model.overall_dimensions
        diag = max(1.0, math.sqrt(dx * dx + dy * dy + dz * dz))
        marker_r = max(0.25, diag * 0.0075)

        group = _AnnotationGroup(measure_id=result.measure_id, result=result)

        def _add_sphere(pt: Tuple[float, float, float], rgb: Tuple[float, float, float]) -> None:
            s = vtk.vtkSphereSource()
            s.SetCenter(*pt)
            s.SetRadius(marker_r)
            s.SetThetaResolution(14)
            s.SetPhiResolution(14)
            m = vtk.vtkPolyDataMapper()
            m.SetInputConnection(s.GetOutputPort())
            a = vtk.vtkActor()
            a.SetMapper(m)
            a.GetProperty().SetColor(*rgb)
            a.GetProperty().LightingOff()
            a.PickableOff()
            self.renderer.AddActor(a)
            group.actors.append(a)

        def _add_segment(
            p1: Tuple[float, float, float],
            p2: Tuple[float, float, float],
            rgb: Tuple[float, float, float],
            width: float = 2.8,
            dashed: bool = False,
        ) -> None:
            if dashed:
                # Build clean manual dashed segments so it works reliably on all OpenGL drivers
                dist = math.dist(p1, p2)
                if dist < 1e-6:
                    return
                n_dashes = max(4, min(30, int(dist / max(marker_r * 2.5, 1.0))))
                pts = vtk.vtkPoints()
                lines = vtk.vtkCellArray()
                idx = 0
                for i in range(n_dashes):
                    t0 = i / n_dashes
                    t1 = (i + 0.55) / n_dashes
                    a_pt = (
                        p1[0] + (p2[0] - p1[0]) * t0,
                        p1[1] + (p2[1] - p1[1]) * t0,
                        p1[2] + (p2[2] - p1[2]) * t0,
                    )
                    b_pt = (
                        p1[0] + (p2[0] - p1[0]) * t1,
                        p1[1] + (p2[1] - p1[1]) * t1,
                        p1[2] + (p2[2] - p1[2]) * t1,
                    )
                    pts.InsertNextPoint(*a_pt)
                    pts.InsertNextPoint(*b_pt)
                    seg = vtk.vtkLine()
                    seg.GetPointIds().SetId(0, idx)
                    seg.GetPointIds().SetId(1, idx + 1)
                    lines.InsertNextCell(seg)
                    idx += 2
                pd = vtk.vtkPolyData()
                pd.SetPoints(pts)
                pd.SetLines(lines)
                m = vtk.vtkPolyDataMapper()
                m.SetInputData(pd)
            else:
                ls = vtk.vtkLineSource()
                ls.SetPoint1(*p1)
                ls.SetPoint2(*p2)
                m = vtk.vtkPolyDataMapper()
                m.SetInputConnection(ls.GetOutputPort())

            m.SetResolveCoincidentTopologyToPolygonOffset()
            m.SetRelativeCoincidentTopologyLineOffsetParameters(-6.0, -6.0)
            a = vtk.vtkActor()
            a.SetMapper(m)
            a.GetProperty().SetColor(*rgb)
            a.GetProperty().SetLineWidth(width)
            a.GetProperty().LightingOff()
            a.PickableOff()
            self.renderer.AddActor(a)
            group.actors.append(a)

        p1 = result.point1
        p2 = result.point2

        if p1 is not None and p2 is not None and math.dist(p1, p2) > 1e-6:
            _add_sphere(p1, (1.0, 0.88, 0.15))
            _add_sphere(p2, (1.0, 0.88, 0.15))
            _add_segment(p1, p2, (1.0, 0.88, 0.15), width=3.2, dashed=False)

            # Axis projection dashed lines when Δ spans more than 1 axis
            ax_x = (p2[0], p1[1], p1[2])
            ax_xy = (p2[0], p2[1], p1[2])
            non_zero_axes = sum(
                1 for d in (abs(p2[0] - p1[0]), abs(p2[1] - p1[1]), abs(p2[2] - p1[2])) if d > 1e-4
            )
            if non_zero_axes >= 2:
                if abs(p2[0] - p1[0]) > 1e-4:
                    _add_segment(p1, ax_x, (0.95, 0.35, 0.35), width=1.6, dashed=True)
                if abs(p2[1] - p1[1]) > 1e-4:
                    _add_segment(ax_x, ax_xy, (0.35, 0.90, 0.45), width=1.6, dashed=True)
                if abs(p2[2] - p1[2]) > 1e-4:
                    _add_segment(ax_xy, p2, (0.35, 0.68, 1.0), width=1.6, dashed=True)

            label_pos = ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5, (p1[2] + p2[2]) * 0.5)
        elif p1 is not None:
            _add_sphere(p1, (0.20, 0.95, 0.65))
            label_pos = p1
        else:
            label_pos = None

        if label_pos is not None:
            text_actor = self._create_3d_label(result.label_3d(self._unit), label_pos)
            self.renderer.AddViewProp(text_actor)
            group.actors.append(text_actor)
            group.text_actor = text_actor

        self._annotations[result.measure_id] = group
        self.render_window.Render()

    def remove_measurement_annotation(self, measure_id: int) -> None:
        group = self._annotations.pop(measure_id, None)
        if group is None:
            return
        for act in group.actors:
            self.renderer.RemoveViewProp(act)
        self.render_window.Render()

    def clear_all_annotations(self) -> None:
        for group in self._annotations.values():
            for act in group.actors:
                self.renderer.RemoveViewProp(act)
        self._annotations.clear()
        self.render_window.Render()

    # ------------------------------------------------------------------
    # Mouse Interactor Callbacks
    # ------------------------------------------------------------------
    def _on_left_press(self, obj, event) -> None:
        self._press_pos = self.interactor.GetEventPosition()
        self._is_dragging = True
        if self.interactor.GetShiftKey():
            self._style.StartPan()
        else:
            self._style.OnLeftButtonDown()

    def _on_left_release(self, obj, event) -> None:
        self._is_dragging = False
        if self._style.GetState() == vtk.VTKIS_PAN:
            self._style.EndPan()
        else:
            self._style.OnLeftButtonUp()

        release_pos = self.interactor.GetEventPosition()
        move_px = math.hypot(
            release_pos[0] - self._press_pos[0], release_pos[1] - self._press_pos[1]
        )
        if move_px > 4.0:
            return

        # Double-click -> Fit All
        now = time.monotonic()
        if now - self._last_click_time < 0.30:
            self._last_click_time = 0.0
            self.fit_all()
            return
        self._last_click_time = now

        # Single click -> Pick geometry or part
        hit = self._pick_entity_at(release_pos[0], release_pos[1])
        if hit is None:
            return
        kind, eid = hit
        geom = self._get_entity_geometry(kind, eid)
        if geom is None:
            return

        if self._measure_mode:
            self.entityPicked.emit(geom)
        else:
            self.partClicked.emit(geom.part_id)

    def _on_right_press(self, obj, event) -> None:
        self._is_dragging = True
        self._style.StartPan()

    def _on_right_release(self, obj, event) -> None:
        self._is_dragging = False
        self._style.EndPan()

    def _on_middle_press(self, obj, event) -> None:
        self._is_dragging = True
        self._style.OnMiddleButtonDown()

    def _on_middle_release(self, obj, event) -> None:
        self._is_dragging = False
        self._style.OnMiddleButtonUp()

    def _on_mouse_move(self, obj, event) -> None:
        if self._is_dragging:
            self._style.OnMouseMove()
            return

        # Throttle hover detection to ~35 Hz for smooth responsiveness
        now = time.monotonic()
        if now - self._last_hover_time < 0.028:
            return
        self._last_hover_time = now
        x, y = self.interactor.GetEventPosition()
        self._update_hover(x, y)

    def _zoom_toward_cursor(self, factor: float) -> None:
        """Zoom camera toward the cursor ray for intuitive CAD navigation."""
        cam = self.renderer.GetActiveCamera()
        x, y = self.interactor.GetEventPosition()

        # World point on focal plane under cursor
        fp = cam.GetFocalPoint()
        self.renderer.SetWorldPoint(fp[0], fp[1], fp[2], 1.0)
        self.renderer.WorldToDisplay()
        focal_depth = self.renderer.GetDisplayPoint()[2]

        self.renderer.SetDisplayPoint(x, y, focal_depth)
        self.renderer.DisplayToWorld()
        wp = self.renderer.GetWorldPoint()
        if wp[3] != 0.0:
            target = (wp[0] / wp[3], wp[1] / wp[3], wp[2] / wp[3])
            shift = 1.0 - 1.0 / factor
            pos = cam.GetPosition()
            new_fp = (
                fp[0] + (target[0] - fp[0]) * shift,
                fp[1] + (target[1] - fp[1]) * shift,
                fp[2] + (target[2] - fp[2]) * shift,
            )
            new_pos = (
                pos[0] + (target[0] - fp[0]) * shift,
                pos[1] + (target[1] - fp[1]) * shift,
                pos[2] + (target[2] - fp[2]) * shift,
            )
            cam.SetFocalPoint(*new_fp)
            cam.SetPosition(*new_pos)

        cam.Dolly(factor)
        self.renderer.ResetCameraClippingRange()
        self.render_window.Render()

    def _on_wheel_forward(self, obj, event) -> None:
        self._zoom_toward_cursor(1.18)

    def _on_wheel_backward(self, obj, event) -> None:
        self._zoom_toward_cursor(1.0 / 1.18)
