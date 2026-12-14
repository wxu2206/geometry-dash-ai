"""Bounded classical local-geometry detection for high-contrast gameplay views."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from math import ceil

import numpy as np

from geometry_dash_ai.capture.models import CapturedFrame
from geometry_dash_ai.vision.components import MAX_COMPONENTS, Component, analysis_scale, components
from geometry_dash_ai.vision.models import GeometryDetection, PlayerDetection, ScreenBox


@dataclass(frozen=True, slots=True)
class GeometryDetectorConfig:
    minimum_area_px: int = 16
    minimum_floor_width_px: int = 24

    def __post_init__(self) -> None:
        if not 1 <= self.minimum_area_px <= 10_000 or not 1 <= self.minimum_floor_width_px <= 7_680:
            raise ValueError("geometry detector bounds are invalid")


class ClassicalGeometryDetector:
    """Find bright floor/platform shapes and red triangular-hazard candidates.

    This deliberately favors conservative high-confidence detections over trying
    to classify every decorated Geometry Dash object.
    """

    def __init__(self, config: GeometryDetectorConfig | None = None) -> None:
        self._config = config or GeometryDetectorConfig()

    def detect(self, frame: CapturedFrame, player: PlayerDetection | None) -> GeometryDetection:
        scale = analysis_scale(frame.width, frame.height)
        rgb = frame.image[::scale, ::scale, :3]
        brightness = rgb.max(axis=2)
        bright = (brightness >= 170) & (rgb.min(axis=2) >= 90)
        if player is not None:
            self._erase_box(
                bright,
                ScreenBox(
                    player.bounds.x / scale,
                    player.bounds.y / scale,
                    player.bounds.width / scale,
                    player.bounds.height / scale,
                ),
            )
        minimum_width = max(2, self._config.minimum_floor_width_px // scale)
        floors = self._horizontal_segments(bright, lower_half=True, minimum_width=minimum_width)
        ceiling_segments = self._horizontal_segments(
            bright, lower_half=False, minimum_width=minimum_width
        )
        object_mask = bright.copy()
        for surface in (*floors, *ceiling_segments[:1]):
            self._erase_box(object_mask, surface)
        minimum_area = max(2, self._config.minimum_area_px // (scale * scale))
        solid_boxes = (
            box
            for item in components(object_mask, minimum_area)
            for box in self._solid_boxes(object_mask, item, minimum_area)
        )
        solids = tuple(islice(solid_boxes, MAX_COMPONENTS))
        red = (
            (rgb[:, :, 0].astype(np.int16) - rgb[:, :, 1].astype(np.int16) >= 80)
            & (rgb[:, :, 0].astype(np.int16) - rgb[:, :, 2].astype(np.int16) >= 80)
            & (rgb[:, :, 0] >= 150)
        )
        spikes = tuple(
            box
            for item in components(red, minimum_area)
            for box in self._spike_boxes(item, floors)
        )
        floors = tuple(self._scale_box(box, scale) for box in floors)
        solids = tuple(self._scale_box(box, scale) for box in solids)
        spikes = tuple(self._scale_box(box, scale) for box in spikes)
        ceiling = self._scale_box(ceiling_segments[0], scale) if ceiling_segments else None
        items = len(floors) + len(solids) + len(spikes) + (1 if ceiling else 0)
        confidence = min(1.0, items / 4.0) if items else 0.0
        return GeometryDetection(floors, solids, spikes, ceiling, confidence)

    def _horizontal_segments(
        self,
        mask: np.ndarray,
        *,
        lower_half: bool,
        minimum_width: int,
    ) -> tuple[ScreenBox, ...]:
        height, width = mask.shape
        start, end = (height // 2, height) if lower_half else (0, height // 2)
        counts = mask[start:end].sum(axis=1)
        candidates = np.where(counts >= max(minimum_width, width // 5))[0] + start
        if not len(candidates):
            return ()
        row = int(candidates[-1] if lower_half else candidates[0])
        runs: list[ScreenBox] = []
        line = mask[row]
        run_start: int | None = None
        enabled: object
        for x, enabled in enumerate(np.append(line, False)):
            if enabled and run_start is None:
                run_start = x
            if not enabled and run_start is not None:
                if x - run_start >= minimum_width:
                    runs.append(self._surface_box(mask, row, run_start, x, lower_half))
                run_start = None
        return tuple(runs)

    @staticmethod
    def _surface_box(
        mask: np.ndarray, anchor: int, left: int, right: int, lower_half: bool
    ) -> ScreenBox:
        # Follow the visible strip toward the playfield. A fixed-width erase
        # around the outer edge leaves thicker strips behind as phantom solids.
        step = -1 if lower_half else 1
        inner = anchor
        for offset in range(1, 8):
            row = anchor + step * offset
            if not 0 <= row < mask.shape[0]:
                break
            if int(np.count_nonzero(mask[row, left:right])) < (right - left) * 0.9:
                break
            inner = row
        top = min(anchor, inner)
        thickness = abs(inner - anchor) + 1
        return ScreenBox(float(left), float(top), float(right - left), float(thickness))

    @staticmethod
    def _erase_box(mask: np.ndarray, box: ScreenBox) -> None:
        left = max(0, int(box.x))
        right = min(mask.shape[1], ceil(box.right))
        top = max(0, int(box.y))
        bottom = min(mask.shape[0], ceil(box.bottom))
        mask[top:bottom, left:right] = False

    @staticmethod
    def _box_from_component(component: Component) -> ScreenBox:
        if not isinstance(component, Component):
            raise ValueError("invalid geometry component")
        return ScreenBox(
            float(component.x), float(component.y), float(component.width), float(component.height)
        )

    def _solid_boxes(
        self, mask: np.ndarray, component: Component, minimum_area: int
    ) -> tuple[ScreenBox, ...]:
        """Preserve clearance at visible steps that share a flat top or base."""
        fallback = (self._box_from_component(component),)
        if component.width < 8 or component.area == component.width * component.height:
            return fallback
        left, top = component.x, component.y
        shape = mask[top : top + component.height, left : left + component.width]
        flat_top = bool(shape[0].all())
        if not flat_top and not shape[-1].all():
            return fallback
        columns = shape.sum(axis=0)
        if int(columns.sum()) != component.area:
            return fallback
        ordered = shape if flat_top else shape[::-1]
        if not np.array_equal(ordered, np.arange(component.height)[:, None] < columns):
            return fallback
        edges = [0, *(int(edge) + 1 for edge in np.flatnonzero(np.diff(columns))), component.width]
        if not 3 <= len(edges) <= 7:
            return fallback
        steps = []
        previous_height: int | None = None
        for start, stop in zip(edges, edges[1:], strict=False):
            width, height = stop - start, int(columns[start])
            if width < 4 or width * height < minimum_area:
                return fallback
            if previous_height is not None and abs(height - previous_height) < 3:
                return fallback
            y = top if flat_top else top + component.height - height
            steps.append(ScreenBox(float(left + start), float(y), float(width), float(height)))
            previous_height = height
        return tuple(steps)

    @staticmethod
    def _scale_box(box: ScreenBox, scale: int) -> ScreenBox:
        return ScreenBox(
            box.x * scale,
            box.y * scale,
            box.width * scale,
            box.height * scale,
        )

    @staticmethod
    def _plausible_spike(component: Component, floors: tuple[ScreenBox, ...]) -> bool:
        if component.width < 4 or component.height < 4:
            return False
        aspect = component.width / component.height
        fill = component.area / (component.width * component.height)
        base_y = component.y + component.height
        supported = any(
            floor.x - component.width * 2 <= component.x <= floor.right + component.width * 2
            and abs(base_y - floor.y) <= max(10.0, component.height * 0.5)
            for floor in floors
        )
        return 0.4 <= aspect <= 2.5 and 0.2 <= fill <= 0.82 and supported

    def _spike_boxes(
        self,
        component: Component,
        floors: tuple[ScreenBox, ...],
    ) -> tuple[ScreenBox, ...]:
        """Return one to three floor-supported triangular hazard boxes.

        Adjacent Geometry Dash spikes often join into one red component at their
        bases. Treating that whole component as one overly-wide triangle loses a
        real grouped hazard. A grouped split is accepted only for a plausible
        two/three-spike aspect ratio, with the same floor support and fill checks
        as a single spike; decorative wide triangles remain rejected otherwise.
        """
        if self._plausible_spike(component, floors):
            return (self._box_from_component(component),)
        if component.height < 4:
            return ()
        aspect = component.width / component.height
        count = round(aspect)
        if count not in {2, 3} or abs(aspect - count) > 0.45:
            return ()
        fill = component.area / (component.width * component.height)
        base_y = component.y + component.height
        supported = any(
            floor.x - component.width * 2 <= component.x <= floor.right + component.width * 2
            and abs(base_y - floor.y) <= max(10.0, component.height * 0.5)
            for floor in floors
        )
        if not supported or not 0.2 <= fill <= 0.82:
            return ()
        width = component.width / count
        return tuple(
            ScreenBox(component.x + index * width, component.y, width, component.height)
            for index in range(count)
        )
