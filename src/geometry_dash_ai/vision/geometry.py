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
        spike_boxes = (
            box
            for item in components(red, minimum_area)
            for box in self._spike_boxes(red, item, floors)
        )
        spikes = tuple(islice(spike_boxes, MAX_COMPONENTS))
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
        clipped: list[ScreenBox] = []
        line = mask[row]
        run_start: int | None = None
        enabled: object
        for x, enabled in enumerate(np.append(line, False)):
            if enabled and run_start is None:
                run_start = x
            if not enabled and run_start is not None:
                if x - run_start >= minimum_width:
                    runs.append(self._surface_box(mask, row, run_start, x, lower_half))
                elif (
                    lower_half
                    and (run_start == 0 or x == width)
                    and x - run_start >= max(3, ceil(minimum_width / 3))
                ):
                    clipped.append(self._surface_box(mask, row, run_start, x, lower_half))
                run_start = None
        # A clipped far bank can be narrower than the ordinary floor threshold.
        # Only extend an already identified floor band at the viewport edges.
        confirmed = tuple(runs)
        runs.extend(
            fragment
            for fragment in clipped
            if fragment.width >= 2 * fragment.height
            and any(abs(fragment.y - floor.y) <= 1 for floor in confirmed)
        )
        if clipped:
            runs.sort(key=lambda box: box.x)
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
        mask: np.ndarray,
        component: Component,
        floors: tuple[ScreenBox, ...],
    ) -> tuple[ScreenBox, ...]:
        """Recover distinct peaks when adjacent spikes touch at their bases."""
        if component.width < 4 or component.height < 4:
            return ()
        x, y = component.x, component.y
        region = mask[y : y + component.height, x : x + component.width]
        # Exclude other components enclosed by the bounding rectangle. Every
        # column of the connected component itself has at least one red pixel.
        if int(np.count_nonzero(region)) == component.area:
            # Existing visual fixtures also contain downward-facing spikes.
            # Read the silhouette from the wider row in either orientation.
            inverted = int(np.count_nonzero(region[0])) > int(np.count_nonzero(region[-1]))
            ordered = region[::-1] if inverted else region
            silhouette = component.height - np.argmax(ordered, axis=0)
            upper = silhouette >= max(4, ceil(component.height / 3))
            edges = np.flatnonzero(np.diff(np.concatenate(([False], upper, [False]))))
            if len(edges) in (4, 6):
                cores = [
                    (int(start), int(end))
                    for start, end in zip(edges[::2], edges[1::2], strict=True)
                ]
                if any(end - start < 2 for start, end in cores):
                    return ()
                return self._split_spikes(region, silhouette, cores, component, floors, inverted)
            if len(edges) > 2 or int(np.count_nonzero(silhouette >= 0.75 * component.height)) > (
                0.60 * component.width
            ):
                return ()
        if self._plausible_spike(component, floors):
            return (self._box_from_component(component),)
        return ()

    def _split_spikes(
        self,
        region: np.ndarray,
        silhouette: np.ndarray,
        cores: list[tuple[int, int]],
        component: Component,
        floors: tuple[ScreenBox, ...],
        inverted: bool,
    ) -> tuple[ScreenBox, ...]:
        valleys: list[int] = []
        for (left, left_end), (right, right_end) in zip(cores, cores[1:], strict=False):
            valley_height = int(silhouette[left_end:right].min())
            smaller_peak = min(silhouette[left:left_end].max(), silhouette[right:right_end].max())
            if 2 * valley_height > smaller_peak:
                return ()
            valleys.append((left_end + right + 1) // 2)
        boundaries = [0, *valleys, component.width]
        bottom = component.y + component.height
        boxes: list[ScreenBox] = []
        for start, end in zip(boundaries, boundaries[1:], strict=False):
            profile = silhouette[start:end]
            peak = int(profile.max())
            width = end - start
            fill = int(np.count_nonzero(region[:, start:end]))
            y = component.y if inverted else bottom - peak
            segment = Component(component.x + start, y, width, peak, fill)
            if (
                self._plausible_spike(segment, floors)
                and int(np.count_nonzero(profile >= 0.75 * peak)) <= 0.60 * width
            ):
                boxes.append(self._box_from_component(segment))
        return tuple(boxes)
