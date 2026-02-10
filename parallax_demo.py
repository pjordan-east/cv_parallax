#!/usr/bin/env python3
"""3D parallax GUI demo driven by webcam head tracking (pygame version)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import pygame


@dataclass(frozen=True)
class AppConfig:
    # Window + background
    initial_width: int = 1400
    initial_height: int = 900
    min_width: int = 1000
    min_height: int = 700
    bg_margin_x: int = 180
    bg_margin_y: int = 140

    # Tracking/motion smoothing
    tracker_camera_index: int = 0
    tracker_smooth_alpha: float = 0.22
    tracker_movement_gain: float = 2.0
    tracker_deadzone: float = 0.03
    tracker_recenter_rate: float = 0.02
    smooth_factor_tracking: float = 0.14
    smooth_factor_fallback: float = 0.20

    # Depth/parallax tuning
    main_window_offset_factor: float = 0.36  # Top/main window movement amount.
    background_offset_factor: float = 0.35  # Background movement vs main window (opposite direction).
    secondary_window_offset_factor: float = 0.45  # Small windows movement vs main window.
    primary_shadow_motion_factor: float = 0.40  # Main shadow movement vs main window.
    secondary_shadow_motion_factor: float = 0.60  # Small shadows movement vs small windows.

    # Shadow geometry/blur
    primary_shadow_offset_x: int = 0
    primary_shadow_offset_y: int = 20
    secondary_shadow_offset_x: int = 0
    secondary_shadow_offset_y: int = 10
    small_shadow_blur_pad: int = 24
    primary_shadow_blur_pad: int = 32
    shadow_blur_downscale_factor: int = 6

    # Debug camera inset
    inset_width: int = 130
    inset_height: int = 95
    inset_margin: int = 18


class HeadTracker:
    """Tracks head position from webcam and exposes normalized coordinates."""

    def __init__(
        self,
        camera_index: int = 0,
        smooth_alpha: float = 0.22,
        movement_gain: float = 2.0,
        deadzone: float = 0.03,
        recenter_rate: float = 0.02,
    ) -> None:
        self.camera_index = camera_index
        self.smooth_alpha = smooth_alpha
        self.movement_gain = movement_gain
        self.deadzone = deadzone
        self.recenter_rate = recenter_rate

        self._lock = threading.Lock()
        self._target_x = 0.0
        self._target_y = 0.0

        self._camera_ready = False
        self._tracking_active = False
        self._status = "Initializing camera..."
        self._debug_frame: Optional[np.ndarray] = None

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._capture: Optional[cv2.VideoCapture] = None
        self._cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        self._last_face: Optional[Tuple[int, int, int, int]] = None
        self._baseline_x: Optional[float] = None
        self._baseline_y: Optional[float] = None
        self._no_face_frames = 0

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def get_position(self) -> Tuple[float, float]:
        with self._lock:
            return self._target_x, self._target_y

    def get_status(self) -> Tuple[bool, bool, str]:
        with self._lock:
            return self._camera_ready, self._tracking_active, self._status

    def get_debug_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._debug_frame is None:
                return None
            return self._debug_frame.copy()

    def _set_status(self, camera_ready: bool, tracking_active: bool, status: str) -> None:
        with self._lock:
            self._camera_ready = camera_ready
            self._tracking_active = tracking_active
            self._status = status

    def _set_debug_frame(self, frame_rgb: np.ndarray) -> None:
        with self._lock:
            self._debug_frame = frame_rgb

    def _open_camera(self) -> Optional[cv2.VideoCapture]:
        backends = []
        if hasattr(cv2, "CAP_AVFOUNDATION"):
            backends.append(("AVFoundation", cv2.CAP_AVFOUNDATION))
        backends.append(("Default", cv2.CAP_ANY))

        indices = [self.camera_index, 1, 2]
        tried = set()
        for index in indices:
            for backend_name, backend in backends:
                key = (index, backend)
                if key in tried:
                    continue
                tried.add(key)

                cap = cv2.VideoCapture(index, backend)
                if not cap.isOpened():
                    cap.release()
                    continue

                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

                ok = False
                for _ in range(20):
                    frame_ok, _ = cap.read()
                    if frame_ok:
                        ok = True
                        break
                    time.sleep(0.03)

                if ok:
                    self._set_status(True, False, f"Camera active (index={index}, backend={backend_name})")
                    return cap
                cap.release()

        self._set_status(
            False,
            False,
            "Camera not available. Check macOS Camera permission for Terminal/IDE.",
        )
        return None

    def _detect_face(self, gray_eq: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        frame_h, frame_w = gray_eq.shape

        # First pass: search near previous face for stability and sensitivity.
        if self._last_face is not None:
            lx, ly, lw, lh = self._last_face
            pad = int(max(lw, lh) * 0.65)
            rx0 = max(0, lx - pad)
            ry0 = max(0, ly - pad)
            rx1 = min(frame_w, lx + lw + pad)
            ry1 = min(frame_h, ly + lh + pad)

            roi = gray_eq[ry0:ry1, rx0:rx1]
            if roi.size > 0:
                faces_roi = self._cascade.detectMultiScale(
                    roi,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(55, 55),
                )
                if len(faces_roi) > 0:
                    x, y, w, h = max(faces_roi, key=lambda f: f[2] * f[3])
                    return rx0 + x, ry0 + y, w, h

        # Second pass: full-frame fallback.
        faces = self._cascade.detectMultiScale(
            gray_eq,
            scaleFactor=1.1,
            minNeighbors=6,
            minSize=(65, 65),
        )
        if len(faces) == 0:
            return None
        return max(faces, key=lambda f: f[2] * f[3])

    def _run(self) -> None:
        self._capture = self._open_camera()
        if self._capture is None:
            while self._running:
                time.sleep(0.5)
            return

        frame_failures = 0
        while self._running and self._capture and self._capture.isOpened():
            ok, frame = self._capture.read()
            if not ok:
                frame_failures += 1
                if frame_failures % 30 == 0:
                    self._set_status(True, False, "Camera stream unavailable. Trying to recover...")
                time.sleep(0.02)
                continue
            frame_failures = 0

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_eq = cv2.equalizeHist(gray)
            face = self._detect_face(gray_eq)
            frame_h, frame_w = gray_eq.shape

            debug_bgr = frame.copy()
            center_pt = (int(frame_w * 0.5), int(frame_h * 0.5))
            cv2.circle(debug_bgr, center_pt, 4, (100, 190, 255), -1)

            if face is None:
                self._no_face_frames += 1
                if self._no_face_frames > 6:
                    with self._lock:
                        self._target_x *= 0.93
                        self._target_y *= 0.93
                    self._set_status(True, False, "Camera active. Searching for face...")
                self._last_face = None
            else:
                self._no_face_frames = 0
                x, y, w, h = face
                self._last_face = face
                face_center_x = x + w * 0.5
                face_center_y = y + h * 0.5

                if self._baseline_x is None or self._baseline_y is None:
                    self._baseline_x = face_center_x
                    self._baseline_y = face_center_y
                else:
                    # Slow recentering prevents drift but keeps sensitivity to short movements.
                    self._baseline_x = (1.0 - self.recenter_rate) * self._baseline_x + self.recenter_rate * face_center_x
                    self._baseline_y = (1.0 - self.recenter_rate) * self._baseline_y + self.recenter_rate * face_center_y

                dx = face_center_x - self._baseline_x
                dy = face_center_y - self._baseline_y

                # Scale by a fraction of frame size to make subtle movements visible.
                norm_x = (dx / max(1.0, frame_w * 0.18)) * self.movement_gain
                norm_y = (dy / max(1.0, frame_h * 0.18)) * self.movement_gain

                if abs(norm_x) < self.deadzone:
                    norm_x = 0.0
                if abs(norm_y) < self.deadzone:
                    norm_y = 0.0

                norm_x = max(-1.0, min(1.0, norm_x))
                norm_y = max(-1.0, min(1.0, norm_y))

                with self._lock:
                    self._target_x += (norm_x - self._target_x) * self.smooth_alpha
                    self._target_y += (norm_y - self._target_y) * self.smooth_alpha

                self._set_status(True, True, "Face tracking active")

                cv2.rectangle(debug_bgr, (x, y), (x + w, y + h), (80, 225, 110), 2)
                cv2.circle(debug_bgr, (int(face_center_x), int(face_center_y)), 5, (80, 225, 110), -1)
                if self._baseline_x is not None and self._baseline_y is not None:
                    cv2.circle(debug_bgr, (int(self._baseline_x), int(self._baseline_y)), 5, (255, 210, 90), 2)

            cv2.putText(
                debug_bgr,
                "green=face  yellow=baseline  cyan=center",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )

            debug_rgb = cv2.cvtColor(debug_bgr, cv2.COLOR_BGR2RGB)
            self._set_debug_frame(debug_rgb)
            time.sleep(0.01)


def draw_rounded_rect(
    surface: pygame.Surface,
    color: Tuple[int, int, int] | Tuple[int, int, int, int],
    rect: pygame.Rect,
    radius: int,
    border: int = 0,
) -> None:
    pygame.draw.rect(surface, color, rect, width=border, border_radius=radius)


def blit_rounded_vertical_gradient(
    surface: pygame.Surface,
    rect: pygame.Rect,
    radius: int,
    top_color: Tuple[int, int, int],
    bottom_color: Tuple[int, int, int],
) -> None:
    grad = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
    for y in range(rect.height):
        t = y / max(1, rect.height - 1)
        r = int(top_color[0] + (bottom_color[0] - top_color[0]) * t)
        g = int(top_color[1] + (bottom_color[1] - top_color[1]) * t)
        b = int(top_color[2] + (bottom_color[2] - top_color[2]) * t)
        pygame.draw.line(grad, (r, g, b, 255), (0, y), (rect.width, y))

    mask = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
    draw_rounded_rect(mask, (255, 255, 255, 255), pygame.Rect(0, 0, rect.width, rect.height), radius)
    grad.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
    surface.blit(grad, rect.topleft)


@lru_cache(maxsize=24)
def build_blurred_shadow(
    width: int,
    height: int,
    corner_radius: int,
    alpha: int,
    blur_pad: int,
    downscale_factor: int,
) -> pygame.Surface:
    total_w = width + blur_pad * 2
    total_h = height + blur_pad * 2
    shadow = pygame.Surface((total_w, total_h), pygame.SRCALPHA)
    draw_rounded_rect(
        shadow,
        (0, 0, 0, alpha),
        pygame.Rect(blur_pad, blur_pad, width, height),
        corner_radius,
    )

    if downscale_factor > 1:
        small_w = max(1, total_w // downscale_factor)
        small_h = max(1, total_h // downscale_factor)
        shadow_small = pygame.transform.smoothscale(shadow, (small_w, small_h))
        shadow = pygame.transform.smoothscale(shadow_small, (total_w, total_h))

    return shadow


@lru_cache(maxsize=16)
def build_small_window_surface(
    width: int,
    height: int,
    corner_radius: int,
    title: str,
    accent_r: int,
    accent_g: int,
    accent_b: int,
) -> pygame.Surface:
    card = pygame.Surface((width, height), pygame.SRCALPHA)
    blit_rounded_vertical_gradient(
        card,
        pygame.Rect(0, 0, width, height),
        corner_radius,
        (97, 103, 116),
        (58, 64, 76),
    )
    draw_rounded_rect(card, (112, 118, 132), pygame.Rect(0, 0, width, height), corner_radius, border=2)
    draw_rounded_rect(card, (73, 80, 93), pygame.Rect(2, 2, width - 4, 34), max(10, corner_radius - 2))
    title_text = pygame.font.SysFont("Avenir Next", 17, bold=True).render(title, True, (236, 241, 248))
    card.blit(title_text, (14, 8))

    inner = pygame.Rect(14, 46, width - 28, height - 60)
    draw_rounded_rect(card, (34, 39, 49), inner, 12)
    draw_rounded_rect(card, (78, 84, 96), inner, 12, border=1)

    bar_w = inner.width - 24
    fills = [0.78, 0.56, 0.83] if height >= 180 else [0.72, 0.50]
    for i, fill in enumerate(fills):
        y = inner.y + 16 + i * 34
        if y + 16 > inner.bottom - 8:
            break
        pygame.draw.rect(card, (57, 62, 74), pygame.Rect(inner.x + 12, y, bar_w, 16), border_radius=8)
        pygame.draw.rect(
            card,
            (accent_r, accent_g, accent_b),
            pygame.Rect(inner.x + 12, y, int(bar_w * fill), 16),
            border_radius=8,
        )
    return card


@lru_cache(maxsize=8)
def build_main_window_surface(width: int, height: int) -> pygame.Surface:
    panel = pygame.Surface((width, height), pygame.SRCALPHA)
    blit_rounded_vertical_gradient(
        panel,
        pygame.Rect(0, 0, width, height),
        18,
        (82, 86, 95),
        (44, 48, 56),
    )
    draw_rounded_rect(panel, (98, 102, 112), pygame.Rect(0, 0, width, height), 18, border=2)

    title_h = 42
    draw_rounded_rect(panel, (64, 70, 82), pygame.Rect(2, 2, width - 4, title_h + 8), 16)

    font_title = pygame.font.SysFont("Avenir Next", 24, bold=True)
    font_label = pygame.font.SysFont("Avenir Next", 22, bold=True)
    font_body = pygame.font.SysFont("Avenir Next", 18)
    font_body_bold = pygame.font.SysFont("Avenir Next", 18, bold=True)

    title_text = font_title.render("TestWindow", True, (234, 238, 246))
    panel.blit(title_text, ((width - title_text.get_width()) // 2, 8))
    pygame.draw.circle(panel, (242, 110, 61), (width - 24, 21), 9)

    left_w = int(width * 0.54)
    draw_rounded_rect(panel, (10, 13, 20), pygame.Rect(14, title_h + 10, left_w - 18, height - title_h - 24), 14)
    draw_rounded_rect(
        panel,
        (28, 34, 48),
        pygame.Rect(14, title_h + 10, left_w - 18, height - title_h - 24),
        14,
        border=1,
    )

    right_x = left_w + 8
    draw_rounded_rect(panel, (9, 12, 20), pygame.Rect(right_x, title_h + 10, width - right_x - 14, height - title_h - 24), 14)
    draw_rounded_rect(
        panel,
        (28, 34, 48),
        pygame.Rect(right_x, title_h + 10, width - right_x - 14, height - title_h - 24),
        14,
        border=1,
    )

    panel.blit(font_label.render("Locations", True, (187, 198, 221)), (50, title_h + 26))

    search_rect = pygame.Rect(32, title_h + 62, left_w - 54, 32)
    draw_rounded_rect(panel, (27, 34, 48), search_rect, 12)
    panel.blit(font_body.render("Search", True, (139, 149, 171)), (44, title_h + 70))

    locations = ["Fastest location", "Nearest country", "Albania", "Algeria", "Andorra", "Argentina"]
    for idx, name in enumerate(locations):
        y = title_h + 124 + idx * 42
        row_rect = pygame.Rect(32, y, left_w - 54, 30)
        row_color = (18, 24, 35) if idx < 2 else (15, 20, 30)
        draw_rounded_rect(panel, row_color, row_rect, 8)
        text_color = (211, 219, 239) if idx < 2 else (167, 179, 202)
        text_surface = (font_body_bold if idx < 2 else font_body).render(name, True, text_color)
        panel.blit(text_surface, (44, y + 6))

    center_x = right_x + (width - right_x - 14) // 2
    center_y = title_h + 142
    pygame.draw.circle(panel, (42, 50, 68), (center_x, center_y), 88, width=2)
    pygame.draw.circle(panel, (27, 36, 52), (center_x, center_y), 68, width=2)
    panel.blit(font_body_bold.render("NOT CONNECTED", True, (159, 169, 191)), (right_x + 56, title_h + 224))

    quick_rect = pygame.Rect(right_x + 16, title_h + 268, width - right_x - 30, 36)
    draw_rounded_rect(panel, (64, 195, 223), quick_rect, 16)
    panel.blit(font_body_bold.render("Quick-connect", True, (10, 27, 38)), (right_x + 112, title_h + 276))
    return panel


def draw_floating_window(
    target: pygame.Surface,
    width: int,
    height: int,
    offset_x: float,
    offset_y: float,
    config: AppConfig,
) -> None:
    panel_w = min(780, int(width * 0.75))
    panel_h = min(490, int(height * 0.72))
    panel_base_x = (width - panel_w) * 0.5
    panel_base_y = (height - panel_h) * 0.5
    panel_x = int(panel_base_x + offset_x)
    panel_y = int(panel_base_y + offset_y)

    # Primary (big) shadow: farther from window to read as higher in z-depth.
    shadow_dx = config.primary_shadow_offset_x
    shadow_dy = config.primary_shadow_offset_y
    shadow_x = int(panel_base_x + offset_x * config.primary_shadow_motion_factor)
    shadow_y = int(panel_base_y + offset_y * config.primary_shadow_motion_factor)

    # Small windows share the same lower z-depth layer.
    second_w = int(panel_w * 0.36)
    second_h = int(second_w * 0.9)  # near-square top-right
    third_w = int(second_w * 1.05)
    third_h = int(second_h * 0.68)  # landscape beneath top-left corner
    fourth_w = int(second_w * 0.88)
    fourth_h = int(second_h * 0.64)  # small bottom-left window

    second_offset_x = offset_x * config.secondary_window_offset_factor
    second_offset_y = offset_y * config.secondary_window_offset_factor
    second_base_x = panel_base_x + panel_w - second_w * 0.28
    second_base_y = panel_base_y - second_h * 0.62
    second_x = int(second_base_x + second_offset_x)
    second_y = int(second_base_y + second_offset_y)
    third_base_x = panel_base_x - third_w * 0.59
    third_base_y = panel_base_y + panel_h * -0.20
    third_x = int(third_base_x + second_offset_x)
    third_y = int(third_base_y + second_offset_y)
    fourth_base_x = panel_base_x - fourth_w * 0.30
    fourth_base_y = panel_base_y + panel_h - fourth_h * -0.10
    fourth_x = int(fourth_base_x + second_offset_x)
    fourth_y = int(fourth_base_y + second_offset_y)

    # Secondary (small) shadow: closer to window, lower perceived depth.
    second_shadow_dx = config.secondary_shadow_offset_x
    second_shadow_dy = config.secondary_shadow_offset_y
    small_shadow_blur_pad = config.small_shadow_blur_pad
    second_shadow = build_blurred_shadow(
        second_w,
        second_h,
        corner_radius=20,
        alpha=56,
        blur_pad=small_shadow_blur_pad,
        downscale_factor=config.shadow_blur_downscale_factor,
    )
    second_shadow_x = int(second_base_x + second_offset_x * config.secondary_shadow_motion_factor)
    second_shadow_y = int(second_base_y + second_offset_y * config.secondary_shadow_motion_factor)
    target.blit(
        second_shadow,
        (
            second_shadow_x + second_shadow_dx - small_shadow_blur_pad,
            second_shadow_y + second_shadow_dy - small_shadow_blur_pad,
        ),
    )
    third_shadow = build_blurred_shadow(
        third_w,
        third_h,
        corner_radius=18,
        alpha=56,
        blur_pad=small_shadow_blur_pad,
        downscale_factor=config.shadow_blur_downscale_factor,
    )
    third_shadow_x = int(third_base_x + second_offset_x * config.secondary_shadow_motion_factor)
    third_shadow_y = int(third_base_y + second_offset_y * config.secondary_shadow_motion_factor)
    target.blit(
        third_shadow,
        (
            third_shadow_x + second_shadow_dx - small_shadow_blur_pad,
            third_shadow_y + second_shadow_dy - small_shadow_blur_pad,
        ),
    )
    fourth_shadow = build_blurred_shadow(
        fourth_w,
        fourth_h,
        corner_radius=16,
        alpha=56,
        blur_pad=small_shadow_blur_pad,
        downscale_factor=config.shadow_blur_downscale_factor,
    )
    fourth_shadow_x = int(fourth_base_x + second_offset_x * config.secondary_shadow_motion_factor)
    fourth_shadow_y = int(fourth_base_y + second_offset_y * config.secondary_shadow_motion_factor)
    target.blit(
        fourth_shadow,
        (
            fourth_shadow_x + second_shadow_dx - small_shadow_blur_pad,
            fourth_shadow_y + second_shadow_dy - small_shadow_blur_pad,
        ),
    )

    primary_shadow_blur_pad = config.primary_shadow_blur_pad
    shadow_surface = build_blurred_shadow(
        panel_w,
        panel_h,
        corner_radius=24,
        alpha=62,
        blur_pad=primary_shadow_blur_pad,
        downscale_factor=config.shadow_blur_downscale_factor,
    )
    shadow_surface_pos = (
        shadow_x + shadow_dx - primary_shadow_blur_pad,
        shadow_y + shadow_dy - primary_shadow_blur_pad,
    )

    panel = build_main_window_surface(panel_w, panel_h)

    second = build_small_window_surface(second_w, second_h, 16, "Stats", 120, 205, 224)
    third = build_small_window_surface(third_w, third_h, 14, "Audio", 171, 226, 141)
    fourth = build_small_window_surface(fourth_w, fourth_h, 14, "Clock", 133, 201, 255)

    # Draw all small windows first so primary window sits on top in z-order.
    target.blit(second, (second_x, second_y))
    target.blit(third, (third_x, third_y))
    target.blit(fourth, (fourth_x, fourth_y))
    target.blit(shadow_surface, shadow_surface_pos)
    target.blit(panel, (panel_x, panel_y))


def draw_debug_camera_inset(screen: pygame.Surface, frame_rgb: Optional[np.ndarray], config: AppConfig) -> None:
    inset_w, inset_h = config.inset_width, config.inset_height
    margin = config.inset_margin
    inset_x = screen.get_width() - inset_w - margin
    inset_y = screen.get_height() - inset_h - margin

    panel_rect = pygame.Rect(inset_x - 8, inset_y - 8, inset_w + 16, inset_h + 16)
    pygame.draw.rect(screen, (8, 11, 18, 210), panel_rect, border_radius=12)
    pygame.draw.rect(screen, (58, 69, 95), panel_rect, width=1, border_radius=12)

    if frame_rgb is None:
        return

    frame_rgb = np.ascontiguousarray(frame_rgb)
    frame_h, frame_w = frame_rgb.shape[:2]
    frame_surface = pygame.image.frombuffer(frame_rgb.tobytes(), (frame_w, frame_h), "RGB")
    frame_surface = pygame.transform.smoothscale(frame_surface, (inset_w, inset_h))
    screen.blit(frame_surface, (inset_x, inset_y))


def main() -> None:
    config = AppConfig()
    project_root = Path(__file__).resolve().parent
    background_candidates = [
        project_root / "assets" / "background.png",
        project_root / "assets" / "background-grey.jpg",
        project_root / "assets" / "background.png",
    ]
    background_path = next((p for p in background_candidates if p.exists()), None)
    if background_path is None:
        raise FileNotFoundError("Missing background image in assets/")

    pygame.init()
    pygame.font.init()
    pygame.display.set_caption("Head-Tracked 3D Parallax Demo")

    width, height = config.initial_width, config.initial_height
    screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)
    clock = pygame.time.Clock()

    background_original = pygame.image.load(str(background_path)).convert()
    bg_margin_x = config.bg_margin_x
    bg_margin_y = config.bg_margin_y

    def build_background_surface(win_w: int, win_h: int) -> pygame.Surface:
        target_w = win_w + bg_margin_x * 2
        target_h = win_h + bg_margin_y * 2
        return pygame.transform.smoothscale(background_original, (target_w, target_h))

    background_scaled = build_background_surface(width, height)

    tracker = HeadTracker(
        camera_index=config.tracker_camera_index,
        smooth_alpha=config.tracker_smooth_alpha,
        movement_gain=config.tracker_movement_gain,
        deadzone=config.tracker_deadzone,
        recenter_rate=config.tracker_recenter_rate,
    )
    tracker.start()
    info_font = pygame.font.SysFont("Menlo", 16)
    hint_font = pygame.font.SysFont("Avenir Next", 16)
    smoothed_head_x = 0.0
    smoothed_head_y = 0.0
    try:
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    width, height = max(config.min_width, event.w), max(config.min_height, event.h)
                    screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)
                    background_scaled = build_background_surface(width, height)

            camera_ready, tracking_active, status_text = tracker.get_status()
            if camera_ready:
                target_head_x, target_head_y = tracker.get_position()
            else:
                mouse_x, mouse_y = pygame.mouse.get_pos()
                target_head_x = (((mouse_x / max(width, 1)) - 0.5) * 2.0) * 0.45
                target_head_y = (((mouse_y / max(height, 1)) - 0.5) * 2.0) * 0.45

            smooth_factor = config.smooth_factor_tracking if tracking_active else config.smooth_factor_fallback
            smoothed_head_x += (target_head_x - smoothed_head_x) * smooth_factor
            smoothed_head_y += (target_head_y - smoothed_head_y) * smooth_factor

            max_main_x = bg_margin_x * config.main_window_offset_factor
            max_main_y = bg_margin_y * config.main_window_offset_factor

            panel_x_shift = smoothed_head_x * max_main_x
            panel_y_shift = -smoothed_head_y * max_main_y

            # Background moves opposite to the main window, with independent magnitude.
            bg_offset_x = -panel_x_shift * config.background_offset_factor
            bg_offset_y = -panel_y_shift * config.background_offset_factor
            bg_x = int((width - background_scaled.get_width()) * 0.5 + bg_offset_x)
            bg_y = int((height - background_scaled.get_height()) * 0.5 + bg_offset_y)

            screen.fill((5, 8, 15))
            screen.blit(background_scaled, (bg_x, bg_y))

            draw_floating_window(
                screen,
                width,
                height,
                panel_x_shift,
                panel_y_shift,
                config,
            )

            mode = "HEAD TRACKING" if tracking_active else ("CAMERA READY" if camera_ready else "MOUSE FALLBACK")
            info_text = info_font.render(f"{mode} | x={smoothed_head_x:+.2f} y={smoothed_head_y:+.2f}", True, (230, 236, 255))
            status_overlay = info_font.render(status_text, True, (170, 183, 208))
            hint_text = hint_font.render("Move your head and watch the bottom-right tracker", True, (200, 212, 232))
            screen.blit(info_text, (20, 16))
            screen.blit(status_overlay, (20, 38))
            screen.blit(hint_text, (20, 62))

            draw_debug_camera_inset(screen, tracker.get_debug_frame(), config)

            pygame.display.flip()
            clock.tick(60)
    finally:
        tracker.stop()
        pygame.quit()


if __name__ == "__main__":
    main()
