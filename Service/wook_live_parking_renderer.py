"""Wook 실시간 주차분석 결과 영상 오버레이 렌더러.

원본 주차 프레임 위에 등록된 주차면 경계·번호와 실제 관측 차량 박스·추적 ID·주차 상태·
실제 매칭 번호판(한글 폰트)·모델 탐지 score·OCR 투표 일치율만 간결하게 그린다.
추가 통계판·매칭표나 근거 없는 확률/정확도 문구는 그리지 않는다.
"""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from Service.wook_live_parking_models import LiveParkingResolvedSeat, OverlayTrackSnapshot

# BGR 색상 팔레트
_COLOR_SEAT_EMPTY = (70, 195, 90)
_COLOR_SEAT_OCCUPIED = (60, 155, 245)
_COLOR_SEAT_WRONG = (55, 65, 235)

_COLOR_CAR_NOT_PARKED = (235, 175, 45)
_COLOR_CAR_PARKED = (50, 200, 80)
_COLOR_CAR_WRONG = (50, 60, 235)

_KOREAN_FONT_CANDIDATES: tuple[str, ...] = (
    r"C:\Windows\Fonts\malgunbd.ttf",
    r"C:\Windows\Fonts\malgun.ttf",
    r"C:\Windows\Fonts\gulim.ttc",
    r"C:\Windows\Fonts\batang.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/truetype/unfonts-core/UnDotumBold.ttf",
    "/usr/share/fonts/truetype/unfonts-core/UnDotum.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
)

_STATUS_TEXT = {
    "NOT_PARKED": "미주차",
    "PARKED": "주차",
    "WRONG_PARKING": "위반주차",
}


def find_korean_font_path() -> str | None:
    """실행 환경에서 한글 번호판 렌더링이 가능한 TrueType/OpenType 폰트를 찾는다."""
    override = os.getenv("WOOK_LIVE_PARKING_FONT_PATH")
    if override and override.strip() and Path(override.strip()).is_file():
        return override.strip()
    for candidate in _KOREAN_FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    return None


@lru_cache(maxsize=32)
def _load_font(font_path: str | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    safe_size = max(10, int(size))
    if font_path:
        try:
            return ImageFont.truetype(font_path, safe_size)
        except OSError:
            pass
    return ImageFont.load_default()


@lru_cache(maxsize=512)
def _render_pill_bitmap(
    text: str,
    font_path: str | None,
    font_size: int,
    bg_bgr: tuple[int, int, int],
    fg_bgr: tuple[int, int, int],
    bg_alpha: int,
    pad_x: int,
    pad_y: int,
) -> tuple[np.ndarray, np.ndarray]:
    """한글 포함 텍스트 라벨을 RGBA로 한 번 렌더링해 (BGR 배열, float32 알파 마스크)로 캐시한다."""
    font = _load_font(font_path, font_size)
    probe = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
    draw = ImageDraw.Draw(probe)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    text_w = max(1, int(right - left))
    text_h = max(1, int(bottom - top))
    w = text_w + pad_x * 2
    h = text_h + pad_y * 2

    img = Image.new("RGBA", (w, h), (bg_bgr[2], bg_bgr[1], bg_bgr[0], bg_alpha))
    draw = ImageDraw.Draw(img)
    draw.text(
        (pad_x - left, pad_y - top),
        text,
        font=font,
        fill=(fg_bgr[2], fg_bgr[1], fg_bgr[0], 255),
    )
    rgba = np.asarray(img, dtype=np.uint8)
    bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
    alpha = (rgba[:, :, 3:4].astype(np.float32)) / 255.0
    return bgr, alpha


def _stamp_pill(canvas: np.ndarray, pill_bgr: np.ndarray, pill_alpha: np.ndarray, x: int, y: int) -> None:
    """캐시된 라벨 비트맵을 프레임 경계 내에만 반투명 합성한다."""
    frame_h, frame_w = canvas.shape[:2]
    ph, pw = pill_bgr.shape[:2]
    if frame_w <= 0 or frame_h <= 0 or pw <= 0 or ph <= 0:
        return
    x1 = max(0, min(frame_w - pw, x)) if pw < frame_w else 0
    y1 = max(0, min(frame_h - ph, y)) if ph < frame_h else 0
    x2 = min(frame_w, x1 + pw)
    y2 = min(frame_h, y1 + ph)
    cw, ch = x2 - x1, y2 - y1
    if cw <= 0 or ch <= 0:
        return

    roi = canvas[y1:y2, x1:x2]
    src = pill_bgr[:ch, :cw]
    alpha = pill_alpha[:ch, :cw]
    blended = src.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
    canvas[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)


def format_primary_vehicle_label(track: OverlayTrackSnapshot) -> str:
    """차량 기본 라벨: 추적 ID + 주차 상태(+확정 seat_no) + 실제 차량 탐지 score."""
    status_label = _STATUS_TEXT.get(track.parking_status, track.parking_status)
    if track.parking_status in {"PARKED", "WRONG_PARKING"} and track.seat_nos:
        status_part = f"{status_label} {','.join(track.seat_nos)}"
    else:
        status_part = status_label

    parts = [track.analysis_vehicle_id, status_part]
    if track.vehicle_detection is not None:
        parts.append(f"det {track.vehicle_detection:.2f}")
    return " | ".join(parts)


def format_matched_plate_label(track: OverlayTrackSnapshot) -> str | None:
    """실제 매칭된 번호판이 있을 때만 보조 라벨을 만든다 (추적 ID는 기본 라벨에 유지)."""
    if not track.matched_plate:
        return None
    parts = [track.matched_plate]
    if track.plate_detection is not None:
        parts.append(f"p-det {track.plate_detection:.2f}")
    if track.ocr_vote_agreement is not None:
        parts.append(f"vote {track.ocr_vote_agreement:.2f}")
    return " · ".join(parts)


class LiveParkingFrameRenderer:
    """원본 주차 프레임에 실제 주차면과 관측 차량 오버레이를 그리는 렌더러."""

    def __init__(self, *, font_path: str | None = None) -> None:
        self.font_path = font_path if font_path is not None else find_korean_font_path()

    def render_frame(
        self,
        bgr: np.ndarray,
        seats: list[LiveParkingResolvedSeat],
        tracks: list[OverlayTrackSnapshot],
    ) -> np.ndarray:
        canvas = bgr.copy()
        height, width = canvas.shape[:2]
        scale = max(0.65, min(1.5, max(width, height) / 1280.0))
        seat_thick = max(1, int(round(1.5 * scale)))
        car_thick = max(2, int(round(2.0 * scale)))
        seat_font_size = max(11, int(round(13 * scale)))
        primary_font_size = max(12, int(round(15 * scale)))
        secondary_font_size = max(11, int(round(13 * scale)))

        # 확정된 주차/위반 상태를 주차면 테두리 색상에만 은은하게 반영한다.
        parked_seats: set[int] = set()
        wrong_seats: set[int] = set()
        for tr in tracks:
            if tr.parking_status == "WRONG_PARKING":
                wrong_seats.update(tr.seat_ids)
            elif tr.parking_status == "PARKED":
                parked_seats.update(tr.seat_ids)

        # 1) 등록된 주차면 경계와 면 번호
        for seat in seats:
            pts = np.rint(seat.polygon_px).astype(np.int32)
            if seat.seat_id in wrong_seats:
                seat_color = _COLOR_SEAT_WRONG
            elif seat.seat_id in parked_seats:
                seat_color = _COLOR_SEAT_OCCUPIED
            else:
                seat_color = _COLOR_SEAT_EMPTY
            cv2.polylines(canvas, [pts], True, seat_color, seat_thick, lineType=cv2.LINE_AA)

            sx, sy = int(round(seat.box_px[0])) + 3, int(round(seat.box_px[1])) + 3
            pill_bgr, pill_alpha = _render_pill_bitmap(
                seat.seat_no,
                self.font_path,
                seat_font_size,
                (22, 26, 32),
                seat_color,
                165,
                4,
                2,
            )
            _stamp_pill(canvas, pill_bgr, pill_alpha, sx, sy)

        # 2) 실제 관측 차량 박스 및 간결 라벨 (차량을 과도하게 가리지 않게 박스 상단에 배치)
        for tr in tracks:
            x1 = max(0, min(width - 1, int(round(tr.box_px[0]))))
            y1 = max(0, min(height - 1, int(round(tr.box_px[1]))))
            x2 = max(x1 + 1, min(width - 1, int(round(tr.box_px[2]))))
            y2 = max(y1 + 1, min(height - 1, int(round(tr.box_px[3]))))

            if tr.parking_status == "WRONG_PARKING":
                box_color = _COLOR_CAR_WRONG
            elif tr.parking_status == "PARKED":
                box_color = _COLOR_CAR_PARKED
            else:
                box_color = _COLOR_CAR_NOT_PARKED

            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, car_thick, lineType=cv2.LINE_AA)

            primary_text = format_primary_vehicle_label(tr)
            primary_bgr, primary_alpha = _render_pill_bitmap(
                primary_text,
                self.font_path,
                primary_font_size,
                box_color,
                (255, 255, 255),
                215,
                6,
                3,
            )
            secondary_text = format_matched_plate_label(tr)
            secondary_pair = (
                _render_pill_bitmap(
                    secondary_text,
                    self.font_path,
                    secondary_font_size,
                    (20, 24, 30),
                    (255, 255, 255),
                    205,
                    6,
                    2,
                )
                if secondary_text
                else None
            )

            total_label_h = primary_bgr.shape[0] + (secondary_pair[0].shape[0] + 2 if secondary_pair else 0)
            if y1 >= total_label_h + 4:
                cur_y = y1 - total_label_h - 2
            else:
                cur_y = y1 + 3

            _stamp_pill(canvas, primary_bgr, primary_alpha, x1, cur_y)
            if secondary_pair is not None:
                sec_bgr, sec_alpha = secondary_pair
                _stamp_pill(canvas, sec_bgr, sec_alpha, x1, cur_y + primary_bgr.shape[0] + 2)

        return canvas
