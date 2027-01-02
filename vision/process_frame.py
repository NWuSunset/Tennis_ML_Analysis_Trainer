"""Main vision script that takes in a frame (perhaps change to chunked frames eventually) and annotates with needed info using CV2"""

import cv2

from trackers import PlayerTracker
from vision.court_map import CourtMap

# Dividng tracking among court lines
near_tracker = PlayerTracker(model_path="yolo26n.pt")
far_tracker = PlayerTracker(model_path="yolo26n.pt")

# Pixel coordinates for the fixed camera in the testing clip.
# Eventually division will be calculated from by auto generated court points
far_x1, far_y1, far_x2, far_y2 = 600, 300, 1400, 500  # Top left, bottom right

near_y1 = 380
net_left_x, net_left_y = 600, 500
net_right_x, net_right_y = 1350, 480
net_slope = (net_right_y - net_left_y) / (net_right_x - net_left_x)

# Using manually found pixel points for now:
# Singles corners for this camera: near left, near right, far right, far left.
court_map = CourtMap([(350, 819), (1601, 823), (1108, 413), (811, 423)])

# Define line points: (x1, y1, x2, y2) to draw bounds
crop_and_net_lines = [
    (far_x1, far_y1, far_x2, far_y1),
    (far_x2, far_y1, far_x2, far_y2),
    (far_x2, far_y2, far_x1, far_y2),
    (far_x1, far_y2, far_x1, far_y1),
    (net_left_x, net_left_y, net_right_x, net_right_y),
]


def process_frame(frame: cv2.typing.MatLike, display_crop_bounds: bool = False):
    near_court = frame[near_y1:, :]  # frame[row, col] -> crop verically
    far_court = frame[far_y1:far_y2, far_x1:far_x2]  # -> Crop bounding box
    detections = {}

    for side, tracked_boxes, x_offset, y_offset in (
        ("Near", near_tracker.detect_frame(near_court), 0, near_y1),
        ("Far", far_tracker.detect_frame(far_court), far_x1, far_y1),
    ):
        for track_id, (left, top, right, bottom) in tracked_boxes.items():
            foot_x = (left + right) / 2 + x_offset
            foot_y = bottom + y_offset
            net_y = net_left_y + net_slope * (foot_x - net_left_x)

            foot_is_on_near_side = foot_y >= net_y
            if foot_is_on_near_side == (side == "Near"):
                detections[f"{side} {track_id}"] = [
                    left + x_offset,
                    top + y_offset,
                    right + x_offset,
                    foot_y,
                ]

    annotated_frame = near_tracker.draw_bboxes([frame], [detections])[0]
    if display_crop_bounds:
        annotated_frame = near_tracker.draw_frame_crop([annotated_frame], crop_and_net_lines)[0]
    return court_map.draw_inset(annotated_frame, detections)
