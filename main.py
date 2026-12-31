from trackers import PlayerTracker
from utils import process_video_segment
from utils import create_court_map

import cv2
import numpy as np

def main():
    input2_video_path = "data/input_video.mp4"
    intput_fpov_path = "data/firstpersonpov.mp4"
    input_video_path = "data/yt_amateur_tennis.mp4"
    output_video_path = "output_videos/output_video_both_players.avi"

    # Dividng among court lines
    near_tracker = PlayerTracker(model_path="yolo26n.pt")
    far_tracker = PlayerTracker(model_path="yolo26n.pt")

    # Pixel coordinates for the fixed camera in this clip.
    far_x1, far_y1, far_x2, far_y2 = 600, 300, 1400, 500 # Top left, bottom right

    near_y1 = 380
    net_left_x, net_left_y = 600, 500
    net_right_x, net_right_y = 1350, 480
    net_slope = (net_right_y - net_left_y) / (net_right_x - net_left_x)


    image_points = np.array([
        [350,819],
        [1601,823],
        [1108,413],
        [811,423]
    ], dtype=np.float32)

    # Same corners on a singles court, in meters. Origin is far left.
    court_points = np.array([
        [0.0, 0.0],
        [8.23, 0.0],
        [8.23, 23.77],
        [0.0, 23.77],
    ], dtype=np.float32)

    image_to_court = cv2.getPerspectiveTransform(image_points, court_points)

    # Example: estimate a player's foot position from their bounding box.
    left, top, right, bottom = 1400, 550, 1540, 800
    foot_pixel = np.array([[[(left + right) / 2, bottom]]], dtype=np.float32)

    x_m, y_m = cv2.perspectiveTransform(foot_pixel, image_to_court)[0, 0]
    print(f"Player position: x={x_m:.2f} m, y={y_m:.2f} m")

    court_width = 8.23
    court_length = 23.77
    net_y = court_length / 2
    pixels_per_meter = 10
    padding = 25 # Padding outside lines

    # Mapping a x,y to the court point
    def map_point(x, y):
        return (
            round(padding + x * pixels_per_meter),
            round(padding + y * pixels_per_meter),
        )

    map_width = round(court_width * pixels_per_meter) + 2 * padding + 1
    map_height = round(court_length * pixels_per_meter) + 2 * padding + 1
    court_map = np.full((map_height, map_width, 3), (55, 85, 55), dtype=np.uint8)
    line_color = (230, 230, 230)

    cv2.rectangle(court_map, map_point(0,0), map_point(court_width, court_length), line_color, 1)
    cv2.line(court_map, map_point(0, net_y), map_point(court_width, net_y), line_color, 1)

    for service_y in (net_y - 6.40, net_y + 6.40):
        cv2.line(
            court_map, map_point(0, service_y), map_point(court_width, service_y),
            line_color, 1,
        )

    cv2.line(
        court_map,
        map_point(court_width / 2, net_y - 6.40),
        map_point(court_width / 2, net_y + 6.40),
        line_color, 1,
    )


    def process_frame(frame):
        near_court = frame[near_y1:, :]
        far_court = frame[far_y1:far_y2, far_x1:far_x2]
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
        crop_and_net_lines = [
            (far_x1, far_y1, far_x2, far_y1),
            (far_x2, far_y1, far_x2, far_y2),
            (far_x2, far_y2, far_x1, far_y2),
            (far_x1, far_y2, far_x1, far_y1),
            (net_left_x, net_left_y, net_right_x, net_right_y),
        ]
        #return near_tracker.draw_frame_crop([annotated_frame], crop_and_net_lines)[0]
        #
        #
        #

        minimap = court_map.copy()

        for label, (left, _, right, bottom) in detections.items():
            foot_pixel = np.array([[[(left + right) / 2, bottom]]], dtype=np.float32)
            court_x, court_y = cv2.perspectiveTransform(foot_pixel, image_to_court)[0, 0]

            if not np.isfinite([court_x, court_y]).all():
                continue

            x, y = map_point(court_x, court_y)
            if 0 <= x < map_width and 0 <= y < map_height:
                color = (0, 200, 255) if label.startswith("Near") else (255, 170, 70)
                cv2.circle(minimap, (x, y), 5, color, -1, cv2.LINE_AA)

        # Place the inset in the upper-right corner of your full-size frame.
        margin = 16
        left = annotated_frame.shape[1] - map_width - margin
        annotated_frame[margin:margin + map_height, left:left + map_width] = minimap

        return annotated_frame

        return annotated_frame

    def process_whole_frame(
        frame,
    ):
        # process one frame at a time to avoid memory issues. (could change to chunked frames)
        player_detections = near_tracker.detect_frame(frame)
        return near_tracker.draw_bboxes([frame], [player_detections])[0]

    process_video_segment(input_video_path, output_video_path, 0, 30, process_frame)


if __name__ == "__main__":
    main()
