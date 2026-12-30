from trackers import PlayerTracker
from utils import process_video, process_video_segment


def main():
    # read input video
    input_video_path = "data/input_video.mp4"
    input_vido_long_path = "data/yt_amateur_tennis.mp4"  # Seconds 1-5 test detection, since player is farthest away and detection struggles there. Second verification test:  seconds 23-28ish
    output_video_path = "output_videos/output_video_cropped2.avi"

    player_tracker = PlayerTracker(model_path="yolo26n.pt")

    def process_frame_cropped(
        frame,
    ):
        x1 = 600 # Top left
        y1 = 300

        y2 = 500 # bottom right
        x2 = 1400
        far_court = frame[y1:y2, x1:x2] # Cropped frame
        detections = player_tracker.detect_frame(far_court) # run detection on only the cropped segment. detect_frame returns bounding box coordinates for detection with track_id key

        full_frame_detections = {
            track_id: [left + x1, top + y1, right + x1, bottom + y1] # Reproject bouinding boxes to correct position in full frame video
            for track_id, (left, top, right, bottom) in detections.items()
        }

        return player_tracker.draw_bboxes([frame], [full_frame_detections])[0]

        # process one frame at a time to avoid memory issues. (could change to chunked frames)
       # player_detections = player_tracker.detect_frame(frame)
        #return player_tracker.draw_bboxes([frame], [player_detections])[0]

    def process_frame(
        frame,
    ):
        # process one frame at a time to avoid memory issues. (could change to chunked frames)
        player_detections = player_tracker.detect_frame(frame)
        return player_tracker.draw_bboxes([frame], [player_detections])[0]

    # process_video(input_vido_long_path, output_video_path, process_frame)

    # Process seconds 0 to 5 (where observed detection error due to distance happens)
    process_video_segment(input_vido_long_path, output_video_path, 0, 20, process_frame_cropped)


if __name__ == "__main__":
    main()
