from utils import process_video_segment


def main():
    from vision.process_frame import process_frame

    input_video_path = "data/yt_amateur_tennis.mp4"
    output_video_path = "output_videos/output_video_both_players.avi"

    process_video_segment(input_video_path, output_video_path, 0, 30, process_frame)


if __name__ == "__main__":
    main()
