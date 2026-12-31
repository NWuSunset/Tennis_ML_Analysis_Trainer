import argparse
from pathlib import Path

import cv2
import torch
from torch import nn

from utils import process_video_segment


MODEL_WIDTH = 640
MODEL_HEIGHT = 360


class CourtKeypointModel(nn.Module):
    """TrackNet-style court network from yastrebksv/TennisCourtDetector."""

    def __init__(self):
        super().__init__()
        channels = (3, 64, 64, 128, 128, 256, 256, 256, 512, 512, 512,
                    256, 256, 256, 128, 128, 64, 64, 15)
        for index, (in_channels, out_channels) in enumerate(zip(channels, channels[1:]), 1):
            block = nn.Module()
            block.block = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.BatchNorm2d(out_channels),
            )
            self.add_module(f"conv{index}", block)
        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, image):
        for index in range(1, 19):
            if index in (3, 5, 8):
                image = self.pool(image)
            if index in (11, 14, 16):
                image = self.upsample(image)
            image = getattr(self, f"conv{index}").block(image)
        return image


def main():
    parser = argparse.ArgumentParser(description="Draw pretrained tennis court keypoints on a video segment.")
    parser.add_argument("--video", type=Path, default=Path("data/yt_amateur_tennis.mp4"))
    parser.add_argument("--weights", type=Path, default=Path("models/model_tennis_court_det.pt"))
    parser.add_argument("--output", type=Path, default=Path("output_videos/court_keypoints.avi"))
    parser.add_argument("--start", type=float, default=0, help="Start time in seconds.")
    parser.add_argument("--end", type=float, default=5, help="End time in seconds.")
    parser.add_argument("--trust-legacy-weights", action="store_true",
                        help="Allow legacy PyTorch loading for a checkpoint from a source you trust.")
    args = parser.parse_args()
    if not 0 <= args.start < args.end:
        parser.error("Pass an end time greater than the nonnegative start time.")
    if args.video.resolve() == args.output.resolve():
        parser.error("Choose an output path different from the input video.")
    if not args.video.is_file() or not args.weights.is_file():
        parser.error("Both the input video and the model weights must exist.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CourtKeypointModel()
    model.load_state_dict(torch.load(
        args.weights, map_location="cpu", weights_only=not args.trust_legacy_weights
    ))
    model.to(device).eval()

    @torch.inference_mode()
    def annotate_frame(frame):
        height, width = frame.shape[:2]
        image = cv2.resize(frame, (MODEL_WIDTH, MODEL_HEIGHT))
        tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(device=device, dtype=torch.float32) / 255.0

        # Channels 0 through 13 are court landmarks. Channel 14 is the extra training point.
        heatmaps = model(tensor)[0, :14].flatten(start_dim=1)
        scores, peak_positions = heatmaps.max(dim=1)
        for index, (score, position) in enumerate(zip(scores.sigmoid().tolist(), peak_positions.tolist())):
            if score < 0.67:
                continue
            y, x = divmod(position, MODEL_WIDTH)
            point = (int(x * width / MODEL_WIDTH), int(y * height / MODEL_HEIGHT))
            cv2.circle(frame, point, 5, (0, 255, 255), -1)
            cv2.putText(frame, str(index), (point[0] + 7, point[1] - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        return frame

    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Running court keypoint detection on {device}.", flush=True)
    process_video_segment(str(args.video), str(args.output), args.start, args.end, annotate_frame)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
