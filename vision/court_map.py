import cv2
import numpy as np


class CourtMap:
    SINGLES_WIDTH = 8.23
    DOUBLES_WIDTH = 10.97
    ALLEY_WIDTH = (DOUBLES_WIDTH - SINGLES_WIDTH) / 2
    COURT_LENGTH = 23.77
    SERVICE_DISTANCE = 6.40
    PIXELS_PER_METER = 10
    PADDING = 25

    def __init__(self, image_points):
        """Calibrate from the near-left, near-right, far-right, and far-left singles corners."""
        court_points = np.array(
            [
                (0.0, 0.0),
                (self.SINGLES_WIDTH, 0.0),
                (self.SINGLES_WIDTH, self.COURT_LENGTH),
                (0.0, self.COURT_LENGTH),
            ],
            dtype=np.float32,
        )
        self.image_to_court = cv2.getPerspectiveTransform(
            np.asarray(image_points, dtype=np.float32), court_points
        )
        self._court_image = self._draw_court()

    def project_pixel(self, x, y):
        """Return court coordinates in metres from the near-left singles corner."""
        image_point = np.array([[(x, y)]], dtype=np.float32)
        return cv2.perspectiveTransform(image_point, self.image_to_court)[0, 0]

    def _map_pixel(self, court_x, court_y):
        return (
            round(self.PADDING + (court_x + self.ALLEY_WIDTH) * self.PIXELS_PER_METER),
            round(self.PADDING + (self.COURT_LENGTH - court_y) * self.PIXELS_PER_METER),
        )

    def _draw_court(self):
        width = round(self.DOUBLES_WIDTH * self.PIXELS_PER_METER) + 2 * self.PADDING + 1
        height = round(self.COURT_LENGTH * self.PIXELS_PER_METER) + 2 * self.PADDING + 1
        court = np.full((height, width, 3), (55, 85, 55), dtype=np.uint8)
        line_color = (230, 230, 230)
        left = -self.ALLEY_WIDTH
        right = left + self.DOUBLES_WIDTH
        net_y = self.COURT_LENGTH / 2
        near_service_y = net_y - self.SERVICE_DISTANCE
        far_service_y = net_y + self.SERVICE_DISTANCE

        cv2.rectangle(
            court, self._map_pixel(left, self.COURT_LENGTH),
            self._map_pixel(right, 0), line_color, 1,
        )
        cv2.rectangle(
            court, self._map_pixel(0, self.COURT_LENGTH),
            self._map_pixel(self.SINGLES_WIDTH, 0), line_color, 1,
        )
        cv2.line(court, self._map_pixel(left, net_y), self._map_pixel(right, net_y), line_color, 1)
        for y in (near_service_y, far_service_y):
            cv2.line(court, self._map_pixel(0, y), self._map_pixel(self.SINGLES_WIDTH, y), line_color, 1)
        center_x = self.SINGLES_WIDTH / 2
        cv2.line(
            court, self._map_pixel(center_x, near_service_y),
            self._map_pixel(center_x, far_service_y), line_color, 1,
        )
        return court

    def draw_inset(self, frame, detections, margin=16):
        """Draw an upper-right court inset using full-frame player boxes."""
        height, width = self._court_image.shape[:2]
        left_edge = frame.shape[1] - width - margin
        if left_edge < 0 or margin + height > frame.shape[0]:
            return frame

        minimap = self._court_image.copy()
        for label, (left, _, right, bottom) in detections.items():
            court_x, court_y = self.project_pixel((left + right) / 2, bottom)
            if not np.isfinite([court_x, court_y]).all():
                continue
            x, y = self._map_pixel(court_x, court_y)
            if 0 <= x < width and 0 <= y < height:
                color = (0, 200, 255) if label.startswith("Near") else (255, 170, 70)
                cv2.circle(minimap, (x, y), 5, color, -1, cv2.LINE_AA)

        frame[margin:margin + height, left_edge:left_edge + width] = minimap
        return frame
