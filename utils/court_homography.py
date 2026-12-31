import cv2
import numpy as np

def create_court_map():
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

    return court_map
