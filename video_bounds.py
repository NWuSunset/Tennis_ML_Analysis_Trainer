# %%
import cv2
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# %%
cap = cv2.VideoCapture("data/yt_amateur_tennis.mp4")  # From notebooks/
try:
    ok, frame = cap.read()
finally:
    cap.release()

if not ok:
    raise RuntimeError("Could not read the video frame")

# %%
fig, ax = plt.subplots(figsize=(15, 8))
ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
ax.xaxis.set_major_locator(MultipleLocator(100))
ax.yaxis.set_major_locator(MultipleLocator(100))
# %%
ax.grid(color="white", alpha=0.5)
fig.savefig("far_court_grid.png", dpi=150)
