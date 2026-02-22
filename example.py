# NOTE: This code does not run. You must provide your own
# image pathes for this to run.

from distyolo import DistYOLO
from distyolo.results import ResultsDistribution

model = DistYOLO("yolo11s.pt")

preds: ResultsDistribution = model.predict(source="img src")

detection = preds[0]

label = detection.cls()     # Class label
t_id = detection.id()       # Tracking ID

# Extract the bounding box distribution and support
dist = detection.distribution()
stride = detection.stride()
