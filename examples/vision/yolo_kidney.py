from pathlib import Path
from ultralytics import YOLO
from ultralytics.engine.results import Results

model = YOLO("kidney_best.pt")
predictions = model.predict(Path(__file__).with_name("kidney.jpg"), conf=0.25)

for prediction in predictions:
    if not isinstance(prediction, Results) or prediction.boxes is None:
        continue

    for box in prediction.boxes:
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())
        print(f"{model.names[class_id]}：信心度 {confidence:.2f}")