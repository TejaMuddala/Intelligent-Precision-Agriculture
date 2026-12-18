"""Convert semantic connected components into YOLO instance polygons."""
from pathlib import Path
import json
import shutil
import cv2
from .data import read_pair
from .classical import components
from .labels import NAMES

def export_yolo(splits, out):
    out = Path(out).resolve()
    for split,pairs in splits.items():
        idir, ldir = out/"images"/split, out/"labels"/split
        idir.mkdir(parents=True,exist_ok=True)
        ldir.mkdir(parents=True,exist_ok=True)
        for image,mask in pairs:
            rgb, labels = read_pair((image,mask))
            h,w = labels.shape
            lines = []
            for c,(x,y,bw,bh),region in components(labels,min_area=24):
                contours,_ = cv2.findContours(region.astype("uint8"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                contour = max(contours,key=cv2.contourArea)
                contour = cv2.approxPolyDP(contour,1.0,True).reshape(-1,2)
                if len(contour) < 3: continue
                coords = [f"{(px+x)/w:.6f} {(py+y)/h:.6f}" for px,py in contour]
                lines.append(f"{c-1} " + " ".join(coords))
            shutil.copy2(image,idir/image.name)
            (ldir/(image.stem+".txt")).write_text("\n".join(lines),encoding="utf-8")
    config = {"path":str(out),"train":"images/train","val":"images/val",
              "test":"images/test","names":NAMES[1:]}
    # JSON is valid YAML.
    (out/"dataset.yaml").write_text(json.dumps(config,indent=2),encoding="utf-8")
    return out/"dataset.yaml"

def train_yolo(dataset, out, epochs=50, size=640, batch=4):
    from ultralytics import YOLO
    out = Path(out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    model = YOLO("yolo11n-seg.pt")
    model.train(data=str(Path(dataset).resolve()), epochs=epochs, imgsz=size, batch=batch,
                project=str(out/"runs"), name="train", exist_ok=True)
    shutil.copy2(Path(model.trainer.best),out/"best.pt")
    (out/"model.json").write_text(json.dumps({"type":"yolo-seg"}))

