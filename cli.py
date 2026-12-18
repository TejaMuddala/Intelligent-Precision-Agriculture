"""Command-line entry point. Run python cli.py --help."""
import argparse
import json
from pathlib import Path
from PIL import Image
import numpy as np
from agri.data import discover, split_pairs, make_demo, write_split
from agri.classical import train_pixel, train_refiner
from agri.pipeline import Predictor, inspect_image, evaluate, report_html

def splits(args):
    return split_pairs(discover(args.data), seed=args.seed, manifest=args.manifest)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("demo-data")
    d.add_argument("--out",default="data/demo")
    def data_args(s):
        s.add_argument("--data",required=True)
        s.add_argument("--seed",type=int,default=42)
        s.add_argument("--manifest",help="CSV with stem,group columns")
    t = sub.add_parser("train-pixel"); data_args(t)
    t.add_argument("--out",required=True)
    t.add_argument("--per-class",type=int,default=350)
    t = sub.add_parser("train-refiner"); data_args(t)
    t.add_argument("--out",required=True)
    t.add_argument("--algorithm",choices=["rf","xgb"],default="rf")
    t = sub.add_parser("train-segformer"); data_args(t)
    t.add_argument("--out",required=True)
    t.add_argument("--epochs",type=int,default=10)
    t.add_argument("--size",type=int,default=512)
    t.add_argument("--batch",type=int,default=2)
    t.add_argument("--checkpoint",default="nvidia/segformer-b0-finetuned-ade-512-512")
    t = sub.add_parser("export-yolo"); data_args(t)
    t.add_argument("--out",required=True)
    t = sub.add_parser("train-yolo")
    t.add_argument("--dataset",required=True)
    t.add_argument("--out",required=True)
    t.add_argument("--epochs",type=int,default=50)
    t.add_argument("--size",type=int,default=640)
    t.add_argument("--batch",type=int,default=4)
    t = sub.add_parser("split"); data_args(t)
    t.add_argument("--out",default="split.json")
    t = sub.add_parser("evaluate"); data_args(t)
    t.add_argument("--split",choices=["val","test"],default="test")
    t.add_argument("--brightness-scale",type=float,default=1.0)
    t.add_argument("--out",default="metrics.json")
    for name in ["image","video"]:
        t = sub.add_parser(name)
        t.add_argument("--input",required=True)
        t.add_argument("--out",required=True,help="output directory")
        t.add_argument("--threshold",type=float,default=.65)
        if name == "video": t.add_argument("--stride",type=int,default=1)
    for name in ["evaluate","image","video"]:
        sub.choices[name].add_argument("--model",required=True)
        sub.choices[name].add_argument("--refiner")
    a = p.parse_args()
    if a.command == "demo-data":
        make_demo(a.out)
    elif a.command == "split":
        write_split(a.out,splits(a))
    elif a.command == "train-pixel":
        train_pixel(splits(a)["train"],a.out,a.per_class,a.seed)
    elif a.command == "train-refiner":
        Path(a.out).parent.mkdir(parents=True,exist_ok=True)
        train_refiner(splits(a)["train"],a.out,a.algorithm,a.seed)
    elif a.command == "train-segformer":
        from agri.deep import train_segformer
        s = splits(a)
        train_segformer(s["train"],s["val"],a.out,a.epochs,a.size,a.batch,a.checkpoint)
    elif a.command == "export-yolo":
        from agri.yolo_tools import export_yolo
        print(export_yolo(splits(a),a.out))
    elif a.command == "train-yolo":
        from agri.yolo_tools import train_yolo
        train_yolo(a.dataset,a.out,a.epochs,a.size,a.batch)
    elif a.command == "evaluate":
        if a.brightness_scale <= 0: p.error("brightness scale must be positive")
        result = evaluate(Predictor(a.model,a.refiner),splits(a)[a.split],a.brightness_scale)
        Path(a.out).parent.mkdir(parents=True,exist_ok=True)
        Path(a.out).write_text(json.dumps(result,indent=2),encoding="utf-8")
        print("mIoU:",result["mean_iou"],"accuracy:",result["pixel_accuracy"])
    else:
        if not 0 <= a.threshold <= 1: p.error("threshold must be between 0 and 1")
        out = Path(a.out)
        out.mkdir(parents=True,exist_ok=True)
        predictor = Predictor(a.model,a.refiner)
        if a.command == "image":
            rgb = np.asarray(Image.open(a.input).convert("RGB"))
            from agri.pipeline import overlay, summarize
            small,probs = predictor.predict(rgb)
            marked,result = overlay(small,probs,a.threshold), summarize(probs,a.threshold)
            Image.fromarray(marked).save(out/"overlay.png")
            Image.fromarray(probs.argmax(2).astype(np.uint8)).save(out/"class_ids.png")
            (out/"report.html").write_text(report_html(result,Path(a.input).name),encoding="utf-8")
        else:
            from agri.video import inspect_video
            result = inspect_video(predictor,a.input,out/"inspection.mp4",a.threshold,a.stride)
        (out/"report.json").write_text(json.dumps(result,indent=2),encoding="utf-8")

if __name__ == "__main__":
    main()

