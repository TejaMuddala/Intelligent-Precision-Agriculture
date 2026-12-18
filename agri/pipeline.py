"""Inference, coverage and reporting shared by the CLI and dashboard."""
from pathlib import Path
import json
import html
import cv2
import joblib
import numpy as np
from PIL import Image
from .labels import N_CLASSES, NAMES, KINDS
from .classical import pixel_probs, refine_probs

PALETTE = np.array([(0,0,0)] + [
    ((37*i+60)%190+45, (83*i+40)%190+45, (131*i+20)%190+45)
    for i in range(1,N_CLASSES)], dtype=np.uint8)

class Predictor:
    def __init__(self, path, refiner=None):
        path = Path(path)
        kind = json.loads((path/"model.json").read_text())["type"]
        self.kind = kind
        if kind == "pixel-rf":
            self.model = joblib.load(path/"pixel.joblib")
        elif kind == "segformer":
            from .deep import SegFormer
            self.model = SegFormer(path)
        elif kind == "yolo-seg":
            from .deep import YoloSeg
            self.model = YoloSeg(path)
        else:
            raise ValueError(f"Unknown model type: {kind}")
        self.refiner = joblib.load(refiner) if refiner else None
        if self.refiner is not None:
            self.refiner["model"].set_params(n_jobs=1)

    def predict(self, rgb, max_side=768):
        h,w = rgb.shape[:2]
        scale = min(1., max_side/max(h,w))
        small = cv2.resize(rgb, (max(1,round(w*scale)),max(1,round(h*scale))),
                           interpolation=cv2.INTER_AREA) if scale < 1 else rgb
        p = pixel_probs(self.model,small) if self.kind == "pixel-rf" else self.model.predict(small)
        if self.refiner is not None:
            p = refine_probs(small,p,self.refiner)
        return small, p

def summarize(probs, threshold=.65):
    mask = probs.argmax(axis=2).astype(np.uint8)
    confidence = probs.max(axis=2)
    low = confidence < threshold
    counts = np.bincount(mask.ravel(), minlength=N_CLASSES)
    total = int(mask.size)
    weed = int(sum(counts[i] for i,k in enumerate(KINDS) if k == "weed"))
    crop = int(sum(counts[i] for i,k in enumerate(KINDS) if k == "crop"))
    rows = [{"class":NAMES[i],"kind":KINDS[i],"pixels":int(n),
             "coverage_pct":round(100*int(n)/total,3)} for i,n in enumerate(counts) if n and i]
    return {"image_pixels":total, "weed_coverage_pct":round(100*weed/total,3),
            "crop_coverage_pct":round(100*crop/total,3),
            "low_confidence_pct":round(100*float(low.mean()),3),
            "mean_confidence":round(float(confidence.mean()),4),
            "confidence_threshold":threshold, "alert":bool(low.mean() >= .05),
            "classes":rows}

def overlay(rgb, probs, threshold=.65):
    mask = probs.argmax(2)
    alpha = ((mask != 0) & (probs.max(2) >= threshold)).astype(np.float32)[...,None] * .55
    return np.clip(rgb*(1-alpha) + PALETTE[mask]*alpha,0,255).astype(np.uint8)

def report_html(summary, filename):
    rows = "".join("<tr><td>{}</td><td>{}</td><td>{:.3f}%</td></tr>".format(
        html.escape(r["class"]), html.escape(r["kind"]), r["coverage_pct"]) for r in summary["classes"])
    return f"""<!doctype html><html><meta charset="utf-8"><title>Field inspection</title>
<style>body{{font:16px system-ui;max-width:850px;margin:40px auto;color:#20352b}}td,th{{padding:8px 18px;text-align:left;border-bottom:1px solid #ddd}}</style>
<h1>Field inspection report</h1><p>Image: {html.escape(filename)}</p>
<p>Weed coverage: {summary['weed_coverage_pct']:.3f}% of image pixels</p>
<p>Crop coverage: {summary['crop_coverage_pct']:.3f}%</p>
<p>Low-confidence pixels: {summary['low_confidence_pct']:.3f}% (threshold {summary['confidence_threshold']})</p>
<p>Mean model confidence: {summary['mean_confidence']}</p>
<p>Predictions are estimates. Review uncertain areas in the field.</p>
<table><tr><th>Class</th><th>Type</th><th>Image coverage</th></tr>{rows}</table></html>"""

def inspect_image(predictor, rgb, threshold=.65):
    small,p = predictor.predict(rgb)
    return overlay(small,p,threshold), summarize(p,threshold)

def evaluate(predictor, pairs, brightness_scale=1.0):
    from .data import read_pair
    from .labels import IGNORE
    matrix = np.zeros((N_CLASSES,N_CLASSES), dtype=np.int64)
    bins = {"dark": [0,0], "mid": [0,0], "bright": [0,0]}
    calibration = np.zeros((10,3), dtype=np.float64)
    coverage_errors = []
    alerts = []
    for pair in pairs:
        rgb, gt = read_pair(pair)
        adjusted = np.clip(rgb.astype(np.float32)*brightness_scale,0,255).astype(np.uint8)
        _, p = predictor.predict(adjusted)
        pred = p.argmax(2)
        gt = cv2.resize(gt,(pred.shape[1],pred.shape[0]),interpolation=cv2.INTER_NEAREST)
        valid = gt != IGNORE
        if valid.any():
            conf = p.max(2)[valid]
            correct = (pred[valid] == gt[valid])
            bucket = np.minimum((conf*10).astype(int),9)
            for j in range(10):
                selected = bucket == j
                calibration[j] += [selected.sum(),conf[selected].sum(),correct[selected].sum()]
            weed_ids = np.array([i for i,k in enumerate(KINDS) if k == "weed"])
            true_weed = np.isin(gt[valid],weed_ids).mean()
            pred_weed = np.isin(pred[valid],weed_ids).mean()
            coverage_errors.append(100*abs(float(true_weed-pred_weed)))
            alerts.append({"alert":bool((conf < .65).mean() >= .05),
                           "pixel_error":float(1-correct.mean())})
        matrix += np.bincount(N_CLASSES*gt[valid].astype(int)+pred[valid],
                              minlength=N_CLASSES**2).reshape(N_CLASSES,N_CLASSES)
        brightness = float(rgb.mean())
        key = "dark" if brightness < 80 else "bright" if brightness > 150 else "mid"
        bins[key][0] += int((pred[valid] == gt[valid]).sum())
        bins[key][1] += int(valid.sum())
    union = matrix.sum(0)+matrix.sum(1)-matrix.diagonal()
    iou = np.divide(matrix.diagonal(),union,out=np.full(N_CLASSES,np.nan),where=union>0)
    ece = sum(abs(row[1]-row[2]) for row in calibration) / max(1,calibration[:,0].sum())
    return {"pixel_accuracy":float(matrix.trace()/max(1,matrix.sum())),
            "brightness_scale":brightness_scale, "expected_calibration_error":float(ece),
            "weed_coverage_mae_percentage_points":float(np.mean(coverage_errors)) if coverage_errors else None,
            "image_alerts":alerts,
            "mean_iou":float(np.nanmean(iou)) if np.isfinite(iou).any() else None,
            "per_class_iou":{n:float(v) if np.isfinite(v) else None for n,v in zip(NAMES,iou)},
            "brightness_pixel_accuracy":{k:{"accuracy":a/b if b else None,"pixels":b} for k,(a,b) in bins.items()},
            "confusion_matrix":matrix.tolist()}

