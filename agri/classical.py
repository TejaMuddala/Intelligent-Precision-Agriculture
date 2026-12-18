"""Pixel Random Forest segmentation and optional component classifiers."""
from pathlib import Path
import json
import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from .labels import N_CLASSES, IGNORE
from .data import read_pair

def features(rgb):
    rgb = np.ascontiguousarray(rgb)
    f = rgb.astype(np.float32) / 255
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32) / np.array([179,255,255], np.float32)
    r,g,b = cv2.split(f)
    exg = 2*g-r-b
    gray = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(gray, (5,5), 0)
    grad = cv2.Laplacian(gray, cv2.CV_32F)
    local = cv2.GaussianBlur(exg, (9,9), 0)
    return np.dstack([f, hsv, exg, smooth, grad, local]).astype(np.float32)

def train_pixel(pairs, out, per_class=350, seed=42):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for pair in pairs:
        im, mask = read_pair(pair)
        feat = features(im).reshape(-1, 10)
        y = mask.ravel()
        for c in np.unique(y):
            if c == IGNORE:
                continue
            idx = np.flatnonzero(y == c)
            idx = rng.choice(idx, min(per_class, len(idx)), replace=False)
            xs.append(feat[idx])
            ys.append(y[idx])
    if not xs:
        raise ValueError("No mapped training labels")
    model = RandomForestClassifier(n_estimators=80, max_depth=18, min_samples_leaf=3,
                                   class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    model.fit(np.concatenate(xs), np.concatenate(ys))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "pixel.joblib", compress=3)
    (out / "model.json").write_text(json.dumps({"type":"pixel-rf","classes":model.classes_.tolist()}, indent=2))
    return model

def pixel_probs(model, rgb):
    h,w = rgb.shape[:2]
    x = features(rgb).reshape(-1, 10)
    out = np.zeros((h*w, N_CLASSES), np.float32)
    for start in range(0, len(x), 100000):
        p = model.predict_proba(x[start:start+100000])
        out[start:start+len(p), model.classes_.astype(int)] = p
    return out.reshape(h,w,N_CLASSES)

def components(mask, min_area=24):
    for c in np.unique(mask):
        if c == 0 or c == IGNORE:
            continue
        n, labels, stats, _ = cv2.connectedComponentsWithStats((mask == c).astype(np.uint8), connectivity=8)
        for i in range(1,n):
            x,y,w,h,area = stats[i]
            if area >= min_area:
                yield int(c), (int(x),int(y),int(w),int(h)), labels[y:y+h,x:x+w] == i

def object_features(rgb, box, region):
    x,y,w,h = box
    crop = rgb[y:y+h,x:x+w]
    pixels = crop[region].astype(np.float32) / 255
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)[region].astype(np.float32) / [179,255,255]
    contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    return np.asarray([np.log1p(region.sum()), w/max(h,1), region.mean(),
                       perimeter / max(np.sqrt(region.sum()),1),
                       *pixels.mean(axis=0), *pixels.std(axis=0),
                       *hsv.mean(axis=0), *hsv.std(axis=0)], dtype=np.float32)

def train_refiner(pairs, out, algorithm="rf", seed=42):
    xs, ys = [], []
    for pair in pairs:
        im, mask = read_pair(pair)
        for c, box, region in components(mask):
            xs.append(object_features(im, box, region))
            ys.append(c)
    if not xs or len(set(ys)) < 2:
        raise ValueError("Refiner needs at least two foreground classes")
    x, y = np.asarray(xs), np.asarray(ys)
    if algorithm == "xgb":
        from xgboost import XGBClassifier
        classes, encoded = np.unique(y, return_inverse=True)
        estimator = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=.08,
                                  tree_method="hist", n_jobs=4, random_state=seed)
        estimator.fit(x, encoded)
    else:
        estimator = RandomForestClassifier(n_estimators=150, class_weight="balanced",
                                           n_jobs=-1, random_state=seed)
        estimator.fit(x,y)
        classes = estimator.classes_
    joblib.dump({"model":estimator, "classes":classes}, out, compress=3)

def refine_probs(rgb, probs, bundle, weight=.35):
    """Blend component-level class evidence with pixel probabilities."""
    result = probs.copy()
    mask = probs.argmax(axis=2).astype(np.uint8)
    for _, box, region in components(mask):
        x,y,w,h = box
        feat = object_features(rgb, box, region)[None,:]
        p = bundle["model"].predict_proba(feat)[0]
        q = np.zeros(N_CLASSES, np.float32)
        q[bundle["classes"].astype(int)] = p
        tile = result[y:y+h,x:x+w]
        tile[region] = (1-weight)*tile[region] + weight*q
    return result

