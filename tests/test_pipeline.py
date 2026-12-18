import numpy as np
import pytest
from agri.labels import remap, N_CLASSES, IGNORE, KINDS
from agri.data import make_demo, discover, split_pairs
from agri.classical import features, train_pixel, train_refiner
from agri.pipeline import Predictor, summarize, evaluate, report_html

def test_mapping():
    a = remap(np.array([[0,1,6,7,94,79,255,23]],dtype=np.uint8))
    assert a.tolist() == [[0,1,1,2,3,14,IGNORE,IGNORE]]
    assert len(KINDS) == N_CLASSES

def test_group_split(tmp_path):
    make_demo(tmp_path,groups=6,per_group=1)
    s = split_pairs(discover(tmp_path))
    groups = [{p[0].stem.rsplit("-",1)[0] for p in s[k]} for k in ("train","val","test")]
    assert all(groups)
    assert not (groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
    assert features(np.zeros((8,8,3),np.uint8)).shape == (8,8,10)

def test_end_to_end(tmp_path):
    from PIL import Image
    root = make_demo(tmp_path/"data",groups=6,per_group=1)
    s = split_pairs(discover(root))
    train_pixel(s["train"],tmp_path/"model",per_class=40)
    train_refiner(s["train"],tmp_path/"ref.joblib")
    pred = Predictor(tmp_path/"model",tmp_path/"ref.joblib")
    rgb = np.asarray(Image.open(s["test"][0][0]))
    _,p = pred.predict(rgb)
    assert p.shape == (*rgb.shape[:2],N_CLASSES)
    assert np.allclose(p.sum(2),1,atol=1e-4)
    result = summarize(p)
    assert 0 <= result["weed_coverage_pct"] <= 100
    assert "&lt;test&gt;" in report_html(result,"<test>")
    metrics = evaluate(pred,s["test"])
    assert 0 <= metrics["mean_iou"] <= 1

def test_xgb_refiner(tmp_path):
    make_demo(tmp_path/"data",groups=4,per_group=1)
    s = split_pairs(discover(tmp_path/"data"))
    train_refiner(s["train"],tmp_path/"xgb.joblib",algorithm="xgb")
    assert (tmp_path/"xgb.joblib").is_file()

def test_yolo_export(tmp_path):
    from agri.yolo_tools import export_yolo
    root = make_demo(tmp_path/"data",groups=4,per_group=1)
    s = split_pairs(discover(root))
    config = export_yolo(s,tmp_path/"yolo")
    assert config.is_file()
    labels = list((tmp_path/"yolo"/"labels"/"train").glob("*.txt"))
    assert labels and any(p.read_text().strip() for p in labels)

