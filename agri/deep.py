"""Optional deep learning backends. Imports are lazy for CPU-only demo use."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from .labels import N_CLASSES, NAMES, IGNORE
from .data import read_pair

MEAN = np.array([.485,.456,.406], dtype=np.float32)
STD = np.array([.229,.224,.225], dtype=np.float32)

def tensor_image(rgb, size):
    import torch
    a = np.asarray(Image.fromarray(rgb).resize((size,size), Image.Resampling.BILINEAR)).astype(np.float32)/255
    a = (a - MEAN) / STD
    return torch.from_numpy(a.transpose(2,0,1).copy())

def train_segformer(train, val, out, epochs=10, size=512, batch=2,
                    checkpoint="nvidia/segformer-b0-finetuned-ade-512-512"):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from transformers import SegformerForSemanticSegmentation
    class Pairs(Dataset):
        def __init__(self, pairs): self.pairs = pairs
        def __len__(self): return len(self.pairs)
        def __getitem__(self, i):
            im, mask = read_pair(self.pairs[i])
            m = np.asarray(Image.fromarray(mask).resize((size,size), Image.Resampling.NEAREST)).copy()
            return tensor_image(im,size), torch.from_numpy(m.astype(np.int64))
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SegformerForSemanticSegmentation.from_pretrained(
        checkpoint, num_labels=N_CLASSES, id2label=dict(enumerate(NAMES)),
        label2id={n:i for i,n in enumerate(NAMES)}, ignore_mismatched_sizes=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-5, weight_decay=.01)
    loaders = [DataLoader(Pairs(p), batch_size=batch, shuffle=(i==0), num_workers=0)
               for i,p in enumerate([train,val])]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []
    for epoch in range(epochs):
        losses = []
        for phase, loader in enumerate(loaders):
            model.train(phase == 0)
            total, count = 0., 0
            for x,y in loader:
                x,y = x.to(device),y.to(device)
                with torch.set_grad_enabled(phase == 0):
                    logits = model(pixel_values=x).logits
                    logits = F.interpolate(logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
                    valid = (y != IGNORE).sum().item()
                    if not valid: continue
                    loss = F.cross_entropy(logits,y,ignore_index=IGNORE)
                    if phase == 0:
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                total += loss.item()*valid
                count += valid
            losses.append(total/count if count else float("inf"))
        history.append({"epoch":epoch+1,"train_loss":losses[0],"val_loss":losses[1]})
        print(history[-1], flush=True)
        if losses[1] < best:
            best = losses[1]
            model.save_pretrained(out)
            (out/"model.json").write_text(json.dumps({"type":"segformer","size":size}))
    (out/"history.json").write_text(json.dumps(history, indent=2))
    if best == float("inf"):
        raise ValueError("Validation has no mapped pixels")

class SegFormer:
    def __init__(self, path):
        import torch
        from transformers import SegformerForSemanticSegmentation
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SegformerForSemanticSegmentation.from_pretrained(path).to(self.device).eval()
        self.size = json.loads((Path(path)/"model.json").read_text())["size"]
    def predict(self, rgb):
        import torch
        import torch.nn.functional as F
        with torch.inference_mode():
            x = tensor_image(rgb,self.size).unsqueeze(0).to(self.device)
            logits = self.model(pixel_values=x).logits
            logits = F.interpolate(logits, size=rgb.shape[:2], mode="bilinear", align_corners=False)
            return logits.softmax(1)[0].permute(1,2,0).cpu().numpy()

class YoloSeg:
    def __init__(self, path):
        from ultralytics import YOLO
        self.model = YOLO(str(Path(path)/"best.pt"))
    def predict(self, rgb):
        import cv2
        # Ultralytics accepts BGR arrays.
        r = self.model.predict(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR), retina_masks=True, verbose=False)[0]
        h,w = rgb.shape[:2]
        probs = np.zeros((h,w,N_CLASSES), np.float32)
        probs[:,:,0] = 1
        if r.masks is None: return probs
        masks = r.masks.data.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        for m,c,s in sorted(zip(masks,classes,conf), key=lambda t:t[2]):
            if c >= N_CLASSES-1: continue
            region = cv2.resize(m,(w,h),interpolation=cv2.INTER_NEAREST) > .5
            probs[region] = 0
            probs[region,0] = 1-s
            probs[region,c+1] = s
        return probs

