"""Frame-by-frame video inspection with an H.264 browser-compatible output."""
import cv2
import imageio.v2 as imageio
from .pipeline import overlay, summarize

def inspect_video(predictor, source, destination, threshold=.65, stride=1):
    if stride < 1: raise ValueError("stride must be at least 1")
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened(): raise ValueError("Cannot open video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    writer = None
    records = []
    frame = 0
    try:
        while True:
            ok,bgr = cap.read()
            if not ok: break
            if frame % stride == 0:
                rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                small,p = predictor.predict(rgb)
                marked = overlay(small,p,threshold)
                if writer is None:
                    writer = imageio.get_writer(str(destination), fps=max(1,fps/stride),
                                                codec="libx264", macro_block_size=2)
                # H.264 requires even dimensions.
                h,w = marked.shape[:2]
                if h%2 or w%2:
                    marked = cv2.copyMakeBorder(marked,0,h%2,0,w%2,cv2.BORDER_REPLICATE)
                writer.append_data(marked)
                records.append({"frame":frame,"time_s":round(frame/fps,3), **summarize(p,threshold)})
            frame += 1
    finally:
        cap.release()
        if writer is not None: writer.close()
    if not records: raise ValueError("Video contained no readable frames")
    return {"frames_processed":len(records),"source_fps":fps,"stride":stride,
            "mean_frame_weed_coverage_pct":sum(r["weed_coverage_pct"] for r in records)/len(records),
            "frames":records}

