"""Run the original YOLOv5x6 screen on final PCS stimuli, retaining every detection."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2
import numpy as np
import torch
import torchvision

WEIGHT_SHA = "257c991b216d625427dc4d9c7c76d6c6d93cf3732797538da34bdc02f97bfef0"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def detect(yolo, scenes, archive, out):
    yolo = yolo.resolve()
    weights = yolo / "yolov5x6.pt"
    if sha(weights) != WEIGHT_SHA:
        raise ValueError("Expected original PCS checkpoint")
    sys.path.insert(0, str(yolo))
    from models.experimental import attempt_load
    from utils.augmentations import letterbox
    from utils.general import non_max_suppression, scale_boxes

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # The historical loader expects the complete pickled model. Only use
    # the verified local checkpoint above; never download arbitrary weights.
    import os

    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    model = (
        attempt_load(str(weights), device=device, inplace=True, fuse=True)
        .float()
        .eval()
    )
    names = model.names
    stride = int(model.stride.max())
    with ZipFile(archive) as z:

        def table(name):
            return list(
                csv.DictReader(
                    io.StringIO(
                        z.read("image_characteristics/" + name + ".csv").decode(
                            "utf-8-sig"
                        )
                    )
                )
            )

        manifest = table("map_manifest")
        sizes = {
            r["scene"]: (int(r["image_width"]), int(r["image_height"]))
            for r in table("target_present_roi")
        }
    assert len(manifest) == len(sizes) == 189 and set(sizes) == {
        r["scene"] for r in manifest
    }
    boxes, counts = [], []
    for record in manifest:
        scene = record["scene"]
        source = scenes / scene
        assert source.name == scene and sha(source) == record["source_sha256"], scene
        im = cv2.imread(str(source))
        h, w = im.shape[:2]
        dw, dh = sizes[scene]
        assert (dw, dh) == (1024, 768)
        rgb = letterbox(im, (832, 832), stride=stride, auto=True)[0][:, :, ::-1]
        x = (
            torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
            .to(device)
            .float()[None]
            / 255
        )
        with torch.inference_mode():
            pred = model(x, augment=True)[0]
            det = non_max_suppression(pred, 0.25, 0.45, max_det=1000)[0]
            det[:, :4] = scale_boxes(x.shape[2:], det[:, :4], im.shape).round()
        for j, (left, top, right, bottom, conf, label) in enumerate(
            det.cpu().tolist(), 1
        ):
            assert (
                0 <= left < right <= w and 0 <= top < bottom <= h and 0.25 <= conf <= 1
            ), scene
            boxes.append(
                [
                    scene,
                    j,
                    int(label),
                    names[int(label)],
                    conf,
                    left * dw / w,
                    top * dh / h,
                    (right - left) * dw / w,
                    (bottom - top) * dh / h,
                    int(left),
                    int(top),
                    int(right - left),
                    int(bottom - top),
                ]
            )
        counts.append([scene, w, h, dw, dh, len(det)])
        if len(counts) % 25 == 0:
            print(len(counts), len(boxes), flush=True)
    out.mkdir(exist_ok=True, parents=True)
    for fname, fields, rows in [
        (
            "object_rois",
            "scene,detection_id,class_index,class_name,confidence,left,top,width,height,source_left,source_top,source_width,source_height",
            boxes,
        ),
        (
            "object_counts",
            "scene,source_width,source_height,display_width,display_height,detections",
            counts,
        ),
    ]:
        with (out / (fname + ".csv")).open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(fields.split(","))
            writer.writerows(rows)
    info = dict(
        model="YOLOv5x6",
        checkpoint_sha256=WEIGHT_SHA,
        input_size=832,
        augment=True,
        confidence_threshold=0.25,
        class_aware_nms_iou=0.45,
        max_det=1000,
        device=str(device),
        torch=torch.__version__,
        torchvision=torchvision.__version__,
        opencv=cv2.__version__,
        scenes=len(counts),
        boxes=len(boxes),
        zero_detection_scenes=[r[0] for r in counts if not r[-1]],
        code_sha256={
            p: sha(yolo / p)
            for p in [
                "models/experimental.py",
                "models/yolo.py",
                "models/common.py",
                "utils/augmentations.py",
                "utils/general.py",
            ]
        },
    )
    (out / "object_detection.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["yolo", "scenes", "archive", "out"]:
        parser.add_argument(key, type=Path)
    detect(**vars(parser.parse_args()))
