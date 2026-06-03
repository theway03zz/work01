import argparse
import os
import time

import cv2
import numpy as np

from rknn_infer import (
    RKNNModel,
    _should_use_detect_passthrough,
    allFilePath,
    cv_imread,
    detect_pre_precessing,
    draw_result,
    post_precessing,
    rec_plate,
)


# Keep the original detect anchors in pixel units.
RAW_DETECT_ANCHORS = np.array(
    [
        [[4, 5], [8, 10], [13, 16]],
        [[23, 29], [43, 55], [73, 105]],
        [[146, 217], [231, 300], [335, 433]],
    ],
    dtype=np.float32,
)
RAW_DETECT_STRIDES = np.array([8.0, 16.0, 32.0], dtype=np.float32)
RAW_DETECT_NO = 15
RAW_DETECT_NC = 2


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _normalize_raw_head_shape(output, expected_no=RAW_DETECT_NO):
    arr = np.array(output)

    if arr.ndim == 4:
        arr = arr[np.newaxis, ...]

    if arr.ndim != 5:
        raise ValueError(f"Unexpected raw detect output ndim={arr.ndim}, shape={arr.shape}")

    # Target shape: [N, A, H, W, NO]
    if arr.shape[-1] == expected_no:
        if arr.shape[1] in (1, 3):
            return arr
        if arr.shape[0] in (1, 3) and arr.shape[1] not in (1, 3):
            return np.transpose(arr, (1, 0, 2, 3, 4))

    if arr.shape[2] == expected_no:
        return np.transpose(arr, (0, 1, 3, 4, 2))

    if arr.shape[1] == expected_no:
        return np.transpose(arr, (0, 4, 2, 3, 1))

    raise ValueError(f"Cannot normalize raw detect output shape: {arr.shape}")


def decode_raw_detect_outputs(raw_outputs):
    decoded = []
    if len(raw_outputs) != 3:
        raise ValueError(f"Expected 3 raw detect outputs, got {len(raw_outputs)}")

    for i, raw in enumerate(raw_outputs):
        pred = _normalize_raw_head_shape(raw).astype(np.float32, copy=False)
        bs, na, ny, nx, no = pred.shape
        if no != RAW_DETECT_NO:
            raise ValueError(f"Unexpected detect no={no}, expected {RAW_DETECT_NO}")

        grid_y, grid_x = np.meshgrid(np.arange(ny, dtype=np.float32), np.arange(nx, dtype=np.float32), indexing="ij")
        grid = np.stack((grid_x, grid_y), axis=-1).reshape(1, 1, ny, nx, 2)
        anchor_grid = RAW_DETECT_ANCHORS[i].reshape(1, na, 1, 1, 2)
        stride = RAW_DETECT_STRIDES[i]

        y = np.empty_like(pred, dtype=np.float32)
        y[..., :5] = sigmoid(pred[..., :5])
        y[..., 5:13] = pred[..., 5:13]
        y[..., 13 : 13 + RAW_DETECT_NC] = sigmoid(pred[..., 13 : 13 + RAW_DETECT_NC])

        box_xy = (y[..., 0:2] * 2.0 - 0.5 + grid) * stride
        box_wh = (y[..., 2:4] * 2.0) ** 2 * anchor_grid
        obj = y[..., 4:5]

        landm1 = y[..., 5:7] * anchor_grid + grid * stride
        landm2 = y[..., 7:9] * anchor_grid + grid * stride
        landm3 = y[..., 9:11] * anchor_grid + grid * stride
        landm4 = y[..., 11:13] * anchor_grid + grid * stride
        cls_prob = y[..., 13 : 13 + RAW_DETECT_NC]

        out = np.concatenate([box_xy, box_wh, obj, landm1, landm2, landm3, landm4, cls_prob], axis=-1)
        decoded.append(out.reshape(bs, -1, RAW_DETECT_NO))

    return np.concatenate(decoded, axis=1)


def parse_args():
    parser = argparse.ArgumentParser(description="RKNN inference for raw detect-head outputs plus existing OCR pipeline.")
    parser.add_argument(
        "--detect_model",
        type=str,
        default="plate_detect_raw_int8.rknn",
        help="path to raw-head detect rknn model",
    )
    parser.add_argument(
        "--rec_model",
        type=str,
        default="plate_rec_color_fp_fix.rknn",
        help="path to recognition rknn model",
    )
    parser.add_argument("--image_path", type=str, default="imgs", help="image file or directory")
    parser.add_argument("--img_size", type=int, default=640, help="detection input size")
    parser.add_argument("--output", type=str, default="result_rknn_raw", help="result directory")
    parser.add_argument("--conf_thres", type=float, default=0.3, help="detection confidence threshold")
    parser.add_argument("--iou_thres", type=float, default=0.5, help="detection NMS iou threshold")
    parser.add_argument(
        "--detect_rknn_preprocess",
        action="store_true",
        help="feed letterboxed image directly to detect RKNN when detect preprocessing is baked into the model",
    )
    parser.add_argument("--save_roi", action="store_true", help="save corrected plate ROI images to output/roi")
    parser.add_argument(
        "--core_mask",
        type=str,
        default="NPU_CORE_AUTO",
        help="RKNNLite core mask, e.g. NPU_CORE_AUTO/NPU_CORE_0/NPU_CORE_1/NPU_CORE_2",
    )
    parser.add_argument(
        "--debug_det_output",
        action="store_true",
        help="print raw and decoded detect output info for debugging quantized detect models",
    )
    parser.add_argument("--debug_det_limit", type=int, default=3, help="how many images to print debug info for")
    return parser.parse_args()


def main():
    begin = time.time()
    opt = parse_args()
    file_list = []

    if os.path.isfile(opt.image_path):
        file_list.append(opt.image_path)
    else:
        allFilePath(opt.image_path, file_list)

    img_size = (opt.img_size, opt.img_size)
    load_detect_begin = time.time()
    detect_model = RKNNModel(opt.detect_model, core_mask=opt.core_mask)
    load_detect_time = time.time() - load_detect_begin
    load_rec_begin = time.time()
    rec_model = RKNNModel(opt.rec_model, core_mask=opt.core_mask)
    load_rec_time = time.time() - load_rec_begin

    os.makedirs(opt.output, exist_ok=True)
    roi_save_dir = os.path.join(opt.output, "roi") if opt.save_roi else None
    detect_passthrough = _should_use_detect_passthrough(opt, detect_model)

    print(
        "detect input:",
        f"dtype={detect_model.input_meta.get('dtype')}",
        f"layout={detect_model.input_meta.get('layout')}",
        f"passthrough={'on' if detect_passthrough else 'off'}",
    )
    print(
        "rec input:",
        f"dtype={rec_model.input_meta.get('dtype')}",
        f"layout={rec_model.input_meta.get('layout')}",
        "passthrough=on",
    )

    try:
        for count, pic_ in enumerate(file_list, start=1):
            pic_begin = time.time()
            print(count, pic_, end=" ")
            read_begin = time.time()
            img = cv_imread(pic_)
            read_time = time.time() - read_begin
            if img is None:
                print("read image failed")
                continue
            convert_begin = time.time()
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            if img.shape[-1] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            convert_time = time.time() - convert_begin

            img0 = img.copy()
            preprocess_begin = time.time()
            input_tensor, r, left, top = detect_pre_precessing(
                img,
                img_size,
                rknn_passthrough=detect_passthrough,
                runtime_dtype=detect_model.input_meta.get("dtype"),
            )
            preprocess_time = time.time() - preprocess_begin

            detect_begin = time.time()
            raw_outputs = detect_model.inference(input_tensor)
            decoded = decode_raw_detect_outputs(raw_outputs)
            detect_time = time.time() - detect_begin

            if opt.debug_det_output and count <= opt.debug_det_limit:
                for head_idx, head in enumerate(raw_outputs):
                    raw = np.array(head)
                    flat = raw.reshape(-1)
                    sample = flat[:20].tolist()
                    print(
                        f"\n  raw_head_{head_idx}:",
                        f"dtype={raw.dtype}",
                        f"shape={raw.shape}",
                        f"min={float(raw.min()):.6f}",
                        f"max={float(raw.max()):.6f}",
                        f"sample={sample}",
                    )
                flat = decoded.reshape(-1)
                obj = decoded[..., 4]
                cls = decoded[..., 13:15]
                print(
                    "  decoded:",
                    f"shape={decoded.shape}",
                    f"obj_min={float(obj.min()):.6f}",
                    f"obj_max={float(obj.max()):.6f}",
                    f"cls_min={float(cls.min()):.6f}",
                    f"cls_max={float(cls.max()):.6f}",
                    f"sample={flat[:20].tolist()}",
                )

            post_begin = time.time()
            outputs = post_precessing(decoded, r, left, top, opt.conf_thres, opt.iou_thres)
            post_time = time.time() - post_begin
            image_stem = os.path.splitext(os.path.basename(pic_))[0]

            rec_begin = time.time()
            result_list, rec_infer_time = rec_plate(
                outputs,
                img0,
                rec_model,
                roi_save_dir=roi_save_dir,
                image_stem=image_stem,
            )
            rec_total_time = time.time() - rec_begin

            print(f"det count: {len(outputs)}", end=" ")
            if result_list:
                print("plates:", " | ".join([item["plate_no"] for item in result_list]), end=" ")
            else:
                print("plates: none", end=" ")

            draw_begin = time.time()
            ori_img = draw_result(img0, result_list)
            draw_time = time.time() - draw_begin
            save_img_path = os.path.join(opt.output, os.path.basename(pic_))
            save_begin = time.time()
            cv2.imwrite(save_img_path, ori_img)
            save_time = time.time() - save_begin
            pic_total_time = time.time() - pic_begin
            print(
                "| timing(ms) "
                f"read={read_time*1000:.1f} "
                f"convert={convert_time*1000:.1f} "
                f"pre={preprocess_time*1000:.1f} "
                f"det={detect_time*1000:.1f} "
                f"post={post_time*1000:.1f} "
                f"rec_infer={rec_infer_time*1000:.1f} "
                f"rec_total={rec_total_time*1000:.1f} "
                f"draw={draw_time*1000:.1f} "
                f"save={save_time*1000:.1f} "
                f"total={pic_total_time*1000:.1f}"
            )
    finally:
        detect_model.release()
        rec_model.release()

    print(f"model load(ms): detect={load_detect_time*1000:.1f} rec={load_rec_time*1000:.1f}")
    print(f"total time: {time.time() - begin:.3f} s")


if __name__ == "__main__":
    main()
