import argparse
import copy
import os
import re
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


plate_color_list = ["黑色", "蓝色", "绿色", "白色", "黄色"]
plateName = (
    "#京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新"
    "学警港澳挂使领民航危"
    "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
    "险品"
)
mean_value, std_value = (0.588, 0.193)
clors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255)]


def cv_imread(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), -1)


def _extract_runtime_input_meta(model_path):
    meta = {"dtype": None, "layout": None}
    try:
        with open(model_path, "rb") as f:
            text = f.read().decode("latin1", errors="ignore")
        match = re.search(r'"\w+":\s*\{"dtype":\s*"([^"]+)",\s*"layout":\s*"([^"]+)"\}', text)
        if match:
            meta["dtype"] = match.group(1).lower()
            meta["layout"] = match.group(2).upper()
    except Exception:
        pass
    return meta


def _query_io_info(runtime):
    info = {"n_input": None, "n_output": None, "output_attrs": []}

    def _query_const(*names):
        for name in names:
            value = getattr(runtime, name, None)
            if value is not None:
                return value
            value = getattr(type(runtime), name, None)
            if value is not None:
                return value
        return None

    try:
        query_in_out_num = _query_const("RKNN_QUERY_IN_OUT_NUM", "QUERY_IN_OUT_NUM")
        if query_in_out_num is not None:
            io_num = runtime.query(query_in_out_num)
            info["n_input"] = getattr(io_num, "n_input", None)
            info["n_output"] = getattr(io_num, "n_output", None)
    except Exception:
        return info

    try:
        query_output_attr = _query_const("RKNN_QUERY_OUTPUT_ATTR", "QUERY_OUTPUT_ATTR")
        if query_output_attr is None or not info["n_output"]:
            return info
        for idx in range(info["n_output"]):
            try:
                info["output_attrs"].append(runtime.query(query_output_attr, idx))
            except Exception:
                info["output_attrs"].append(None)
    except Exception:
        pass
    return info


def _attr_value(attr, *names):
    if attr is None:
        return None
    for name in names:
        if isinstance(attr, dict) and name in attr:
            return attr[name]
        if hasattr(attr, name):
            return getattr(attr, name)
    return None


def _maybe_dequantize_output(array, attr):
    arr = np.array(array)
    if arr.dtype not in (np.int8, np.uint8, np.int16, np.uint16):
        return arr

    scale = _attr_value(attr, "scale", "scales")
    zp = _attr_value(attr, "zp", "zero_point", "zero_points")
    if scale is None or zp is None:
        return arr

    scale_arr = np.array(scale, dtype=np.float32)
    zp_arr = np.array(zp, dtype=np.float32)

    if scale_arr.size == 1 and zp_arr.size == 1:
        return (arr.astype(np.float32) - float(zp_arr.reshape(-1)[0])) * float(scale_arr.reshape(-1)[0])

    try:
        return (arr.astype(np.float32) - zp_arr.astype(np.float32)) * scale_arr.astype(np.float32)
    except Exception:
        return arr


def _cast_passthrough_input(img, runtime_dtype):
    runtime_dtype = (runtime_dtype or "").lower()
    if runtime_dtype == "float16":
        return np.ascontiguousarray(img.astype(np.float16))
    if runtime_dtype == "float32":
        return np.ascontiguousarray(img.astype(np.float32))
    return np.ascontiguousarray(img.astype(np.uint8))


def allFilePath(rootPath, allFIleList):
    fileList = os.listdir(rootPath)
    for temp in fileList:
        full_path = os.path.join(rootPath, temp)
        if os.path.isfile(full_path):
            allFIleList.append(full_path)
        else:
            allFilePath(full_path, allFIleList)


def decodePlate(preds):
    pre = 0
    newPreds = []
    for i in range(len(preds)):
        if preds[i] != 0 and preds[i] != pre:
            newPreds.append(preds[i])
        pre = preds[i]
    plate = ""
    for i in newPreds:
        plate += plateName[int(i)]
    return plate


def rec_pre_precessing(img, size=(48, 168), rknn_passthrough=True, runtime_dtype=None):
    img = cv2.resize(img, (size[1], size[0]))
    if rknn_passthrough:
        # Keep BGR order here to match the verified ONNX/RKNN recognition path.
        img = img.reshape(1, *img.shape)
        return _cast_passthrough_input(img, runtime_dtype)
    img = img.astype(np.float32)
    img = (img / 255 - mean_value) / std_value
    img = img.transpose(2, 0, 1)
    img = img.reshape(1, *img.shape)
    return img


def get_split_merge(img):
    h, w, c = img.shape
    img_upper = img[0:int(5 / 12 * h), :]
    img_lower = img[int(1 / 3 * h):, :]
    img_upper = cv2.resize(img_upper, (img_lower.shape[1], img_lower.shape[0]))
    new_img = np.hstack((img_upper, img_lower))
    return new_img


def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def four_point_transform(image, pts):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))
    dst = np.array(
        [[0, 0], [maxWidth - 1, 0], [maxWidth - 1, maxHeight - 1], [0, maxHeight - 1]],
        dtype="float32",
    )
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped


def my_letter_box(img, size=(640, 640)):
    h, w, c = img.shape
    r = min(size[0] / h, size[1] / w)
    new_h, new_w = int(h * r), int(w * r)
    top = int((size[0] - new_h) / 2)
    left = int((size[1] - new_w) / 2)
    bottom = size[0] - new_h - top
    right = size[1] - new_w - left
    img_resize = cv2.resize(img, (new_w, new_h))
    img = cv2.copyMakeBorder(
        img_resize,
        top,
        bottom,
        left,
        right,
        borderType=cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    return img, r, left, top


def xywh2xyxy(boxes):
    xywh = copy.deepcopy(boxes)
    xywh[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    xywh[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    xywh[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    xywh[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return xywh


def my_nms(boxes, iou_thresh):
    index = np.argsort(boxes[:, 4])[::-1]
    keep = []
    while index.size > 0:
        i = index[0]
        keep.append(i)
        x1 = np.maximum(boxes[i, 0], boxes[index[1:], 0])
        y1 = np.maximum(boxes[i, 1], boxes[index[1:], 1])
        x2 = np.minimum(boxes[i, 2], boxes[index[1:], 2])
        y2 = np.minimum(boxes[i, 3], boxes[index[1:], 3])

        w = np.maximum(0, x2 - x1)
        h = np.maximum(0, y2 - y1)
        inter_area = w * h
        union_area = (
            (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
            + (boxes[index[1:], 2] - boxes[index[1:], 0]) * (boxes[index[1:], 3] - boxes[index[1:], 1])
        )
        iou = inter_area / (union_area - inter_area + 1e-6)
        idx = np.where(iou <= iou_thresh)[0]
        index = index[idx + 1]
    return keep


def restore_box(boxes, r, left, top):
    boxes[:, [0, 2, 5, 7, 9, 11]] -= left
    boxes[:, [1, 3, 6, 8, 10, 12]] -= top
    boxes[:, [0, 2, 5, 7, 9, 11]] /= r
    boxes[:, [1, 3, 6, 8, 10, 12]] /= r
    return boxes


def detect_pre_precessing(img, img_size, rknn_passthrough=False, runtime_dtype=None):
    img, r, left, top = my_letter_box(img, img_size)
    if rknn_passthrough:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.reshape(1, *img.shape)
        return _cast_passthrough_input(img, runtime_dtype), r, left, top
    img = img[:, :, ::-1].transpose(2, 0, 1).copy().astype(np.float32)
    img = img / 255
    img = img.reshape(1, *img.shape)
    return img, r, left, top


def _should_use_detect_passthrough(opt, detect_model):
    runtime_dtype = (detect_model.input_meta.get("dtype") or "").lower()
    if opt.detect_rknn_preprocess:
        return True
    # Quantized detect models with baked preprocessing expect RGB NHWC
    # uint8/int8 inputs at the RKNN boundary. Feeding manually normalized
    # float NCHW tensors here can collapse the activation range badly.
    return runtime_dtype in ("int8", "uint8")


def post_precessing(dets, r, left, top, conf_thresh=0.3, iou_thresh=0.5):
    dets = np.array(dets)
    if dets.ndim == 3 and dets.shape[1] == 15 and dets.shape[2] != 15:
        dets = np.transpose(dets, (0, 2, 1))
    if dets.ndim == 2:
        dets = dets[np.newaxis, ...]

    choice = dets[:, :, 4] > conf_thresh
    dets = dets[choice]
    if dets.size == 0:
        return np.empty((0, 14), dtype=np.float32)

    dets[:, 13:15] *= dets[:, 4:5]
    box = dets[:, :4]
    boxes = xywh2xyxy(box)
    score = np.max(dets[:, 13:15], axis=-1, keepdims=True)
    index = np.argmax(dets[:, 13:15], axis=-1).reshape(-1, 1)
    output = np.concatenate((boxes, score, dets[:, 5:13], index), axis=1)
    reserve_ = my_nms(output, iou_thresh)
    output = output[reserve_]
    output = restore_box(output, r, left, top)
    return output


def cv2ImgAddText(img, text, left, top, textColor=(0, 255, 0), textSize=20):
    if isinstance(img, np.ndarray):
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    fontText = ImageFont.truetype("fonts/platech.ttf", textSize, encoding="utf-8")
    draw.text((left, top), text, textColor, font=fontText)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


class RKNNModel:
    def __init__(self, model_path, core_mask=None):
        self.model_path = model_path
        self.core_mask = core_mask
        self.runtime = None
        self.input_meta = _extract_runtime_input_meta(model_path)
        self.io_info = {"n_input": None, "n_output": None, "output_attrs": []}
        self._load()

    def _load(self):
        from rknnlite.api import RKNNLite

        self.runtime = RKNNLite()
        ret = self.runtime.load_rknn(self.model_path)
        if ret != 0:
            raise RuntimeError(f"load_rknn failed: {self.model_path}, ret={ret}")

        init_kwargs = {}
        if self.core_mask:
            core_attr = getattr(RKNNLite, self.core_mask, None)
            if core_attr is None:
                raise ValueError(f"invalid core_mask: {self.core_mask}")
            init_kwargs["core_mask"] = core_attr

        ret = self.runtime.init_runtime(**init_kwargs)
        if ret != 0:
            raise RuntimeError(f"init_runtime failed: ret={ret}")
        self.io_info = _query_io_info(self.runtime)

    def inference(self, img):
        infer_kwargs = {}
        runtime_dtype = (self.input_meta.get("dtype") or "").lower()

        # Prefer the actual input tensor shape over metadata scraped from the
        # RKNN binary. Some models report framework layout text that does not
        # match the runtime input requirement.
        if isinstance(img, np.ndarray) and img.ndim == 4:
            if img.shape[-1] in (1, 3, 4) and img.shape[1] not in (1, 3, 4):
                infer_kwargs["data_format"] = ["nhwc"]
            elif img.shape[1] in (1, 3, 4) and img.shape[-1] not in (1, 3, 4):
                infer_kwargs["data_format"] = ["nchw"]

        outputs = self.runtime.inference(inputs=[img], **infer_kwargs)
        if not isinstance(outputs, (list, tuple)) or len(outputs) == 0:
            raise RuntimeError("RKNN inference returned empty outputs.")
        output_attrs = self.io_info.get("output_attrs") or []
        dequantized = []
        for idx, output in enumerate(outputs):
            attr = output_attrs[idx] if idx < len(output_attrs) else None
            dequantized.append(_maybe_dequantize_output(output, attr))
        return dequantized

    def release(self):
        if self.runtime is not None:
            self.runtime.release()


def recognize_roi(roi_img, rec_model):
    rec_input = rec_pre_precessing(
        roi_img,
        rknn_passthrough=True,
        runtime_dtype=rec_model.input_meta.get("dtype"),
    )
    outputs = rec_model.inference(rec_input)
    outputs = [np.array(o) for o in outputs]
    if len(outputs) < 2:
        raise RuntimeError(f"recognition output count invalid: {len(outputs)}")

    y_plate, y_color = outputs[0], outputs[1]
    index = np.argmax(y_plate, axis=-1)
    index_color = int(np.argmax(y_color))
    plate_color = plate_color_list[index_color] if 0 <= index_color < len(plate_color_list) else ""
    plate_no = decodePlate(index[0])
    return plate_no, plate_color


def rec_plate(outputs, img0, rec_model, roi_save_dir=None, image_stem="img"):
    dict_list = []
    rec_total_begin = time.time()
    if roi_save_dir is not None:
        os.makedirs(roi_save_dir, exist_ok=True)

    for idx, output in enumerate(outputs):
        result_dict = {}
        rect = output[:4].tolist()
        land_marks = output[5:13].reshape(4, 2)
        roi_img = four_point_transform(img0, land_marks)
        label = int(output[-1])
        score = float(output[4])
        if label == 1:
            roi_img = get_split_merge(roi_img)

        if roi_save_dir is not None:
            roi_path = os.path.join(roi_save_dir, f"{image_stem}_roi_{idx}.jpg")
            cv2.imwrite(roi_path, roi_img)

        plate_no, plate_color = recognize_roi(roi_img, rec_model)
        result_dict["rect"] = rect
        result_dict["landmarks"] = land_marks.tolist()
        result_dict["plate_no"] = plate_no
        result_dict["roi_height"] = roi_img.shape[0]
        result_dict["plate_color"] = plate_color
        result_dict["detect_conf"] = score
        result_dict["plate_type"] = label
        dict_list.append(result_dict)
    return dict_list, time.time() - rec_total_begin


def draw_result(orgimg, dict_list):
    result_str = ""
    for result in dict_list:
        rect_area = result["rect"]
        x, y, w, h = rect_area[0], rect_area[1], rect_area[2] - rect_area[0], rect_area[3] - rect_area[1]
        padding_w = 0.05 * w
        padding_h = 0.11 * h
        rect_area[0] = max(0, int(x - padding_w))
        rect_area[1] = max(0, int(y - padding_h))
        rect_area[2] = min(orgimg.shape[1], int(rect_area[2] + padding_w))
        rect_area[3] = min(orgimg.shape[0], int(rect_area[3] + padding_h))

        height_area = result["roi_height"]
        landmarks = result["landmarks"]
        plate_no = result["plate_no"]
        plate_color = result["plate_color"]
        result_str += plate_no + " "
        for i in range(4):
            cv2.circle(orgimg, (int(landmarks[i][0]), int(landmarks[i][1])), 5, clors[i], -1)
        cv2.rectangle(orgimg, (rect_area[0], rect_area[1]), (rect_area[2], rect_area[3]), (255, 255, 0), 2)
        show_text = plate_no if not plate_color else f"{plate_no} {plate_color}"
        if plate_no:
            orgimg = cv2ImgAddText(
                orgimg,
                show_text,
                rect_area[0] - height_area,
                rect_area[1] - height_area - 10,
                (0, 255, 0),
                max(height_area, 20),
            )
    print(result_str.strip())
    return orgimg


def parse_args():
    parser = argparse.ArgumentParser(description="RKNN full inference with verified ROI and recognition pipeline.")
    parser.add_argument("--detect_model", type=str, default="plate_detect.rknn", help="path to detect rknn model")
    parser.add_argument(
        "--rec_model",
        type=str,
        default="plate_rec_color_fp_fix.rknn",
        help="path to recognition rknn model",
    )
    parser.add_argument("--image_path", type=str, default="imgs", help="image file or directory")
    parser.add_argument("--img_size", type=int, default=640, help="detection input size")
    parser.add_argument("--output", type=str, default="result_rknn", help="result directory")
    parser.add_argument("--conf_thres", type=float, default=0.3, help="detection confidence threshold")
    parser.add_argument("--iou_thres", type=float, default=0.5, help="detection NMS iou threshold")
    parser.add_argument(
        "--detect_rknn_preprocess",
        action="store_true",
        help="feed letterboxed image directly to detect RKNN when detect preprocessing is baked into the model",
    )
    parser.add_argument(
        "--save_roi",
        action="store_true",
        help="save corrected plate ROI images to output/roi",
    )
    parser.add_argument(
        "--core_mask",
        type=str,
        default="NPU_CORE_AUTO",
        help="RKNNLite core mask, e.g. NPU_CORE_AUTO/NPU_CORE_0/NPU_CORE_1/NPU_CORE_2",
    )
    parser.add_argument(
        "--debug_det_output",
        action="store_true",
        help="print raw detect output dtype/shape/range/sample values for debugging quantized detect models",
    )
    parser.add_argument(
        "--debug_det_limit",
        type=int,
        default=3,
        help="how many images to print detect output debug info for",
    )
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

            img0 = copy.deepcopy(img)
            preprocess_begin = time.time()
            input_tensor, r, left, top = detect_pre_precessing(
                img,
                img_size,
                rknn_passthrough=detect_passthrough,
                runtime_dtype=detect_model.input_meta.get("dtype"),
            )
            preprocess_time = time.time() - preprocess_begin
            detect_begin = time.time()
            det_outputs = detect_model.inference(input_tensor)
            detect_time = time.time() - detect_begin
            if opt.debug_det_output and count <= opt.debug_det_limit:
                raw = np.array(det_outputs[0])
                flat = raw.reshape(-1)
                sample = flat[:20].tolist()
                print(
                    "\n  det_debug:",
                    f"dtype={raw.dtype}",
                    f"shape={raw.shape}",
                    f"min={float(raw.min()):.6f}",
                    f"max={float(raw.max()):.6f}",
                    f"sample={sample}",
                )
            post_begin = time.time()
            outputs = post_precessing(det_outputs[0], r, left, top, opt.conf_thres, opt.iou_thres)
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
