"""Export a RKNN-friendly detect ONNX with raw head outputs only.

This keeps the original export flow untouched and avoids exporting
the post-decoding graph (grid/anchor/reshape/concat), which is much
more fragile under INT8 quantization on RKNN.
"""

import argparse
import sys
import time
import types

sys.path.append("./")

import onnx
import torch
import torch.nn as nn

import models
from models.experimental import attempt_load
from utils.activations import Hardswish, SiLU
from utils.general import check_img_size, set_logging


def parse_args():
    parser = argparse.ArgumentParser(description="Export raw detect heads for RKNN INT8.")
    parser.add_argument("--weights", type=str, default="./weights/plate_detect.pt", help="weights path")
    parser.add_argument(
        "--img_size",
        nargs="+",
        type=int,
        default=[640, 640],
        help="image size as h w",
    )
    parser.add_argument("--batch_size", type=int, default=1, help="batch size")
    parser.add_argument("--output", type=str, default="./weights/plate_detect_raw.onnx", help="output onnx path")
    parser.add_argument("--dynamic", action="store_true", default=False, help="enable dynamic batch axis")
    return parser.parse_args()


def _raw_detect_forward(self, x):
    outputs = []
    for i in range(self.nl):
        xi = self.m[i](x[i])
        bs, _, ny, nx = xi.shape
        xi = xi.view(bs, self.na, self.no, ny, nx).permute(0, 1, 3, 4, 2).contiguous()
        outputs.append(xi)
    return tuple(outputs)


def main():
    opt = parse_args()
    opt.img_size *= 2 if len(opt.img_size) == 1 else 1

    set_logging()
    print(opt)
    t0 = time.time()

    model = attempt_load(opt.weights, map_location=torch.device("cpu"))
    model.eval()

    gs = int(max(model.stride))
    opt.img_size = [check_img_size(x, gs) for x in opt.img_size]
    img = torch.zeros(opt.batch_size, 3, *opt.img_size)

    for _, m in model.named_modules():
        m._non_persistent_buffers_set = set()
        if isinstance(m, models.common.Conv):
            if isinstance(m.act, nn.Hardswish):
                m.act = Hardswish()
            elif isinstance(m.act, nn.SiLU):
                m.act = SiLU()
        if isinstance(m, models.common.ShuffleV2Block):
            for i in range(len(m.branch1)):
                if isinstance(m.branch1[i], nn.SiLU):
                    m.branch1[i] = SiLU()
            for i in range(len(m.branch2)):
                if isinstance(m.branch2[i], nn.SiLU):
                    m.branch2[i] = SiLU()
        if isinstance(m, models.common.BlazeBlock):
            if isinstance(m.relu, nn.SiLU):
                m.relu = SiLU()
        if isinstance(m, models.common.DoubleBlazeBlock):
            if isinstance(m.relu, nn.SiLU):
                m.relu = SiLU()
            for i in range(len(m.branch1)):
                if isinstance(m.branch1[i], nn.SiLU):
                    m.branch1[i] = SiLU()

    detect = model.model[-1]
    detect.forward = types.MethodType(_raw_detect_forward, detect)

    model.fuse()

    with torch.no_grad():
        outputs = model(img)

    if not isinstance(outputs, (list, tuple)) or len(outputs) != 3:
        raise RuntimeError(f"Unexpected raw detect output count: {type(outputs)}, len={len(outputs)}")

    print("Raw head shapes:", [tuple(o.shape) for o in outputs])

    output_names = ["output_p3", "output_p4", "output_p5"]
    dynamic_axes = None
    if opt.dynamic:
        dynamic_axes = {"input": {0: "batch"}}
        for name in output_names:
            dynamic_axes[name] = {0: "batch"}

    torch.onnx.export(
        model,
        img,
        opt.output,
        verbose=False,
        opset_version=12,
        input_names=["input"],
        output_names=output_names,
        dynamic_axes=dynamic_axes,
    )

    onnx_model = onnx.load(opt.output)
    onnx.checker.check_model(onnx_model)
    print(f"ONNX export success, saved as {opt.output}")
    print(f"Export complete ({time.time() - t0:.2f}s)")
    print("This ONNX keeps raw detect heads only and is intended for RKNN INT8.")


if __name__ == "__main__":
    main()
