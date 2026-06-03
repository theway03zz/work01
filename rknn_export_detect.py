import argparse
import os

from rknn.api import RKNN


DET_MEAN_255 = 0.0
DET_STD_255 = 255.0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export plate detect ONNX model to RKNN with ONNX-aligned preprocessing."
    )
    parser.add_argument("--onnx", type=str, default="weights/plate_detect.onnx", help="input onnx model")
    parser.add_argument(
        "--output",
        type=str,
        default="plate_detect_int8.rknn",
        help="output rknn model",
    )
    parser.add_argument("--target", type=str, default="rk3568", help="target platform")
    parser.add_argument(
        "--dataset",
        type=str,
        default="dataset_det.txt",
        help="quantization dataset txt, required when --quantize is set",
    )
    parser.add_argument("--quantize", action="store_true", help="build int8 quantized rknn")
    parser.add_argument("--verbose", action="store_true", help="enable verbose rknn logs")
    return parser.parse_args()


def main():
    args = parse_args()
    rknn = RKNN(verbose=args.verbose)

    print("--> Config RKNN")
    # Match the original detect preprocessing:
    #   RGB image, scaled by /255 only
    # When baked into RKNN config, that becomes:
    #   mean = 0
    #   std  = 255
    rknn.config(
        target_platform=args.target,
        mean_values=[[DET_MEAN_255, DET_MEAN_255, DET_MEAN_255]],
        std_values=[[DET_STD_255, DET_STD_255, DET_STD_255]],
        optimization_level=3,
    )
    print("done")

    print("--> Load ONNX model")
    # Let RKNN read the ONNX IO metadata directly.
    # For this project, the original conversion flow also used plain
    # `load_onnx(model=...)`, which is safer than forcing an input name
    # before we have re-validated the detect conversion chain end-to-end.
    ret = rknn.load_onnx(model=args.onnx)
    if ret != 0:
        raise RuntimeError(f"Load ONNX model failed: ret={ret}")
    print("done")

    print("--> Build RKNN model")
    if args.quantize:
        if not os.path.exists(args.dataset):
            raise FileNotFoundError(f"Quantization dataset not found: {args.dataset}")
        print(f"Quantization enabled, dataset: {args.dataset}")
        ret = rknn.build(do_quantization=True, dataset=args.dataset)
    else:
        print("Quantization disabled, building FP RKNN for accuracy verification.")
        ret = rknn.build(do_quantization=False)
    if ret != 0:
        raise RuntimeError(f"Build RKNN model failed: ret={ret}")
    print("done")

    print("--> Export RKNN model")
    ret = rknn.export_rknn(args.output)
    if ret != 0:
        raise RuntimeError(f"Export RKNN model failed: ret={ret}")
    print("done")

    rknn.release()
    print(f"Saved to: {args.output}")
    print(
        "Baked preprocess: "
        "RGB / 255  ->  "
        f"mean={DET_MEAN_255}, std={DET_STD_255}"
    )


if __name__ == "__main__":
    main()
