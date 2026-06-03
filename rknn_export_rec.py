import argparse
import os

from rknn.api import RKNN


REC_MEAN = 0.588
REC_STD = 0.193
REC_MEAN_255 = round(255 * REC_MEAN, 3)
REC_STD_255 = round(255 * REC_STD, 3)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export plate rec/color ONNX model to RKNN with ONNX-aligned preprocessing."
    )
    parser.add_argument("--onnx", type=str, default="weights/plate_rec_color.onnx", help="input onnx model")
    parser.add_argument(
        "--output",
        type=str,
        default="plate_rec_color_fp_fix.rknn",
        help="output rknn model",
    )
    parser.add_argument("--target", type=str, default="rk3568", help="target platform")
    parser.add_argument(
        "--dataset",
        type=str,
        default="dataset.txt",
        help="quantization dataset txt, required when --quantize is set",
    )
    parser.add_argument("--quantize", action="store_true", help="build int8 quantized rknn")
    parser.add_argument("--verbose", action="store_true", help="enable verbose rknn logs")
    return parser.parse_args()


def main():
    args = parse_args()
    rknn = RKNN(verbose=args.verbose)

    print("--> Config RKNN")
    # Match the original ONNX preprocessing exactly:
    #   img = (img / 255 - 0.588) / 0.193
    # When baked into RKNN config, that becomes:
    #   mean = 255 * 0.588 = 149.94
    #   std  = 255 * 0.193 = 49.215
    rknn.config(
        target_platform=args.target,
        mean_values=[[REC_MEAN_255, REC_MEAN_255, REC_MEAN_255]],
        std_values=[[REC_STD_255, REC_STD_255, REC_STD_255]],
        optimization_level=3,
    )
    print("done")

    print("--> Load ONNX model")
    # Let RKNN read the ONNX input metadata directly.
    # The toolkit warns that if cropping/fixing IO is unnecessary,
    # we should not force `inputs` / `input_size_list` / `outputs`.
    # This is especially important for this OCR model, because forcing
    # a mismatched layout here can make RKNN interpret the channel axis wrongly.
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
        f"(img / 255 - {REC_MEAN}) / {REC_STD}  ->  "
        f"mean={REC_MEAN_255}, std={REC_STD_255}"
    )


if __name__ == "__main__":
    main()
