"""int8 path: turn each fp32 ONNX into a QDQ model, as MarvellMLTools/utils/tvm_mrvl_utils.create_qdq_model
does, but with a calibration reader for our inputs instead of the hard-coded ImageNet folder.

Calibration data: CALIB=<file.npy> of shape [n, *input_shape_without_batch] (real Lucid/flow samples);
without it, uniform random inputs in [0,1) are used, which is fine for timing, not for accuracy.

usage: python3 make_qdq.py onnx/*.onnx      -> onnx_qdq/<name>.onnx
"""
import os, sys, numpy as np, onnx
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType, shape_inference

OUT = "onnx_qdq"; os.makedirs(OUT, exist_ok=True)
calib = np.load(os.environ["CALIB"]).astype(np.float32) if os.environ.get("CALIB") else None

class Reader(CalibrationDataReader):
    def __init__(s, name, shape, n=64):
        b = shape[0]
        if calib is not None:
            x = calib[: (len(calib) // b) * b].reshape(-1, *shape)
        else:
            x = np.random.default_rng(0).random((n, *shape), dtype=np.float32)
        s.it = iter([{name: xi} for xi in x])
    def get_next(s): return next(s.it, None)

for src in sys.argv[1:]:
    m = onnx.load(src); inp = m.graph.input[0]
    shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    dst = os.path.join(OUT, os.path.basename(src))
    shape_inference.quant_pre_process(src, dst)
    quantize_static(dst, dst, Reader(inp.name, shape), quant_format=QuantFormat.QDQ, per_channel=False,
                    weight_type=QuantType.QInt8, activation_type=QuantType.QInt8,
                    extra_options={"ActivationSymmetric": True, "WeightSymmetric": True,
                                   "ForceQuantizeNoInputCheck": True})   # same options as Marvell's helper
    print("qdq", dst)
