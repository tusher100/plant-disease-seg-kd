r"""ONNX -> TFLite (float32, float16, dynamic-range INT8, full INT8) with onnx2tf.
onnx2tf downloads a sample-image file that fails to load with new numpy; we hand it our own
PlantSeg calibration images instead. Usage: python conv_tflite.py <model.onnx> <out_dir> <calib.npy>"""
import os
import sys, numpy as np
import onnx2tf.utils.common_functions as cf
import onnx2tf.onnx2tf as o2t
src, out, calib = sys.argv[1:4]
arr = np.load(calib).astype(np.float32)
cf.download_test_image_data = lambda *a, **k: arr
o2t.download_test_image_data = lambda *a, **k: arr
import onnx
from onnx import numpy_helper
m = onnx.load(src)
try:
    import onnxsim
    m2, ok = onnxsim.simplify(m)
    if ok: m = m2
    print("onnxsim ok:", ok, flush=True)
except Exception as e:
    print("onnxsim failed:", repr(e)[:200], flush=True)
# turn any remaining Constant nodes into initializers (onnx2tf cannot read them inside InstanceNormalization)
keep, n = [], 0
for nd in m.graph.node:
    if nd.op_type == "Constant" and len(nd.attribute) == 1 and nd.attribute[0].name == "value":
        t = numpy_helper.to_array(nd.attribute[0].t)
        m.graph.initializer.append(numpy_helper.from_array(t, nd.output[0])); n += 1
    else:
        keep.append(nd)
del m.graph.node[:]; m.graph.node.extend(keep)
src = src.replace(".onnx", "_folded.onnx"); onnx.save(m, src)
print("folded constants:", n, "->", src, flush=True)
mean, std = np.array([[[[0.485, 0.456, 0.406]]]], np.float32), np.array([[[[0.229, 0.224, 0.225]]]], np.float32)
try:
    o2t.convert(input_onnx_file_path=src, output_folder_path=out, output_integer_quantized_tflite=True,
                quant_type="per-channel", custom_input_op_name_np_data_path=[["image", calib, mean, std]],
                non_verbose=True)
except Exception as e:
    print("INT8 conversion failed:", repr(e)[:300], "- trying float only", flush=True)
    o2t.convert(input_onnx_file_path=src, output_folder_path=out, non_verbose=True)
print("CONVERT_DONE", flush=True)
