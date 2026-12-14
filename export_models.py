import os
import torch
import torchvision.models as models
from onnxruntime.quantization import quantize_dynamic, QuantType

os.makedirs("models", exist_ok=True)
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
model.eval()
dummy_input = torch.randn(1, 3, 224, 224)
fp32_path = "models/mobilenet_fp32.onnx"

torch.onnx.export(
    model, dummy_input, fp32_path,
    input_names=["input"], output_names=["output"], opset_version=13
)
int8_path = "models/mobilenet_int8.onnx"
quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QUInt8)
print("Tamamlandi:", fp32_path, "ve", int8_path)