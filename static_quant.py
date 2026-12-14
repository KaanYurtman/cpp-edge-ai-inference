import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType

class ImageCalibrationReader(CalibrationDataReader):
    def __init__(self, image_path):
        preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        img = Image.open(image_path).convert("RGB")
        tensor = preprocess(img).unsqueeze(0).numpy().astype(np.float32)
        self.data = iter([{"input": tensor}])

    def get_next(self):
        return next(self.data, None)

reader = ImageCalibrationReader("test.jpg")

quantize_static(
    model_input="models/mobilenet_fp32.onnx",
    model_output="models/mobilenet_static_int8.onnx",
    calibration_data_reader=reader,
    quant_format=QuantFormat.QDQ,
    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QInt8,
)
print("Static INT8 modeli hazir: models/mobilenet_static_int8.onnx")