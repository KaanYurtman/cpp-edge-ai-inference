# C++ Edge AI Inference & Quantization Benchmark (ONNX Runtime)

MobileNetV2 görüntü sınıflandırma modelini Python'da **ONNX** formatına dönüştürüp **Dynamic** ve **Static (QDQ) INT8 Quantization** uygulayarak **saf C++17 + OpenCV + ONNX Runtime** üzerinde hız ve boyut kıyaslaması yapan çıkarım motoru.

## Mimari Akış
1. **Model Export & Quantization (Python):** PyTorch `MobileNetV2` -> `FP32 ONNX` -> `Dynamic INT8` & `Static INT8 (QDQ)`
2. **Preprocess (C++ / OpenCV):** `224x224` boyutlandırma, `BGR -> RGB` dönüşümü, `HWC -> CHW` tensör düzeni ve ImageNet normalizasyonu
3. **Inference & Benchmark (C++ / ONNX Runtime):** 3 warmup + 50 tekrar üzerinden `std::chrono` ile ortalama gecikme (ms) ve FPS ölçümü

## Benchmark Sonuçları (CPU - 4 Thread)
[benchmark.png]
| Model | Boyut | Ortalama Süre | FPS | Tahmin |
| :--- | :--- | :--- | :--- | :--- |
| MobileNetV2 FP32 | ~14.3 MB | 2.27 ms | 439.6 FPS | golden retriever (207) |
| MobileNetV2 Dynamic INT8 | 3.6 MB | 11.74 ms | 85.2 FPS | golden retriever (207) |
| MobileNetV2 Static INT8 (QDQ) | 3.7 MB | 1.20 ms | 830.5 FPS | golden retriever (207) |

### Temel Mühendislik Çıkarımı
- **Dynamic Quantization** dosya boyutunu ~4 kat küçültse de CNN katmanlarında çalışma anı (*runtime*) quantize/dequantize maliyeti nedeniyle CPU üzerinde gecikmeyi artırmıştır.
- **Static Quantization (QDQ + Kalibrasyon)** aktivasyon aralıklarını önceden sabitlediği için hem boyutu ~%74 küçültmüş hem de çıkarım hızını **1.20 ms (830 FPS)** seviyesine çekerek FP32’ye kıyasla **~1.9x hız artışı** sağlamıştır.

## Derleme ve Çalıştırma
```bash
# 1. ONNX Runtime C++ motorunu indir ve klasöre aç
wget https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-x64-1.32.0.tgz onnxruntime-linux-x64-1.32.0.tgz](https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-x64-1.32.0.tgz)
tar -xzf onnxruntime-linux-x64-1.32.0.tgz
mv onnxruntime-linux-x64-1.32.0 onnxruntime

# 2. Projeyi derle ve çalıştır
mkdir build && cd build
cmake .. && make
./edge_infer ../models/mobilenet_static_int8.onnx ../test.jpg
```
