#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <fstream>
#include <string>

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cout << "Kullanim: ./edge_infer <model.onnx> <resim.jpg>\n";
        return 1;
    }

    // 1. Modeli yukle
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "EdgeInfer");
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(4);
    Ort::Session session(env, argv[1], opts);

    // 2. Resmi oku ve on islemeden gecir (Preprocess)
    cv::Mat img = cv::imread(argv[2]);
    if (img.empty()) {
        std::cerr << "Resim okunamadi!\n";
        return 1;
    }

    cv::resize(img, img, cv::Size(224, 224));
    cv::cvtColor(img, img, cv::COLOR_BGR2RGB);
    img.convertTo(img, CV_32F, 1.0f / 255.0f);

    // 3. HWC -> CHW donusumu ve ImageNet normalizasyonu
    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float std_val[3] = {0.229f, 0.224f, 0.225f};
    std::vector<float> input_tensor(1 * 3 * 224 * 224);

    for (int c = 0; c < 3; ++c) {
        for (int h = 0; h < 224; ++h) {
            for (int w = 0; w < 224; ++w) {
                float val = img.at<cv::Vec3f>(h, w)[c];
                input_tensor[c * 224 * 224 + h * 224 + w] = (val - mean[c]) / std_val[c];
            }
        }
    }

    // 4. C++ vektorunu ONNX Tensorune cevir
    std::vector<int64_t> input_shape = {1, 3, 224, 224};
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_ort = Ort::Value::CreateTensor<float>(
        mem_info, input_tensor.data(), input_tensor.size(), input_shape.data(), input_shape.size()
    );

    const char* input_names[] = {"input"};
    const char* output_names[] = {"output"};

    // 5. Isinma (Warmup) - Ilk acilis gecikmesini olcume katmamak icin
    for (int i = 0; i < 3; ++i) {
        session.Run(Ort::RunOptions{nullptr}, input_names, &input_ort, 1, output_names, 1);
    }

    // 6. Benchmark (50 tekrar ile ortalama hiz olcumu)
    auto start = std::chrono::high_resolution_clock::now();
    std::vector<Ort::Value> outputs;
    for (int i = 0; i < 50; ++i) {
        outputs = session.Run(Ort::RunOptions{nullptr}, input_names, &input_ort, 1, output_names, 1);
    }
    auto end = std::chrono::high_resolution_clock::now();

    // 7. Sonuc ve istatistikleri hesapla (Postprocess)
    double avg_ms = std::chrono::duration<double, std::milli>(end - start).count() / 50.0;
    float* scores = outputs[0].GetTensorMutableData<float>();
    int best_class = std::max_element(scores, scores + 1000) - scores;

    std::vector<std::string> labels;
    std::ifstream label_file("../models/imagenet_classes.txt");
    std::string line;
    while (std::getline(label_file, line)) {
        labels.push_back(line);
    }
    std::string class_name = (best_class < (int)labels.size()) ? labels[best_class] : "Bilinmiyor";

    std::cout << "Model: " << argv[1] << "\n";
    std::cout << "Tahmin: " << class_name << " (ID: " << best_class << ")\n";
    std::cout << "Ortalama Sure: " << avg_ms << " ms (" << (1000.0 / avg_ms) << " FPS)\n";

    return 0;
}