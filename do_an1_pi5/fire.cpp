#include <opencv2/opencv.hpp>
#include <ncnn/net.h>
#include <ncnn/vulkan.hpp>
#include <iostream>
#include <iomanip>
#include <chrono>

struct Detection {
    cv::Rect rect;
    float conf;
};

class FireDetector {
private:
    ncnn::Net net;
    int target_size = 416;
    float conf_thres = 0.3f;
    float nms_thres = 0.45f;

public:
    bool init(const char* param, const char* model) {
        auto vkdev = ncnn::get_gpu_device();
        net.opt.use_vulkan_compute = vkdev != nullptr;
        net.opt.num_threads = 4;
        if (vkdev) {
            net.opt.blob_vkallocator = &vkdev->acquire_blob_allocator();
            net.opt.staging_vkallocator = &vkdev->acquire_staging_allocator();
        }
        
        net.opt.use_fp16_storage = true;
        return net.load_param(param) == 0 && net.load_model(model) == 0;
    }
    
    std::vector<Detection> detect(const cv::Mat& bgr) {
        int w = bgr.cols, h = bgr.rows;
        float scale = 1.f * target_size / std::min(w, h);
        int rw = w * scale, rh = h * scale;
        
        ncnn::Mat in = ncnn::Mat::from_pixels_resize(
            bgr.data, ncnn::Mat::PIXEL_BGR2RGB, w, h, rw, rh);
        
        int padw = (target_size - rw) / 2;
        int padh = (target_size - rh) / 2;
        ncnn::copy_make_border(in, in, padh, padh, padw, padw, 
                              ncnn::BORDER_CONSTANT, 114.f);
        
        const float norm_vals[3] = {1/255.f, 1/255.f, 1/255.f};
        in.substract_mean_normalize(nullptr, norm_vals);
        
        ncnn::Extractor ex = net.create_extractor();
        ncnn::Mat out;
        ex.input("images", in);
        ex.extract("output0", out);
        
        return decode(out, w, h, scale);
    }
    
private:
    std::vector<Detection> decode(const ncnn::Mat& out, int img_w, int img_h, float scale) {
        std::vector<Detection> dets;
        for (int i = 0; i < out.h; i++) {
            const float* values = out.row(i);
            float obj_conf = values[4];
            float cls_conf = values[5];  // Fire class 0
            float score = obj_conf * cls_conf;
            
            if (score > conf_thres) {
                float cx = values[0], cy = values[1];
                float bw = values[2], bh = values[3];
                
                float x = (cx - bw * 0.5f) / scale;
                float y = (cy - bh * 0.5f) / scale;
                float w = bw / scale;
                float h = bh / scale;
                
                dets.push_back({cv::Rect(x, y, w, h), score});
            }
        }
        nms_sorted_dets(dets, nms_thres);
        return dets;
    }
    
    static void nms_sorted_dets(std::vector<Detection>& dets, float nms_threshold) {
        std::sort(dets.begin(), dets.end(), 
                 [](const Detection& a, const Detection& b){ return a.conf > b.conf; });
        
        std::vector<int> picked;
        for (size_t i = 0; i < dets.size(); i++) {
            bool keep = true;
            for (int j : picked) {
                float iou = compute_iou(dets[i].rect, dets[j].rect);
                if (iou > nms_threshold) {
                    keep = false;
                    break;
                }
            }
            if (keep) picked.push_back(i);
        }
        
        std::vector<Detection> result;
        for (int i : picked) result.push_back(dets[i]);
        dets = result;
    }
    
    static float compute_iou(const cv::Rect& a, const cv::Rect& b) {
        cv::Rect inter = a & b;
        if (inter.area() == 0) return 0;
        return inter.area() / (a.area() + b.area() - inter.area());
    }
};

int main() {
    std::cout << "🔥 Pi5 NCNN Fire Detector Starting..." << std::endl;
    
    FireDetector detector;
    if (!detector.init("/home/pi5/do_an1/best.ncnn_model/best.ncnn.param",
                      "/home/pi5/do_an1/best.ncnn_model/best.ncnn.bin")) {
        std::cerr << "❌ Model load failed!" << std::endl;
        return -1;
    }
    
    std::cout << "✅ Vulkan: " << (detector.net.opt.use_vulkan_compute ? "ON" : "OFF") << std::endl;
    
    cv::VideoCapture cap(0);
    if (!cap.isOpened()) {
        std::cerr << "❌ Camera failed!" << std::endl;
        return -1;
    }
    
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720);
    cap.set(cv::CAP_PROP_FPS, 30);
    
    cv::namedWindow("Pi5 Fire Detection", cv::WINDOW_AUTOSIZE);
    
    auto total_time = 0.0;
    int frame_cnt = 0;
    
    while (true) {
        cv::Mat frame;
        if (!cap.read(frame)) break;
        
        auto t1 = std::chrono::high_resolution_clock::now();
        
        auto detections = detector.detect(frame);
        bool has_fire = !detections.empty();
        
        auto t2 = std::chrono::high_resolution_clock::now();
        double infer_ms = std::chrono::duration<double, std::milli>(t2-t1).count();
        total_time += infer_ms;
        frame_cnt++;
        
        // Draw
        for (const auto& det : detections) {
            cv::rectangle(frame, det.rect, cv::Scalar(0, 0, 255), 3);
            std::string text = "Fire: " + std::to_string(det.conf).substr(0, 4);
            cv::putText(frame, text, {det.rect.x, det.rect.y - 10},
                       cv::FONT_HERSHEY_SIMPLEX, 0.7, {255, 255, 255}, 2);
        }
        
        // Stats
        float fps = 1000.0f / (total_time / frame_cnt);
        cv::putText(frame, "FPS: " + std::to_string((int)fps), 
                   {10, 30}, cv::FONT_HERSHEY_SIMPLEX, 0.8, {0, 255, 0}, 2);
        
        if (has_fire) {
            cv::putText(frame, "🚨 FIRE DETECTED!", 
                       {10, 70}, cv::FONT_HERSHEY_SIMPLEX, 1.2, {0, 0, 255}, 3);
            std::cout << "\a🚨 FIRE! " << detections.size() << " objects, " 
                      << fps << " FPS" << std::endl;
        }
        
        cv::imshow("Pi5 Fire Detection", frame);
        
        char key = cv::waitKey(1);
        if (key == 27 || key == 'q') break;  // ESC/Q
    }
    
    return 0;
}
