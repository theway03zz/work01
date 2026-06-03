#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>
#include <opencv2/freetype.hpp>

#include "rknn_api.h"

namespace fs = std::filesystem;

struct Detection {
    float x1, y1, x2, y2;
    float score;
    float landmarks[8];
    int cls;
};

struct LetterBoxInfo {
    float r;
    int left;
    int top;
};

struct RecResult {
    std::string plate_no;
    std::string plate_color;
};

struct AppConfig {
    std::string det_model = "../../rknn/plate_detect_raw_int8.rknn";
    std::string rec_model = "../../rknn/plate_rec_color_int8_fix.rknn";
    std::string image_path = "../../imgs/test.jpg";
    std::string output_dir = "../../result_cpp";
    std::string font_path;
    float conf_thresh = 0.3f;
    float iou_thresh = 0.5f;
};

static constexpr int INPUT_W = 640;
static constexpr int INPUT_H = 640;
static constexpr int NO = 15;
static constexpr int REC_T = 21;
static constexpr int REC_C = 78;

static const float STRIDES[3] = {8.0f, 16.0f, 32.0f};

static const float ANCHORS[3][3][2] = {
    {{4, 5}, {8, 10}, {13, 16}},
    {{23, 29}, {43, 55}, {73, 105}},
    {{146, 217}, {231, 300}, {335, 433}}
};

static const char* PLATE_COLORS[] = {
    u8"黑色", u8"蓝色", u8"绿色", u8"白色", u8"黄色"
};

static double now_ms() {
    return static_cast<double>(cv::getTickCount()) * 1000.0 / cv::getTickFrequency();
}

static const std::vector<std::string>& get_char_table() {
    static const std::vector<std::string> table = {
        "#",
        u8"京", u8"沪", u8"津", u8"渝", u8"冀", u8"晋", u8"蒙", u8"辽",
        u8"吉", u8"黑", u8"苏", u8"浙", u8"皖", u8"闽", u8"赣", u8"鲁",
        u8"豫", u8"鄂", u8"湘", u8"粤", u8"桂", u8"琼", u8"川", u8"贵",
        u8"云", u8"藏", u8"陕", u8"甘", u8"青", u8"宁", u8"新",
        u8"学", u8"警", u8"港", u8"澳", u8"挂", u8"使", u8"领", u8"民",
        u8"航", u8"危",
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        "A", "B", "C", "D", "E", "F", "G", "H", "J", "K",
        "L", "M", "N", "P", "Q", "R", "S", "T", "U", "V",
        "W", "X", "Y", "Z",
        u8"险", u8"品"
    };
    return table;
}

static std::vector<std::string> candidate_font_paths() {
    return {
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    };
}

static bool is_image_file(const fs::path& path) {
    if (!path.has_extension()) {
        return false;
    }
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".webp";
}

static std::vector<fs::path> collect_input_images(const std::string& image_path) {
    fs::path input(image_path);
    std::vector<fs::path> images;
    if (!fs::exists(input)) {
        throw std::runtime_error("input path does not exist: " + image_path);
    }

    if (fs::is_regular_file(input)) {
        if (!is_image_file(input)) {
            throw std::runtime_error("input file is not a supported image: " + image_path);
        }
        images.push_back(input);
        return images;
    }

    if (!fs::is_directory(input)) {
        throw std::runtime_error("input path is neither file nor directory: " + image_path);
    }

    for (const auto& entry : fs::directory_iterator(input)) {
        if (entry.is_regular_file() && is_image_file(entry.path())) {
            images.push_back(entry.path());
        }
    }
    std::sort(images.begin(), images.end());
    if (images.empty()) {
        throw std::runtime_error("no supported images found in directory: " + image_path);
    }
    return images;
}

static std::vector<unsigned char> read_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("failed to open: " + path);
    }
    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<unsigned char> buf(static_cast<size_t>(size));
    if (!file.read(reinterpret_cast<char*>(buf.data()), size)) {
        throw std::runtime_error("failed to read: " + path);
    }
    return buf;
}

static float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static cv::Mat do_letterbox(const cv::Mat& src, LetterBoxInfo& info) {
    int h = src.rows;
    int w = src.cols;
    float r = std::min(static_cast<float>(INPUT_H) / h, static_cast<float>(INPUT_W) / w);
    int new_h = static_cast<int>(h * r);
    int new_w = static_cast<int>(w * r);
    int top = (INPUT_H - new_h) / 2;
    int left = (INPUT_W - new_w) / 2;
    int bottom = INPUT_H - new_h - top;
    int right = INPUT_W - new_w - left;

    cv::Mat resized;
    cv::Mat out;
    cv::resize(src, resized, cv::Size(new_w, new_h));
    cv::copyMakeBorder(resized, out, top, bottom, left, right, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

    info.r = r;
    info.left = left;
    info.top = top;
    return out;
}

static float iou_of(const Detection& a, const Detection& b) {
    float x1 = std::max(a.x1, b.x1);
    float y1 = std::max(a.y1, b.y1);
    float x2 = std::min(a.x2, b.x2);
    float y2 = std::min(a.y2, b.y2);
    float w = std::max(0.0f, x2 - x1);
    float h = std::max(0.0f, y2 - y1);
    float inter = w * h;
    float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    return inter / (area_a + area_b - inter + 1e-6f);
}

static std::vector<Detection> do_nms(std::vector<Detection>& dets, float thresh) {
    std::sort(dets.begin(), dets.end(), [](const Detection& a, const Detection& b) {
        return a.score > b.score;
    });

    std::vector<Detection> keep;
    std::vector<int> removed(dets.size(), 0);
    for (size_t i = 0; i < dets.size(); ++i) {
        if (removed[i]) {
            continue;
        }
        keep.push_back(dets[i]);
        for (size_t j = i + 1; j < dets.size(); ++j) {
            if (!removed[j] && iou_of(dets[i], dets[j]) > thresh) {
                removed[j] = 1;
            }
        }
    }
    return keep;
}

static void restore_to_original(Detection& d, const LetterBoxInfo& lb, int w, int h) {
    d.x1 = std::clamp((d.x1 - lb.left) / lb.r, 0.0f, static_cast<float>(w - 1));
    d.x2 = std::clamp((d.x2 - lb.left) / lb.r, 0.0f, static_cast<float>(w - 1));
    d.y1 = std::clamp((d.y1 - lb.top) / lb.r, 0.0f, static_cast<float>(h - 1));
    d.y2 = std::clamp((d.y2 - lb.top) / lb.r, 0.0f, static_cast<float>(h - 1));
    for (int i = 0; i < 4; ++i) {
        d.landmarks[i * 2] = std::clamp((d.landmarks[i * 2] - lb.left) / lb.r, 0.0f, static_cast<float>(w - 1));
        d.landmarks[i * 2 + 1] =
            std::clamp((d.landmarks[i * 2 + 1] - lb.top) / lb.r, 0.0f, static_cast<float>(h - 1));
    }
}

static void decode_one_head(const float* pred, int head_idx, int ny, int nx, float conf_thresh, std::vector<Detection>& out) {
    float stride = STRIDES[head_idx];
    for (int a = 0; a < 3; ++a) {
        float aw = ANCHORS[head_idx][a][0];
        float ah = ANCHORS[head_idx][a][1];
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                int base = ((a * ny + y) * nx + x) * NO;
                float obj = sigmoid_f(pred[base + 4]);
                float c0 = sigmoid_f(pred[base + 13]);
                float c1 = sigmoid_f(pred[base + 14]);
                float score = obj * std::max(c0, c1);
                if (score < conf_thresh) {
                    continue;
                }

                Detection d;
                float bx = (sigmoid_f(pred[base + 0]) * 2.0f - 0.5f + x) * stride;
                float by = (sigmoid_f(pred[base + 1]) * 2.0f - 0.5f + y) * stride;
                float bw = std::pow(sigmoid_f(pred[base + 2]) * 2.0f, 2.0f) * aw;
                float bh = std::pow(sigmoid_f(pred[base + 3]) * 2.0f, 2.0f) * ah;

                d.x1 = bx - bw / 2.0f;
                d.y1 = by - bh / 2.0f;
                d.x2 = bx + bw / 2.0f;
                d.y2 = by + bh / 2.0f;
                d.score = score;
                d.cls = c0 > c1 ? 0 : 1;

                for (int k = 0; k < 4; ++k) {
                    d.landmarks[k * 2] = pred[base + 5 + k * 2] * aw + x * stride;
                    d.landmarks[k * 2 + 1] = pred[base + 6 + k * 2] * ah + y * stride;
                }
                out.push_back(d);
            }
        }
    }
}

static void decode_infer_py_style(const float* pred, int dim1, int dim2, float conf_thresh, std::vector<Detection>& out) {
    int num_boxes = 0;
    bool layout_n_15 = false;
    bool layout_15_n = false;

    if (dim2 == NO) {
        num_boxes = dim1;
        layout_n_15 = true;
    } else if (dim1 == NO) {
        num_boxes = dim2;
        layout_15_n = true;
    } else {
        std::cerr << "unsupported detect output shape: [1, " << dim1 << ", " << dim2 << "]" << std::endl;
        return;
    }

    auto value_at = [&](int box_idx, int channel_idx) -> float {
        if (layout_n_15) {
            return pred[box_idx * NO + channel_idx];
        }
        return pred[channel_idx * num_boxes + box_idx];
    };

    for (int i = 0; i < num_boxes; ++i) {
        float obj = value_at(i, 4);
        if (obj <= conf_thresh) {
            continue;
        }

        float cls0 = value_at(i, 13) * obj;
        float cls1 = value_at(i, 14) * obj;
        Detection d;
        d.cls = cls0 > cls1 ? 0 : 1;
        d.score = std::max(cls0, cls1);

        float cx = value_at(i, 0);
        float cy = value_at(i, 1);
        float bw = value_at(i, 2);
        float bh = value_at(i, 3);
        d.x1 = cx - bw / 2.0f;
        d.y1 = cy - bh / 2.0f;
        d.x2 = cx + bw / 2.0f;
        d.y2 = cy + bh / 2.0f;
        for (int k = 0; k < 4; ++k) {
            d.landmarks[k * 2] = value_at(i, 5 + k * 2);
            d.landmarks[k * 2 + 1] = value_at(i, 6 + k * 2);
        }
        out.push_back(d);
    }
}

static std::vector<cv::Point2f> order_points(const float* lm) {
    std::vector<cv::Point2f> pts = {{lm[0], lm[1]}, {lm[2], lm[3]}, {lm[4], lm[5]}, {lm[6], lm[7]}};
    std::vector<cv::Point2f> rect(4);

    auto sum_f = [](const cv::Point2f& p) { return p.x + p.y; };
    auto diff_f = [](const cv::Point2f& p) { return p.y - p.x; };

    rect[0] = *std::min_element(pts.begin(), pts.end(), [&](const cv::Point2f& a, const cv::Point2f& b) {
        return sum_f(a) < sum_f(b);
    });
    rect[2] = *std::max_element(pts.begin(), pts.end(), [&](const cv::Point2f& a, const cv::Point2f& b) {
        return sum_f(a) < sum_f(b);
    });
    rect[1] = *std::min_element(pts.begin(), pts.end(), [&](const cv::Point2f& a, const cv::Point2f& b) {
        return diff_f(a) < diff_f(b);
    });
    rect[3] = *std::max_element(pts.begin(), pts.end(), [&](const cv::Point2f& a, const cv::Point2f& b) {
        return diff_f(a) < diff_f(b);
    });
    return rect;
}

static cv::Mat four_point_transform(const cv::Mat& img, const float* lm) {
    std::vector<cv::Point2f> rect = order_points(lm);
    float wA = std::hypot(rect[2].x - rect[3].x, rect[2].y - rect[3].y);
    float wB = std::hypot(rect[1].x - rect[0].x, rect[1].y - rect[0].y);
    int maxW = static_cast<int>(std::max(wA, wB));
    float hA = std::hypot(rect[1].x - rect[2].x, rect[1].y - rect[2].y);
    float hB = std::hypot(rect[0].x - rect[3].x, rect[0].y - rect[3].y);
    int maxH = static_cast<int>(std::max(hA, hB));
    if (maxW <= 0 || maxH <= 0) {
        return cv::Mat();
    }
    std::vector<cv::Point2f> dst = {
        {0.0f, 0.0f},
        {static_cast<float>(maxW - 1), 0.0f},
        {static_cast<float>(maxW - 1), static_cast<float>(maxH - 1)},
        {0.0f, static_cast<float>(maxH - 1)}
    };
    cv::Mat M = cv::getPerspectiveTransform(rect, dst);
    cv::Mat warped;
    cv::warpPerspective(img, warped, M, cv::Size(maxW, maxH));
    return warped;
}

static cv::Mat get_split_merge(const cv::Mat& img) {
    int h = img.rows;
    int w = img.cols;
    int upper_h = static_cast<int>(5.0 / 12.0 * h);
    int lower_y = static_cast<int>(1.0 / 3.0 * h);
    cv::Mat upper = img(cv::Rect(0, 0, w, upper_h));
    cv::Mat lower = img(cv::Rect(0, lower_y, w, h - lower_y));
    cv::Mat upper_resized;
    cv::resize(upper, upper_resized, cv::Size(lower.cols, lower.rows));
    cv::Mat merged;
    cv::hconcat(upper_resized, lower, merged);
    return merged;
}

static RecResult recognize_plate(rknn_context rec_ctx, const cv::Mat& roi, const std::vector<std::string>& char_table) {
    RecResult result;
    cv::Mat resized;
    cv::resize(roi, resized, cv::Size(168, 48));
    if (!resized.isContinuous()) {
        resized = resized.clone();
    }

    rknn_input input;
    std::memset(&input, 0, sizeof(input));
    input.index = 0;
    input.type = RKNN_TENSOR_UINT8;
    input.fmt = RKNN_TENSOR_NHWC;
    input.size = resized.total() * resized.elemSize();
    input.buf = resized.data;
    input.pass_through = 0;

    int ret = rknn_inputs_set(rec_ctx, 1, &input);
    if (ret < 0) {
        result.plate_no = "ERR_SET";
        result.plate_color = "unknown";
        return result;
    }
    ret = rknn_run(rec_ctx, nullptr);
    if (ret < 0) {
        result.plate_no = "ERR_RUN";
        result.plate_color = "unknown";
        return result;
    }

    rknn_output outputs[2];
    std::memset(outputs, 0, sizeof(outputs));
    outputs[0].index = 0;
    outputs[0].want_float = 1;
    outputs[1].index = 1;
    outputs[1].want_float = 1;
    ret = rknn_outputs_get(rec_ctx, 2, outputs, nullptr);
    if (ret < 0) {
        result.plate_no = "ERR_GET";
        result.plate_color = "unknown";
        return result;
    }

    float* plate_data = static_cast<float*>(outputs[0].buf);
    int prev = 0;
    for (int t = 0; t < REC_T; ++t) {
        int best_idx = 0;
        float best_val = plate_data[t * REC_C];
        for (int c = 1; c < REC_C; ++c) {
            float v = plate_data[t * REC_C + c];
            if (v > best_val) {
                best_val = v;
                best_idx = c;
            }
        }
        if (best_idx != 0 && best_idx != prev && best_idx < static_cast<int>(char_table.size())) {
            result.plate_no += char_table[best_idx];
        }
        prev = best_idx;
    }

    float* color_data = static_cast<float*>(outputs[1].buf);
    int best_color = 0;
    for (int c = 1; c < 5; ++c) {
        if (color_data[c] > color_data[best_color]) {
            best_color = c;
        }
    }
    result.plate_color = PLATE_COLORS[best_color];
    rknn_outputs_release(rec_ctx, 2, outputs);
    return result;
}

static void print_usage(const char* exe) {
    std::cout << "usage: " << exe
              << " [--det_model path] [--rec_model path] [--image file_or_dir] [--output dir] [--font path] [--conf 0.3] [--iou 0.5]"
              << std::endl;
}

static AppConfig parse_args(int argc, char** argv) {
    AppConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_value = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("missing value for " + name);
            }
            return argv[++i];
        };
        if (arg == "--det_model") {
            cfg.det_model = need_value(arg);
        } else if (arg == "--rec_model") {
            cfg.rec_model = need_value(arg);
        } else if (arg == "--image") {
            cfg.image_path = need_value(arg);
        } else if (arg == "--output") {
            cfg.output_dir = need_value(arg);
        } else if (arg == "--font") {
            cfg.font_path = need_value(arg);
        } else if (arg == "--conf") {
            cfg.conf_thresh = std::stof(need_value(arg));
        } else if (arg == "--iou") {
            cfg.iou_thresh = std::stof(need_value(arg));
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }
    return cfg;
}

static cv::Ptr<cv::freetype::FreeType2> try_load_font(const std::string& requested_path, std::string* loaded_path) {
    auto try_one = [&](const std::string& path) -> cv::Ptr<cv::freetype::FreeType2> {
        if (path.empty() || !fs::exists(path)) {
            return {};
        }
        try {
            auto ft2 = cv::freetype::createFreeType2();
            ft2->loadFontData(path, 0);
            if (loaded_path) {
                *loaded_path = path;
            }
            return ft2;
        } catch (...) {
            return {};
        }
    };

    if (!requested_path.empty()) {
        return try_one(requested_path);
    }
    for (const auto& path : candidate_font_paths()) {
        auto ft2 = try_one(path);
        if (ft2) {
            return ft2;
        }
    }
    return {};
}

int main(int argc, char** argv) {
    AppConfig cfg;
    try {
        cfg = parse_args(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        print_usage(argv[0]);
        return 1;
    }

    std::cout << "detect model: " << cfg.det_model << std::endl;
    std::cout << "rec model: " << cfg.rec_model << std::endl;
    std::cout << "image: " << cfg.image_path << std::endl;
    std::cout << "output: " << cfg.output_dir << std::endl;
    std::cout << "conf: " << cfg.conf_thresh << " iou: " << cfg.iou_thresh << std::endl;

    try {
        fs::create_directories(cfg.output_dir);
    } catch (const std::exception& e) {
        std::cerr << "failed to create output dir: " << e.what() << std::endl;
        return 1;
    }

    const auto& char_table = get_char_table();
    std::string font_loaded_path;
    auto ft2 = try_load_font(cfg.font_path, &font_loaded_path);
    if (ft2) {
        std::cout << "font loaded: " << font_loaded_path << std::endl;
    } else {
        std::cout << "font not loaded, drawing without freetype text" << std::endl;
    }

    std::vector<fs::path> image_list;
    try {
        image_list = collect_input_images(cfg.image_path);
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    std::cout << "image count: " << image_list.size() << std::endl;

    double app_t0 = now_ms();
    double det_load_t0 = now_ms();
    std::vector<unsigned char> det_data = read_file(cfg.det_model);
    rknn_context det_ctx = 0;
    int ret = rknn_init(&det_ctx, det_data.data(), det_data.size(), 0, nullptr);
    double det_model_load_ms = now_ms() - det_load_t0;
    if (ret < 0) {
        std::cerr << "det rknn_init failed, ret=" << ret << std::endl;
        return 1;
    }

    rknn_input_output_num det_io;
    std::memset(&det_io, 0, sizeof(det_io));
    rknn_query(det_ctx, RKNN_QUERY_IN_OUT_NUM, &det_io, sizeof(det_io));
    std::vector<rknn_tensor_attr> det_out_attrs(det_io.n_output);
    for (uint32_t i = 0; i < det_io.n_output; ++i) {
        std::memset(&det_out_attrs[i], 0, sizeof(rknn_tensor_attr));
        det_out_attrs[i].index = i;
        rknn_query(det_ctx, RKNN_QUERY_OUTPUT_ATTR, &det_out_attrs[i], sizeof(rknn_tensor_attr));
    }

    double rec_load_t0 = now_ms();
    std::vector<unsigned char> rec_data = read_file(cfg.rec_model);
    rknn_context rec_ctx = 0;
    ret = rknn_init(&rec_ctx, rec_data.data(), rec_data.size(), 0, nullptr);
    double rec_model_load_ms = now_ms() - rec_load_t0;
    if (ret < 0) {
        std::cerr << "rec rknn_init failed, ret=" << ret << std::endl;
        rknn_destroy(det_ctx);
        return 1;
    }

    std::vector<cv::Scalar> colors = {
        cv::Scalar(255, 0, 0),
        cv::Scalar(0, 255, 0),
        cv::Scalar(0, 0, 255),
        cv::Scalar(255, 255, 0)
    };

    for (size_t img_idx = 0; img_idx < image_list.size(); ++img_idx) {
        const fs::path& image_file = image_list[img_idx];
        std::string stem = image_file.stem().string();
        std::cout << "[" << (img_idx + 1) << "/" << image_list.size() << "] " << image_file.string() << std::endl;

        double image_total_t0 = now_ms();
        double read_t0 = now_ms();
        cv::Mat img = cv::imread(image_file.string());
        double read_image_ms = now_ms() - read_t0;
        if (img.empty()) {
            std::cerr << "read image failed: " << image_file.string() << std::endl;
            continue;
        }

        double det_pre_t0 = now_ms();
        LetterBoxInfo lb;
        cv::Mat padded = do_letterbox(img, lb);
        cv::Mat rgb;
        cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);
        if (!rgb.isContinuous()) {
            rgb = rgb.clone();
        }
        double det_preprocess_ms = now_ms() - det_pre_t0;

        rknn_input input;
        std::memset(&input, 0, sizeof(input));
        input.index = 0;
        input.type = RKNN_TENSOR_UINT8;
        input.fmt = RKNN_TENSOR_NHWC;
        input.size = rgb.total() * rgb.elemSize();
        input.buf = rgb.data;
        input.pass_through = 0;

        double det_input_set_t0 = now_ms();
        ret = rknn_inputs_set(det_ctx, 1, &input);
        double det_input_set_ms = now_ms() - det_input_set_t0;
        if (ret < 0) {
            std::cerr << "det rknn_inputs_set failed, ret=" << ret << std::endl;
            rknn_destroy(det_ctx);
            rknn_destroy(rec_ctx);
            return 1;
        }

        double det_run_t0 = now_ms();
        ret = rknn_run(det_ctx, nullptr);
        double det_ms = now_ms() - det_run_t0;
        if (ret < 0) {
            std::cerr << "det rknn_run failed, ret=" << ret << std::endl;
            rknn_destroy(det_ctx);
            rknn_destroy(rec_ctx);
            return 1;
        }

        std::vector<rknn_output> det_outputs(det_io.n_output);
        std::memset(det_outputs.data(), 0, sizeof(rknn_output) * det_io.n_output);
        for (uint32_t i = 0; i < det_io.n_output; ++i) {
            det_outputs[i].index = i;
            det_outputs[i].want_float = 1;
        }

        double det_output_get_t0 = now_ms();
        ret = rknn_outputs_get(det_ctx, det_io.n_output, det_outputs.data(), nullptr);
        double det_output_get_ms = now_ms() - det_output_get_t0;
        if (ret < 0) {
            std::cerr << "det rknn_outputs_get failed, ret=" << ret << std::endl;
            rknn_destroy(det_ctx);
            rknn_destroy(rec_ctx);
            return 1;
        }

        double det_post_t0 = now_ms();
        std::vector<Detection> decoded;
        if (det_io.n_output == 3) {
            for (uint32_t i = 0; i < det_io.n_output; ++i) {
                float* data = static_cast<float*>(det_outputs[i].buf);
                int ny = det_out_attrs[i].dims[2];
                int nx = det_out_attrs[i].dims[3];
                decode_one_head(data, static_cast<int>(i), ny, nx, cfg.conf_thresh, decoded);
            }
        } else if (det_io.n_output == 1) {
            float* data = static_cast<float*>(det_outputs[0].buf);
            int dim1 = det_out_attrs[0].dims[1];
            int dim2 = det_out_attrs[0].dims[2];
            decode_infer_py_style(data, dim1, dim2, cfg.conf_thresh, decoded);
        } else {
            std::cerr << "unsupported detect output count: " << det_io.n_output << std::endl;
            rknn_outputs_release(det_ctx, det_io.n_output, det_outputs.data());
            rknn_destroy(det_ctx);
            rknn_destroy(rec_ctx);
            return 1;
        }

        std::vector<Detection> kept = do_nms(decoded, cfg.iou_thresh);
        for (auto& d : kept) {
            restore_to_original(d, lb, img.cols, img.rows);
        }
        rknn_outputs_release(det_ctx, det_io.n_output, det_outputs.data());
        double det_postprocess_ms = now_ms() - det_post_t0;

        cv::Mat canvas = img.clone();
        double rec_total_ms = 0.0;
        double roi_crop_total_ms = 0.0;
        double draw_total_ms = 0.0;
        double roi_save_total_ms = 0.0;

        for (size_t i = 0; i < kept.size(); ++i) {
            Detection& d = kept[i];
            double roi_crop_t0 = now_ms();
            cv::Mat roi = four_point_transform(img, d.landmarks);
            if (roi.empty()) {
                std::cout << "roi empty, skip recognition" << std::endl;
                continue;
            }
            if (d.cls == 1) {
                roi = get_split_merge(roi);
            }
            roi_crop_total_ms += now_ms() - roi_crop_t0;

            double rec_t0 = now_ms();
            RecResult rr = recognize_plate(rec_ctx, roi, char_table);
            double rec_ms = now_ms() - rec_t0;
            rec_total_ms += rec_ms;

            std::cout << "plate[" << i << "]: " << rr.plate_no << " color=" << rr.plate_color
                      << " rec_time=" << rec_ms << " ms score=" << d.score << std::endl;

            double draw_t0 = now_ms();
            cv::rectangle(canvas, cv::Point(static_cast<int>(d.x1), static_cast<int>(d.y1)),
                          cv::Point(static_cast<int>(d.x2), static_cast<int>(d.y2)), cv::Scalar(255, 255, 0), 2);
            for (int k = 0; k < 4; ++k) {
                cv::circle(canvas,
                           cv::Point(static_cast<int>(d.landmarks[k * 2]), static_cast<int>(d.landmarks[k * 2 + 1])),
                           5, colors[k], -1);
            }

            std::string label = rr.plate_no + " " + rr.plate_color;
            int text_x = static_cast<int>(d.x1);
            int text_y = std::max(35, static_cast<int>(d.y1) - 10);
            if (ft2) {
                ft2->putText(canvas, label, cv::Point(text_x, text_y), 28, cv::Scalar(0, 255, 0), -1, cv::LINE_AA, true);
            } else {
                cv::putText(
                    canvas, label, cv::Point(text_x, text_y), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);
            }
            draw_total_ms += now_ms() - draw_t0;

            fs::path roi_path = fs::path(cfg.output_dir) / (stem + "_roi_" + std::to_string(i) + ".jpg");
            double roi_save_t0 = now_ms();
            cv::imwrite(roi_path.string(), roi);
            roi_save_total_ms += now_ms() - roi_save_t0;
        }

        fs::path result_path = fs::path(cfg.output_dir) / (stem + "_detect_result.jpg");
        double result_save_t0 = now_ms();
        cv::imwrite(result_path.string(), canvas);
        double result_save_ms = now_ms() - result_save_t0;
        double image_total_no_load_ms = now_ms() - image_total_t0;

        std::cout << "det count after nms: " << kept.size() << std::endl;
        std::cout << "timing(ms)"
                  << " read=" << read_image_ms
                  << " pre=" << det_preprocess_ms
                  << " input_set=" << det_input_set_ms
                  << " det=" << det_ms
                  << " output_get=" << det_output_get_ms
                  << " post=" << det_postprocess_ms
                  << " roi_crop=" << roi_crop_total_ms
                  << " rec=" << rec_total_ms
                  << " draw=" << draw_total_ms
                  << " roi_save=" << roi_save_total_ms
                  << " result_save=" << result_save_ms
                  << " total=" << image_total_no_load_ms
                  << std::endl;
        std::cout << "saved result: " << result_path.string() << std::endl;
    }

    double app_total_with_load_ms = now_ms() - app_t0;

    std::cout << "========== summary ==========" << std::endl;
    std::cout << "model load det:      " << det_model_load_ms << " ms" << std::endl;
    std::cout << "model load rec:      " << rec_model_load_ms << " ms" << std::endl;
    std::cout << "app total with load: " << app_total_with_load_ms << " ms" << std::endl;
    std::cout << "============================" << std::endl;

    rknn_destroy(det_ctx);
    rknn_destroy(rec_ctx);
    std::cout << "done" << std::endl;
    return 0;
}
