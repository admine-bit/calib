#include <opencv2/opencv.hpp>
#include <opencv2/features2d.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <filesystem>

namespace fs = std::filesystem;

class CircleGridCalibrator {
private:
    cv::Size patternSize;        // 圆点数量 (列, 行)
    float circleDistance;        // 圆心距离（毫米）
    std::vector<cv::Mat> images; // 存储所有图像
    
public:
    CircleGridCalibrator(cv::Size pattern, float distance) 
        : patternSize(pattern), circleDistance(distance) {}
    
    // 加载标定图像
    bool loadImages(const std::string& path) {
        std::vector<std::string> imagePaths;
        
        // 遍历目录中的所有jpg和png文件
        for (const auto& entry : fs::directory_iterator(path)) {
            std::string ext = entry.path().extension().string();
            if (ext == ".jpg" || ext == ".png" || ext == ".bmp") {
                imagePaths.push_back(entry.path().string());
            }
        }
        
        if (imagePaths.empty()) {
            std::cerr << "错误: 在路径 " << path << " 中没有找到图片" << std::endl;
            return false;
        }
        
        std::cout << "找到 " << imagePaths.size() << " 张图片" << std::endl;
        
        // 读取所有图片
        for (const auto& imgPath : imagePaths) {
            cv::Mat img = cv::imread(imgPath);
            if (img.empty()) {
                std::cerr << "警告: 无法读取图片 " << imgPath << std::endl;
                continue;
            }
            images.push_back(img);
        }
        
        return !images.empty();
    }
    
    // 执行标定
    bool calibrate(cv::Mat& cameraMatrix, cv::Mat& distCoeffs) {
        // 准备世界坐标系中的点
        std::vector<cv::Point3f> worldPoints;
        for (int i = 0; i < patternSize.height; i++) {
            for (int j = 0; j < patternSize.width; j++) {
                worldPoints.push_back(cv::Point3f(j * circleDistance, i * circleDistance, 0));
            }
        }
        
        // 存储所有图像中的点
        std::vector<std::vector<cv::Point3f>> objectPoints;
        std::vector<std::vector<cv::Point2f>> imagePoints;
        
        // 创建Blob检测器参数
        cv::SimpleBlobDetector::Params params;
        params.filterByArea = true;
        params.minArea = 100;
        params.maxArea = 5000;
        params.filterByCircularity = true;
        params.minCircularity = 0.7;
        params.filterByConvexity = true;
        params.minConvexity = 0.8;
        params.filterByInertia = true;
        params.minInertiaRatio = 0.5;
        
        cv::Ptr<cv::SimpleBlobDetector> blobDetector = cv::SimpleBlobDetector::create(params);
        
        // 设置检测参数
        int flags = cv::CALIB_CB_SYMMETRIC_GRID;  // 对称网格
        // int flags = cv::CALIB_CB_ASYMMETRIC_GRID; // 非对称网格
        
        cv::Size imageSize;
        int validImages = 0;
        
        std::cout << "开始检测圆点网格..." << std::endl;
        
        // 处理每张图片
        for (size_t i = 0; i < images.size(); i++) {
            cv::Mat gray;
            cv::cvtColor(images[i], gray, cv::COLOR_BGR2GRAY);
            
            if (i == 0) {
                imageSize = gray.size();
            }
            
            // 查找圆点网格
            std::vector<cv::Point2f> centers;
            bool found = cv::findCirclesGrid(gray, patternSize, centers, flags, blobDetector);
            
            if (found) {
                std::cout << "图片 " << i+1 << ": 成功找到圆点网格" << std::endl;
                validImages++;
                
                objectPoints.push_back(worldPoints);
                imagePoints.push_back(centers);
                
                // 绘制并保存检测结果
                cv::Mat imgWithCircles;
                cv::drawChessboardCorners(images[i].clone(), patternSize, centers, found);
                
                std::string outputPath = "detected_" + std::to_string(i) + ".jpg";
                cv::imwrite(outputPath, images[i]);
                std::cout << "  已保存标记图片: " << outputPath << std::endl;
            } else {
                std::cout << "图片 " << i+1 << ": 未找到圆点网格" << std::endl;
            }
        }
        
        if (validImages < 3) {
            std::cerr << "错误: 只有 " << validImages << " 张图片有效，至少需要3张" << std::endl;
            return false;
        }
        
        std::cout << "\n成功检测到 " << validImages << " 张有效图片" << std::endl;
        std::cout << "开始相机标定..." << std::endl;
        
        // 相机标定
        std::vector<cv::Mat> rvecs, tvecs;
        double ret = cv::calibrateCamera(objectPoints, imagePoints, imageSize,
                                         cameraMatrix, distCoeffs, rvecs, tvecs);
        
        // 打印结果
        std::cout << "\n标定完成!" << std::endl;
        std::cout << "重投影误差: " << ret << std::endl;
        std::cout << "\n相机内参矩阵:" << std::endl;
        std::cout << cameraMatrix << std::endl;
        std::cout << "\n畸变系数:" << std::endl;
        std::cout << distCoeffs << std::endl;
        
        // 计算每张图片的重投影误差
        std::cout << "\n计算每张图片的重投影误差:" << std::endl;
        double totalError = 0;
        for (size_t i = 0; i < objectPoints.size(); i++) {
            std::vector<cv::Point2f> projectedPoints;
            cv::projectPoints(objectPoints[i], rvecs[i], tvecs[i], 
                             cameraMatrix, distCoeffs, projectedPoints);
            
            double error = cv::norm(imagePoints[i], projectedPoints, cv::NORM_L2) / projectedPoints.size();
            totalError += error;
            std::cout << "  图片 " << i+1 << " 的平均重投影误差: " << error << " 像素" << std::endl;
        }
        std::cout << "\n所有图片的平均重投影误差: " << totalError / objectPoints.size() << " 像素" << std::endl;
        
        return true;
    }
    
    // 畸变矫正
    cv::Mat undistortImage(const cv::Mat& image, const cv::Mat& cameraMatrix, 
                           const cv::Mat& distCoeffs) {
        cv::Mat undistorted;
        cv::undistort(image, undistorted, cameraMatrix, distCoeffs);
        return undistorted;
    }
};

int main() {
    // 设置标定板参数
    cv::Size patternSize(7, 7);  // 圆点数量 (列, 行)
    float circleDistance = 20.0f; // 圆心距离（毫米）
    
    // 创建标定器
    CircleGridCalibrator calibrator(patternSize, circleDistance);
    
    // 加载标定图像
    if (!calibrator.loadImages("./calib_images/")) {
        return -1;
    }
    
    // 执行标定
    cv::Mat cameraMatrix, distCoeffs;
    if (calibrator.calibrate(cameraMatrix, distCoeffs)) {
        // 保存标定结果
        cv::FileStorage fs("calibration_results.yml", cv::FileStorage::WRITE);
        fs << "camera_matrix" << cameraMatrix;
        fs << "distortion_coefficients" << distCoeffs;
        fs.release();
        std::cout << "\n标定结果已保存到 calibration_results.yml" << std::endl;
        
        // 测试畸变矫正
        cv::Mat testImage = cv::imread("./calib_images/test.jpg");
        if (!testImage.empty()) {
            cv::Mat undistorted = calibrator.undistortImage(testImage, cameraMatrix, distCoeffs);
            cv::imwrite("undistorted_test.jpg", undistorted);
            std::cout << "矫正后的图像已保存到 undistorted_test.jpg" << std::endl;
        }
    }
    
    return 0;
}