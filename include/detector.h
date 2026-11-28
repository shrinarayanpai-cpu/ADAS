
#ifndef DETECTOR_H
#define DETECTOR_H

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <string>

class Detector
{
private:
    cv::dnn::Net net;

public:
    bool loadModel(const std::string &modelPath);
    void detect(cv::Mat &frame);
};

#endif
