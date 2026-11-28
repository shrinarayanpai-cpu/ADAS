#ifndef CAMERA_H
#define CAMERA_H

#include <opencv2/opencv.hpp>

class Camera
{
private:
    cv::VideoCapture cap;

public:
    bool openCamera();
    bool getFrame(cv::Mat &frame);
    void releaseCamera();
};

#endif