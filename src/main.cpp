
#include <iostream>
#include "camera.h"
#include "detector.h"
#include <opencv2/opencv.hpp>

int main()
{
    Camera camera;

    // Create Detector object
    Detector detector;

    // Load YOLO model
    if (!detector.loadModel("models/yolov8n.onnx"))
    {
        std::cout << "Error: Cannot load YOLO model!" << std::endl;
        return -1;
    }

    // Open video
    if (!camera.openCamera())
    {
        std::cout << "Error: Cannot open video!" << std::endl;
        return -1;
    }

    cv::Mat frame;

    while (camera.getFrame(frame))
    {
        // Run YOLO detection on each frame
        detector.detect(frame);

        // Display video
        cv::imshow("ADAS Camera Feed", frame);

        if (cv::waitKey(30) == 27)
        {
            break;
        }
    }

    camera.releaseCamera();
    cv::destroyAllWindows();

    return 0;
}
