
#include "camera.h"

bool Camera::openCamera()
{
    cap.open("videos/road_video.mp4.mp4", cv::CAP_FFMPEG);

    if (!cap.isOpened())
    {
        return false;
    }

    return true;
}

bool Camera::getFrame(cv::Mat &frame)
{
    return cap.read(frame);
}

void Camera::releaseCamera()
{
    cap.release();
}
