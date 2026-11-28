
#include "detector.h"
#include <iostream>
#include <vector>
#include <algorithm>

// Load YOLO ONNX model
bool Detector::loadModel(const std::string &modelPath)
{
    try
    {
        net = cv::dnn::readNetFromONNX(modelPath);

        std::cout << "YOLO model loaded successfully!" << std::endl;

        return true;
    }
    catch (const cv::Exception &e)
    {
        std::cout << "Error loading YOLO model: "
                  << e.what() << std::endl;

        return false;
    }
}

// Detect objects in video frame
void Detector::detect(cv::Mat &frame)
{
    try
    {
        // Step 1: COCO class names (80 classes)
        static const std::vector<std::string> classNames = {
            "person", "bicycle", "car", "motorcycle", "airplane",
            "bus", "train", "truck", "boat", "traffic light",
            "fire hydrant", "stop sign", "parking meter", "bench",
            "bird", "cat", "dog", "horse", "sheep", "cow",
            "elephant", "bear", "zebra", "giraffe", "backpack",
            "umbrella", "handbag", "tie", "suitcase", "frisbee",
            "skis", "snowboard", "sports ball", "kite",
            "baseball bat", "baseball glove", "skateboard",
            "surfboard", "tennis racket", "bottle", "wine glass",
            "cup", "fork", "knife", "spoon", "bowl", "banana",
            "apple", "sandwich", "orange", "broccoli", "carrot",
            "hot dog", "pizza", "donut", "cake", "chair",
            "couch", "potted plant", "bed", "dining table",
            "toilet", "TV", "laptop", "mouse", "remote",
            "keyboard", "cell phone", "microwave", "oven",
            "toaster", "sink", "refrigerator", "book", "clock",
            "vase", "scissors", "teddy bear", "hair drier",
            "toothbrush"
        };

        // Step 2: Convert frame into YOLO input format
        cv::Mat blob;

        cv::dnn::blobFromImage(
            frame,
            blob,
            1.0 / 255.0,
            cv::Size(640, 640),
            cv::Scalar(),
            true,
            false
        );

        // Step 3: Give input to YOLO
        net.setInput(blob);

        // Step 4: Run YOLO inference
        std::vector<cv::Mat> outputs;

        net.forward(outputs, net.getUnconnectedOutLayersNames());

        if (outputs.empty())
        {
            std::cout << "No output from YOLO!" << std::endl;
            return;
        }

        // Step 5: Get YOLO output
        cv::Mat output = outputs[0];

        if (output.dims != 3 || output.size[1] != 84)
        {
            std::cout << "Unexpected YOLO output shape!" << std::endl;
            return;
        }

        int dimensions = output.size[1];
        int candidates = output.size[2];

        float *data = output.ptr<float>();

        // Step 6: Store bounding boxes, confidence and class IDs
        std::vector<cv::Rect> boxes;
        std::vector<float> confidences;
        std::vector<int> classIDs;

        float scaleX = (float)frame.cols / 640.0;
        float scaleY = (float)frame.rows / 640.0;

        // Step 7: Process all 8400 candidates
        for (int i = 0; i < candidates; i++)
        {
            float maxConfidence = 0.0f;
            int classID = -1;

            // Find the highest class confidence
            for (int j = 4; j < dimensions; j++)
            {
                float confidence = data[j * candidates + i];

                if (confidence > maxConfidence)
                {
                    maxConfidence = confidence;
                    classID = j - 4;
                }
            }

            // Step 8: Confidence filtering
            if (maxConfidence > 0.45f)
            {
                float centerX = data[0 * candidates + i];
                float centerY = data[1 * candidates + i];
                float width = data[2 * candidates + i];
                float height = data[3 * candidates + i];

                // Convert center coordinates to top-left coordinates
                int x = (centerX - width / 2) * scaleX;
                int y = (centerY - height / 2) * scaleY;

                int w = width * scaleX;
                int h = height * scaleY;

                // Create bounding box
                cv::Rect box(x, y, w, h);

                // Clip bounding box within frame
                box = box & cv::Rect(
                    0, 0, frame.cols, frame.rows
                );

                if (box.area() > 0 && classID >= 0)
                {
                    boxes.push_back(box);
                    confidences.push_back(maxConfidence);
                    classIDs.push_back(classID);
                }
            }
        }

        // Step 9: Apply NMS separately for each class
        std::vector<int> indices;

        for (int classID = 0; classID < 80; classID++)
        {
            std::vector<cv::Rect> classBoxes;
            std::vector<float> classConfidences;
            std::vector<int> originalIndices;

            for (int i = 0; i < (int)classIDs.size(); i++)
            {
                if (classIDs[i] == classID)
                {
                    classBoxes.push_back(boxes[i]);
                    classConfidences.push_back(confidences[i]);
                    originalIndices.push_back(i);
                }
            }

            std::vector<int> classIndices;

            cv::dnn::NMSBoxes(
                classBoxes,
                classConfidences,
                0.45f,
                0.45f,
                classIndices
            );

            // Convert local indices to original indices
            for (int index : classIndices)
            {
                indices.push_back(originalIndices[index]);
            }
        }

        // Step 10: Display final detection count
        std::cout << "Objects after NMS: "
                  << indices.size() << std::endl;

        // Step 11: Draw bounding boxes and class names
        for (int index : indices)
        {
            cv::Rect box = boxes[index];

            int classID = classIDs[index];
            float confidence = confidences[index];

            // Check class ID
            if (classID < 0 || classID >= (int)classNames.size())
            {
                continue;
            }

            // Get class name
            std::string className = classNames[classID];

            // Convert confidence into percentage
            int percentage = (int)(confidence * 100);

            // Create label
            std::string label = className + " " +
                                std::to_string(percentage) + "%";

            // Print detected object in terminal
            std::cout << "Detected: " << label << std::endl;

            // Draw green bounding box
            cv::rectangle(
                frame,
                box,
                cv::Scalar(0, 255, 0),
                2
            );

            // Calculate text dimensions
            int baseline = 0;

            cv::Size textSize = cv::getTextSize(
                label,
                cv::FONT_HERSHEY_SIMPLEX,
                0.7,
                2,
                &baseline
            );

            // Calculate safe text position
            int textX = std::min(
                std::max(box.x, 0),
                std::max(0, frame.cols - textSize.width - 6)
            );

            int textY = std::min(
                std::max(box.y + textSize.height + 8,
                         textSize.height + 8),
                frame.rows - baseline - 1
            );

            // Draw white background behind label
            cv::rectangle(
                frame,
                cv::Point(textX, textY - textSize.height - 5),
                cv::Point(textX + textSize.width + 6,
                          textY + baseline),
                cv::Scalar(255, 255, 255),
                cv::FILLED
            );

            // Draw black class name
            cv::putText(
                frame,
                label,
                cv::Point(textX + 3, textY),
                cv::FONT_HERSHEY_SIMPLEX,
                0.7,
                cv::Scalar(0, 0, 0),
                2
            );
        }
    }
    catch (const cv::Exception &e)
    {
        std::cout << "YOLO detection error: "
                  << e.what() << std::endl;
    }
}
