cmake_minimum_required(VERSION 3.15)

project(ADAS_Project LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui videoio dnn)

include_directories(include)

add_executable(ADAS
    src/main.cpp
    src/camera.cpp
    src/detector.cpp
)

target_link_libraries(ADAS PRIVATE ${OpenCV_LIBS})