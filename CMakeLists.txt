# CMakeList.txt: проект CMake для EfficientViT
cmake_minimum_required(VERSION 3.16 FATAL_ERROR)
project(EfficientViT)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# LibTorch cu12x Config требует найти CUDA toolkit 12.x (cudart), даже если
# в проекте нет .cu файлов и CUDA runtime API не вызывается напрямую.
# Если подходящего toolkit нет (или установлена только другая версия CUDA),
# подменяем цель torch::cudart пустым INTERFACE-таргетом: cuda.cmake из
# LibTorch в этом случае пропускает поиск CUDA. Сами DLL CUDA/cuDNN лежат
# в libtorch/lib и подхватываются через PATH в run_vit.bat.
if (NOT TARGET torch::cudart)
	find_package(CUDAToolkit QUIET)
	if (NOT CUDAToolkit_FOUND OR NOT CUDAToolkit_VERSION VERSION_LESS "13")
		add_library(torch::cudart INTERFACE IMPORTED)
	endif()
endif()

find_package(Torch REQUIRED)
find_package(OpenCV 4.6 REQUIRED COMPONENTS core imgproc imgcodecs highgui)

include("CMakeLists.Files.txt")

# Find includes in corresponding build directories
set(CMAKE_INCLUDE_CURRENT_DIR ON)

source_group("Headers" FILES ${HEADERS})
set(SOURCES ${SOURCES} ${HEADERS})

add_executable(${PROJECT_NAME} ${SOURCES})

target_link_libraries(${PROJECT_NAME} ${LIBS})

if (MSVC)
	# /utf-8 обязателен: в исходниках есть русские комментарии в UTF-8.
	target_compile_options(${PROJECT_NAME} PRIVATE /bigobj /openmp /MP /utf-8)

	# Копировать ~3.5 ГБ DLL LibTorch в каталог сборки не нужно:
	# вместо этого генерируем launcher, который добавляет их в PATH.
	file(TO_CMAKE_PATH "${TORCH_INSTALL_PREFIX}/lib" TORCH_DLL_DIR)

	set(OPENCV_DLL_DIRS "")
	if (OpenCV_DIR)
		foreach(candidate
				"${OpenCV_DIR}/bin"
				"${OpenCV_DIR}/bin/Release"
				"${OpenCV_DIR}/bin/Debug"
				"${OpenCV_DIR}/x64/vc17/bin"
				"${OpenCV_DIR}/x64/vc16/bin")
			if (EXISTS "${candidate}")
				list(APPEND OPENCV_DLL_DIRS "${candidate}")
			endif()
		endforeach()
	endif()

	list(JOIN OPENCV_DLL_DIRS ";" OPENCV_DLL_PATH)
	set(EFFICIENTVIT_RUNTIME_PATH "${TORCH_DLL_DIR};${OPENCV_DLL_PATH};%PATH%")

	file(GENERATE
		OUTPUT "$<TARGET_FILE_DIR:${PROJECT_NAME}>/run_vit.bat"
		CONTENT "@echo off\r\nsetlocal\r\nset \"PATH=${EFFICIENTVIT_RUNTIME_PATH}\"\r\n\"%~dp0${PROJECT_NAME}.exe\" %*\r\n")
endif (MSVC)
