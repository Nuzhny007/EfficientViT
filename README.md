# EfficientViT

Unofficial C++ LibTorch implementation of [EfficientViT](https://github.com/mit-han-lab/efficientvit).

EfficientViT: Multi-Scale Linear Attention for High-Resolution Dense Prediction.

Original PyTorch code: [mit-han-lab/efficientvit](https://github.com/mit-han-lab/efficientvit)

Original EfficientViT paper: [arxiv.org/2205.14756](https://arxiv.org/abs/2205.14756)

#### Dependencies

- [LibTorch](https://pytorch.org) (shared-with-deps build, Windows x64, C++17)
- [OpenCV](https://opencv.org/releases/) 4.6+ (компоненты `core`, `imgproc`, `imgcodecs`, `highgui`)
- CMake 3.16+ и Visual Studio 2022 (MSVC)

#### Model

Веса скачиваются с [HuggingFace](https://huggingface.co/mit-han-lab):

- `dc-ae-f32c32-in-1.0` → `model.safetensors`
- `dc-ae-f32c32-mix-1.0` → `model.safetensors`
- `dc-ae-f32c32-sana-1.0` → `model.safetensors`

Поддерживаемые имена моделей (`--name`): `dc-ae-f32c32-in-1.0`, `dc-ae-f32c32-mix-1.0`,
`dc-ae-f32c32-sana-1.0`. Загрузчик проверяет, что чекпоинт содержит все параметры и буферы
модели с нужными формами и не содержит лишних тензоров; при несоответствии — исключение.

#### Build

```bat
cmake -S EfficientViT -B EfficientViT_rel ^
      -DOpenCV_DIR=C:/work/libraries/opencv/main/rel_cuda_13 ^
      -DTorch_DIR=C:/work/libraries/torch/libtorch-win-shared-with-deps-latest+cu126/libtorch/share/cmake/Torch
cmake --build EfficientViT_rel --config Release
```

- Используется только конфигурация **Release** (Debug-библиотеки OpenCV/ LibTorch должны
  соответствовать выбранной конфигурации).
- Для MSVC включены `/utf-8`, `/bigobj`, `/openmp`, `/MP`.
- DLL LibTorch (включая CUDA/cuDNN) и OpenCV не копируются в каталог сборки (~3.5 ГБ).
  Вместо этого при конфигурации генерируется `run_vit.bat`, который добавляет
  `libtorch/lib` и каталоги `bin` OpenCV в `PATH` и запускает `EfficientViT.exe`.
- В LibTorch cu12x CMake-конфиг требует CUDA toolkit 12.x, даже если в проекте нет `.cu`.
  Если на машине нет подходящего toolkit, CMakeLists подменяет цель `torch::cudart`
  пустым INTERFACE-таргетом (CUDA DLL уже лежат в `libtorch/lib`). Если установлен
  OpenCV с CUDA, путь к CUDA нужной версии можно передать через `-DCUDA_TOOLKIT_ROOT_DIR=...`.

#### Run

Запуск через сгенерированный launcher (из любого каталога, относительные пути считаются от
текущего каталога; лучше задавать абсолютные):

```bat
EfficientViT_rel\Release\run_vit.bat ^
    --img=C:\work\EfficientViT\EfficientViT_rel\Release\imgs\IMG_6265.JPG ^
    --vit=C:\work\EfficientViT\data\dc-ae-f32c32-in-1.0\model.safetensors ^
    --name=dc-ae-f32c32-in-1.0 ^
    --device=cuda ^
    --size=512 ^
    --out=out.jpg ^
    --input_out=in.jpg ^
    --show=0
```

Параметры командной строки:

| Флаг | По умолчанию | Описание |
|------|--------------|----------|
| `--img` | `imgs/IMG_6265.JPG` | Входное изображение (читается как BGR, в модель подаётся RGB) |
| `--vit` | `../../data/dc-ae-f32c32-in-1.0/model.safetensors` | Путь к `.safetensors`-чекпоинту |
| `--name` | `dc-ae-f32c32-in-1.0` | Имя модели (см. выше) |
| `--device` | `cuda` | `cpu`, `cuda` или `cuda:N`; при отсутствии CUDA — понятная ошибка |
| `--size` | `512` | Размер входа; положительное число, кратное `spatial_compression_ratio` (32) |
| `--show` | `0` | `1` — показать окна OpenCV и ждать нажатия клавиши (`cv::waitKey(0)`) |
| `--out` | `img_out.jpg` | Файл результата; пустое значение — не сохранять |
| `--input_out` | `input_out.jpg` | Превью нормализованного входа; пустое значение — не сохранять |

- Изображение обрезается до центрального квадрата (пропорции не искажаются) и
  масштабируется до `--size × --size`.
- Инференс выполняется под `c10::InferenceMode` (без построения графа autograd).
- `encode`/`decode` работают «как в Python» без масштабирования латента. Для diffusion-совместимого
  масштаба добавлены `DCAE::encode_scaled` / `DCAE::decode_scaled` (`latent = encode(x) * scaling_factor`,
  `x = decode(latent / scaling_factor)`).
- При любой ошибке (CLI, файлы, загрузка весов, размер) программа пишет сообщение в `stderr`
  и возвращает ненулевой код выхода.

#### DCAE example

![first_result](https://github.com/user-attachments/assets/3b04ff51-e071-418c-acfc-0c2f503c2138)

#### Notes

- `safetensors.h` — потоковый загрузчик: заголовок парсится с проверками границ
  (включая `\uXXXX` и `__metadata__`), затем тензоры читаются по одному и валидируются
  смещения/размеры. Пиковая память при загрузке не зависит от размера файла целиком.
- Спасибо Carson Poole за [safetensors.cpp](https://github.com/carsonpo/safetensors.cpp), на
  основе которого сделан `safetensors.h`.
