# TFLite Image Classification Project

## 🚀이 프로젝트는 "Edge AI Engineering: Hands-on with the Raspberry Pi 4, 5 (Marcelo Rovai) UNIFEI 2025-04-16" 서적을 스터디하면서, Antigravity를 활용했을 때 학습 효과가 어떻게 나타나는지 연구하며 작성한 기록입니다.

## 📖 서적 목차 (Detailed Table of Contents)

### 1. Image Classification (**현재 진행 중**)
- **Introduction**
    - Applications in Real-World Scenarios
    - Advantages of Running Classification on Edge Devices
- **Setting Up the Environment**
    - Updating Raspberry Pi & Installing Required Libraries
    - Setting up a Virtual Environment
    - Installing TFLite & Additional Python Libraries
    - Verifying the Setup
- **Making inferences with Mobilenet V2**
    - Define a general Image Classification function
    - Testing with a model trained from scratch
    - Installing Picamera2
- **Image Classification Project** (Goal, Data Collection)
- **Training with Edge Impulse Studio** (Impulse Design, Model Training & Testing)
- **Live Image Classification**

### 2. Object Detection
- **Introduction & Fundamentals**
- **Pre-Trained Models Overview** (Setting Up TFLite, EfficientDet)
- **Object Detection Project** (Data Collection & Labeling)
- **Training SSD MobileNet & FOMO Models on Edge Impulse**
- **Exploring YOLO Model using Ultralytics** (Installation, Python Exploration, Training)
- **Object Detection on a live stream**

### 3. Counting objects with YOLO
- **Installing and using Ultralytics YOLOv8**
- **Estimating the number of Bees** (Dataset, Training, Inference on Rasp-Zero)
- **Post-Processing & SQLite Database Integration**

### 4. Small Language Models (SLM)
- **Setup** (Raspberry Pi Active Cooler)
- **Generative AI (GenAI)** (LLMs, SLMs, Closed vs Open Models)
- **Ollama** (Installation, Llama 3.2, Gemma 2, Phi3.5, Multimodal)
- **Ollama Python Library** (Function Calling, RAG Implementation)
- **SLMs: Optimization Techniques**


## 🚀 프로젝트 개요
- **모델**: MobileNet V2 1.0 224 Quantized (TFLite)
- **주요 기능**: 이미지 전처리, TFLite 추론 실행, 역양자화(Dequantization), Softmax 확률 계산, 시각화
- **특징**: 커스텀 라이브러리(`sam_tflite_library`)를 통한 코드 모듈화 및 높은 가독성

## 📁 주요 파일 구조
- `classify_2.0.py`: 메인 추론 스크립트 (라이브러리 사용 버전)
- `sam_tflite_library/`: TFLite 관련 핵심 기능을 담은 커스텀 라이브러리 패키지
- `images/`: 추론에 사용될 원본 이미지 폴더
- `IMG_CLASS/models/`: TFLite 모델 파일 및 레이블 텍스트 파일

## 🕒 진행 히스토리 (Progress History)

1.  **초기 환경 구축 및 오류 수정**: `classify_one.py`에서 발생하던 경로 및 라이브러리 임포트(`ai_edge_litert`) 오류 해결
2.  **프로세스 상세 분석**: 
    - `load_labels` 함수를 통한 레이블 데이터 로드 로직 분석
    - 양자화(Quantization)된 출력 데이터를 실수값으로 복원하는 역양자화 과정 및 Softmax 확률 변환 수식 구현
3.  **코드 최적화 및 구조화**:
    - 전체 코드를 논리적인 7단계(모델 로드 -> 전처리 -> 추론 -> 후처리 -> 시각화)로 분리
    - 각 블록별 제목과 설명을 추가하여 가독성 강화
4.  **모듈화 및 라이브러리화 (Current Status)**:
    - 중복되는 핵심 로직을 `sam_tflite_library` 패키지로 분리
    - 메인 스크립트를 라이브러리 호출 방식으로 리팩토링하여 유지보수성 향상

## 🛠 사용 방법
```python
# sam_tflite_library를 사용하여 아주 간결하게 모델을 실행할 수 있습니다.
import sam_tflite_library as sam_lib

# 모델 초기화
interpreter, input_details, output_details = sam_lib.init_tflite_model(model_path)

# 이미지 전처리 및 시각화
img, img_resized, input_data = sam_lib.preprocess_image(img_path, input_shape)
sam_lib.show_images(img, img_resized)

# 추론 및 결과 확인
predictions = sam_lib.run_inference(interpreter, input_data, input_index, output_index)
probabilities = sam_lib.calculate_softmax(predictions, output_details[0])
```

---
**Author**: **Sam LEE** ([GitHub](https://github.com/MacTechIN/edge_AI_Engineering_Hands_on_with_RaspberryPI))
