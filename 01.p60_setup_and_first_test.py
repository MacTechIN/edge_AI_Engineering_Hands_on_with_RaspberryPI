# %% [markdown]
# # TFLite 이미지 분류 클린 코드
# 이 스크립트는 TensorFlow Lite 모델을 사용하여 이미지를 분류하는 최적화된 가이드입니다.

# 개발 환경 셋업 
'''
1. rpi update & upgrade
2. pip install -r requirements.txt

'''

# %%
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import ai_edge_litert.interpreter as tflite

# --- 설정 (Constants) ---
MODEL_PATH = "./IMG_CLASS/models/mobilenet_v2_1.0_224_quant.tflite"
LABELS_PATH = "./IMG_CLASS/models/labels.txt"
IMAGE_PATH = "./images/Cat03.jpg"

# %% [markdown]
# ## 1. 유틸리티 함수 정의
# 코드를 모듈화하여 재사용성과 가독성을 높였습니다.

# %%
def load_labels(path):
    """라벨 파일을 읽어 리스트로 반환합니다."""
    if not os.path.exists(path):
        print(f"⚠️ 경고: 라벨 파일을 찾을 수 없습니다 ({path})")
        return None
    with open(path, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f.readlines()]

def preprocess_image(image_path, input_shape):
    """이미지를 로드하고 모델 입력 크기에 맞춰 전처리합니다."""
    if not os.path.exists(image_path):
        print(f"❌ 에러: 이미지 파일을 찾을 수 없습니다 ({image_path})")
        return None
    
    img = Image.open(image_path).convert('RGB')
    # 모델의 입력 크기 (예: 224x224) 추출
    target_width, target_height = input_shape[1], input_shape[2]
    img_resized = img.resize((target_width, target_height))
    
    # 모델에 맞는 차원 확장 (Batch Dimension 추가)
    input_data = np.expand_dims(img_resized, axis=0)
    return img, input_data

def run_inference(interpreter, input_data):
    """TFLite 모델을 사용하여 추론을 실행하고 결과를 반환합니다."""
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # 입력 텐서 설정
    interpreter.set_tensor(input_details[0]['index'], input_data)
    
    # 실행 및 시간 측정
    start_time = time.time()
    interpreter.invoke()
    inference_time = (time.time() - start_time) * 1000
    
    # 출력 결과 획득
    output_data = interpreter.get_tensor(output_details[0]['index'])[0]
    return output_data, inference_time

# %% [markdown]
# ## 2. 메인 실행 프로세스
# 모델을 로드하고 추론을 수행한 뒤 결과를 시각화합니다.

# %%
if not os.path.exists(MODEL_PATH):
    print(f"❌ 에러: 모델 파일을 찾을 수 없습니다 ({MODEL_PATH})")
else:
    # 1. 인터프리터 초기화 및 텐서 할당
    interpreter = tflite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    
    # 2. 이미지 로드 및 전처리
    img, input_tensor = preprocess_image(IMAGE_PATH, input_details[0]['shape'])
    
    if input_tensor is not None:
        # 3. 추론 실행
        prediction, taken_time = run_inference(interpreter, input_tensor)
        print(f"✅ 추론 완료: {taken_time:.2f}ms 소요")
        
        # 4. 결과 시각화
        plt.figure(figsize=(8, 5))
        plt.imshow(img)
        plt.title(f"Classified: {IMAGE_PATH.split('/')[-1]}")
        plt.axis('off')
        plt.show()
        
        # 5. 예측 결과 분석 (상위 5개)
        labels = load_labels(LABELS_PATH)
        top_k = 5
        top_indices = np.argsort(prediction)[::-1][:top_k]
        
        print(f"\n--- Top {top_k} Predictions ---")
        for i, idx in enumerate(top_indices):
            label = labels[idx] if labels and idx < len(labels) else f"Index {idx}"
            score = prediction[idx]
            print(f"{i+1}. {label:<20} | Score: {score}")

        # 6. 특정 인덱스 라벨 확인 (검증용)
        if labels:
            print("\n--- 특정 인덱스 검증 ---")
            for check_idx in [286, 283, 282, 288, 479]:
                if check_idx < len(labels):
                    print(f"Index {check_idx:3d}: {labels[check_idx]}")


# %% [markdown]
# ## 3. 통합 이미지 분류 함수 (Clean Code)
# 모델 로딩부터 결과 출력까지의 과정을 함수 하나로 일목요연하게 정리했습니다.

# %%
def image_classification(img_path, model_path, labels, top_k=5):
    """
    이미지 경로, 모델 경로, 라벨 리스트를 받아 분류를 수행하고 결과를 출력합니다.
    """
    # 1. 파일 존재 여부 확인
    if not os.path.exists(img_path) or not os.path.exists(model_path):
        print("❌ 에러: 이미지 또는 모델 파일을 찾을 수 없습니다.")
        return

    # 2. 이미지 로드 및 시각화 준비
    img = Image.open(img_path).convert('RGB')
    plt.figure(figsize=(4, 4))
    plt.imshow(img)
    plt.title(f"Input: {os.path.basename(img_path)}")
    plt.axis('off')
    plt.show()

    # 3. TFLite 인터프리터 설정 및 모델 로드
    interpreter = tflite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # 4. 이미지 전처리 (모델 입력 크기에 맞춤)
    input_width = input_details[0]['shape'][1]
    input_height = input_details[0]['shape'][2]
    img_resized = img.resize((input_width, input_height))
    input_data = np.expand_dims(img_resized, axis=0)

    # 5. 추론 실행
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()

    # 6. 결과 처리 및 역양자화(Dequantize)
    predictions = interpreter.get_tensor(output_details[0]['index'])[0]
    scale, zero_point = output_details[0]['quantization']
    
    if scale > 0:
        # 양자화된 출력을 확률 값으로 변환
        dequantized = (predictions.astype(np.float32) - zero_point) * scale
        # Softmax 연산으로 확률 정규화
        exp_scores = np.exp(dequantized - np.max(dequantized))
        probabilities = exp_scores / np.sum(exp_scores)
    else:
        # 이미 Float32 모델인 경우
        probabilities = predictions

    # 7. 상위 K개 결과 추출 및 출력
    top_k_indices = np.argsort(probabilities)[::-1][:top_k]
    
    print("\n\t[ 예측 결과 (Prediction Results) ]")
    print("\t" + "="*40)
    print("\t{:<20} | {:<10}".format("Class Label", "Probability"))
    print("\t" + "-"*40)
    
    for i in range(len(top_k_indices)):
        idx = top_k_indices[i]
        label_name = labels[idx] if idx < len(labels) else f"Index {idx}"
        confidence = probabilities[idx] * 100
        print("\t{:<20} | {:>9.2f}%".format(label_name, confidence))
    print("\t" + "="*40)

#%%


