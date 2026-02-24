#%% [정보] TFLite 이미지 분류 메인 스크립트 (Library 사용 버전)

import numpy as np
import matplotlib.pyplot as plt
import sam_tflite_library as sam_lib

# %% [단계 1] TFLite 모델 로드 및 텐서 할당
model_path = "./IMG_CLASS/models/mobilenet_v2_1.0_224_quant.tflite"

# 라이브러리를 사용하여 모델 초기화 및 세부 정보 획득
interpreter, input_details, output_details = sam_lib.init_tflite_model(model_path)


# %% [단계 2 & 3] 이미지 불러오기 및 전처리
img_path = "./images/Cat03.jpg"
input_shape = input_details[0]['shape']

# 라이브러리를 사용하여 이미지 로드 및 전처리
img, img_resized, input_data = sam_lib.preprocess_image(img_path, input_shape)

# 라이브러리를 사용하여 시각화 (원본 및 리사이징)
sam_lib.show_images(img, img_resized)


# %% [단계 4] 추론(Inference) 실행 및 결과 얻기
input_index = input_details[0]['index']
output_index = output_details[0]['index']

# 라이브러리를 사용하여 추론 실행
predictions = sam_lib.run_inference(interpreter, input_data, input_index, output_index)

# 상위 5개 결과 추출
top_k_results = 5
top_k_indices = np.argsort(predictions)[::-1][:top_k_results]
print("Top K Indices: ", top_k_indices)


# %% [단계 5] 레이블 로드 및 인덱스 매칭
labels_path = "./IMG_CLASS/models/labels.txt"
labels = sam_lib.load_labels(labels_path)

print("--- Top Labels ---")
for i in top_k_indices:
    print(labels[i])


# %% [단계 6] 역양자화 및 확률(Softmax) 계산
# 라이브러리를 사용하여 확률값 계산
probabilities = sam_lib.calculate_softmax(predictions, output_details[0])

for i in top_k_indices:
    print(labels[i], probabilities[i])


# %% [단계 7] 최종 결과 출력 (퍼센테이지 형식)
print("\n--- Final Results (%) ---")
for i in range(top_k_results):
    idx = top_k_indices[i]
    print("\t{:20}: {}%".format(
        labels[idx], 
        int(probabilities[idx] * 100)
    ))

# %%
