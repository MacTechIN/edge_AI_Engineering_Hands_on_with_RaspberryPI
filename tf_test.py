# %%

import ai_edge_litert.interpreter as litert
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os

print(f"NumPy version: {np.__version__}")
print(f"Pillow version: {Image.__version__}")

# 최신 가이드에 따른 LiteRT(TFLite) 인터프리터 설정
# 사용자 코드의 경로를 유지하되, 현재 폴더의 model.tflite도 인식하도록 유연하게 설정 가능합니다.
model_path = "./IMG_CLASS/models/mobilenet_v2_1.0_224_quant.tflite" 


if not os.path.exists(model_path):
    print(f"❌ 에러: 모델 파일을 찾을 수 없습니다. (경로: {os.path.abspath(model_path)})")
else:
    try:
        # ai_edge_litert를 사용하는 최신 인터프리터 생성 방식
        interpreter = litert.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        
        print(f"✅ LiteRT Interpreter created successfully! (Model: {model_path})")
        
        # 모델 정보 출력 (추가 서비스)
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        print(f"입력 레이어 크기: {input_details[0]['shape']}")
        print(f"출력 레이어 크기: {output_details[0]['shape']}")
        
        print("input dtype: ", input_details[0]['dtype'])
        print("output dtype: ", output_details[0]['dtype'])

        img_path = "./images/Cat03.jpg"
        img = Image.open(img_path)

        plt.figure(figsize=(5,5))
        plt.imshow(img)
        plt.title("Original Image")
        plt.show(  )        

    except Exception as e:
        print(f"❌ 인터프리터 생성 중 에러 발생: {e}")

# %%
