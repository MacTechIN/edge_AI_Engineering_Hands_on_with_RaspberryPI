import numpy as np
from PIL import Image
import ai_edge_litert.interpreter as tflite
import matplotlib.pyplot as plt

def load_labels(filename):
    """텍스트 파일을 읽어 레이블 리스트로 반환"""
    with open(filename, 'r') as f:
        return [line.strip() for line in f.readlines()]

def get_interpreter(model_path):
    """모델을 로드하고 텐서를 할당한 인터프리터를 반환"""
    interpreter = tflite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter

def init_tflite_model(model_path):
    """모델을 로드하고 입출력 상세 정보(details)를 함께 반환"""
    interpreter = get_interpreter(model_path)
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print("Input Width: ", input_details[0]['shape'][1])
    print("Input Height: ", input_details[0]['shape'][2])
    
    return interpreter, input_details, output_details

def preprocess_image(image_path, input_shape):
    """이미지를 로드하고 모델 입력 크기에 맞춰 리사이징 및 차원 확장"""
    img = Image.open(image_path)
    img_resized = img.resize((input_shape[1], input_shape[2]))
    input_data = np.expand_dims(img_resized, axis=0)
    return img, img_resized, input_data

def run_inference(interpreter, input_data, input_index, output_index):
    """추론을 실행하고 결과 예측값을 반환"""
    interpreter.set_tensor(input_index, input_data)
    interpreter.invoke()
    return interpreter.get_tensor(output_index)[0]

def calculate_softmax(predictions, output_details):
    """역양자화 및 Softmax를 적용하여 확률값을 계산"""
    scale, zero_point = output_details['quantization']
    dequantized = (predictions.astype(np.float32) - zero_point) * scale
    
    # Softmax
    exp_output = np.exp(dequantized - np.max(dequantized))
    probabilities = exp_output / np.sum(exp_output)
    return probabilities

def show_images(img, img_resized):
    """원본 이미지와 리사이징된 이미지를 함께 시각화"""
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title("Original Image")
    plt.subplot(1, 2, 2)
    plt.imshow(img_resized)
    plt.title("Resized Image")
    plt.show()
