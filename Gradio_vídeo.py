import gradio as gr
import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model
from collections import deque
import tempfile
import os

# Número de frames fixo que cada sequência deve ter
SEQ_LENGTH = 30

# Carregar modelo e classes
model = load_model("modelo_lstm_pose_hands.h5")
classes = np.load("classes.npy", allow_pickle=True)

# Configuração do MediaPipe
mp_hands = mp.solutions.hands   # Módulo para deteção de mãos
mp_pose = mp.solutions.pose     # Módulo para deteção da pose/corpo

# Iniciar os modelos do MediaPipe
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.5)
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Função de normalização
def normalizar_landmarks(hand, pose_landmarks):
    '''
    hand: lista 63 valores (x,y,z para 21 landmarks)
    pose_landmarks: lista 33x3 = 99 valores
    Normaliza tudo relativamente ao ombro esquerdo (ou primeiro ponto disponível, se o corpo não for detetado 33)
    '''
    # Combinar os pontos da mão e do corpo num único array (N x 3)
    coords = np.array(hand + pose_landmarks).reshape(-1, 3)

    # Define o ponto base (origem) da normalização:
    # Usar ombro esquerdo como base se a pose for detetada,
    # caso contrário, usa o primeiro ponto disponível (que será da mão)    
    base = coords[mp_pose.PoseLandmark.LEFT_SHOULDER.value] if len(coords) >= 33 else coords[0]

    # Transladar todos os pontos para que o ombro esquerdo fique na origem (0,0,0)
    coords -= base

    # Normalizar as distâncias dividindo todos os pontos pela distância máxima entre eles
    max_dist = np.max(np.linalg.norm(coords, axis=1))
    if max_dist > 0:
        coords /= max_dist
    
    # Retornar o vetor dos valores da variável coords no formato 1D -> Porque o modelo LSTM espera o formato 1D (x1, y1, z1, x2, y2, z2 etc...)
    return coords.flatten()

def process_frame(frame):
    '''
    Recebe um frame BGR do OpenCV e retorna os landmarks normalizados.
    '''
    # Converter para RGB (MediaPipe usa RGB, OpenCV usa BGR)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Processar a imagem com MediaPipe para obter landmarks
    results_hands = hands.process(frame_rgb)
    results_pose = pose.process(frame_rgb)

    # Mãos
    # Lista que vai guardar as coordenadas (x, y, z) das mãos
    hand_landmarks_flat = []

    # Extração dos landmarks das mãos
    if results_hands.multi_hand_landmarks:
        for handLms in results_hands.multi_hand_landmarks:
            # Adiciona todos os valores x, depois y, depois z dos 21 pontos da mão
            hand_landmarks_flat.extend([lm.x for lm in handLms.landmark] +      # Usou-se um loop e extend para adicionar uma mão de cada vez
                                       [lm.y for lm in handLms.landmark] +
                                       [lm.z for lm in handLms.landmark])
    
    # Se não foram detetadas as 2 mãos -> Completar o vetor com zeros até 126 valores (para garantir o mesmo tamanho)
    while len(hand_landmarks_flat) < 126:   # 2 mãos × 21 landmarks × 3 (x, y, z)
        hand_landmarks_flat.append(0.0)

    # Pose/Corpo
    # Lista que vai guardar as coordenadas (x, y, z) do corpo/pose
    pose_landmarks_flat = []
    if results_pose.pose_landmarks:
        # Extrair as coordenadas x, y, z dos 33 pontos do corpo
        pose_landmarks_flat = [lm.x for lm in results_pose.pose_landmarks.landmark] + \
                              [lm.y for lm in results_pose.pose_landmarks.landmark] + \
                              [lm.z for lm in results_pose.pose_landmarks.landmark]
        
    # Se não houver deteção, preenche o vetor com zeros (garante tamanho constante -> 99)
    else:
        pose_landmarks_flat = [0.0]*99  # 33×3

    # Normaliza todos os landmarks (mãos + corpo)
    landmarks_norm = normalizar_landmarks(hand_landmarks_flat, pose_landmarks_flat)
    return landmarks_norm

def predict_gesto(video_path):
    '''
    Recebe o caminho de um vídeo, processa frame a frame e retorna as predições.
    '''
    cap = cv2.VideoCapture(video_path)      # Abrir vídeo
    seq = deque(maxlen=SEQ_LENGTH)          # Criar uma fila que guarda os últimos SEQ_LENGTH frames (Sequência deslizante)
    predictions = []                        # Lista de predições

    while True:
        ret, frame = cap.read()             # Captura frame da câmera
        if not ret:
            break                           # Fechar se não conseguir capturar a imagem da webcam

        # Processa o frame e obtém os landmarks normalizados
        landmarks = process_frame(frame)    
        seq.append(landmarks)               # Mantém apenas SEQ_LENGTH frames -> o deque adiciona landmarks_norm na extremidade direita e se já houver 30 elementos no deque, o elemento mais antigo (à esquerda) é automaticamente removido.

        # Predição
        if len(seq) == SEQ_LENGTH:                          # só prediz se a sequência tiver 30 frames completos (SEQ_LENGTH) que é os que o modelo espera 
            x = np.expand_dims(seq, axis=0)                 # adiciona dimensão batch para a LSTM. Antes seq.shape = (SEQ_LENGTH, 225) depois (1, SEQ_LENGTH, 225) porque o LSTM espera sempre um batch de entradas
            pred = model.predict(x, verbose=0)[0]           # retorna probabilidades por classe -> predição da rede
            classe = classes[np.argmax(pred)]               # índice da classe mais provável.
            prob = np.max(pred)                             # probabilidade associada ao gesto

            # Exibir nome do gesto e probabilidade no vídeo.
            predictions.append(f"{classe} ({prob:.2f})")
        else:
            predictions.append("Sem previsão")              # para quando ainda não existem 30 frames

    cap.release()
    return "\n".join(predictions)                           # Retorna todas as predições por frame

# Gradio
iface = gr.Interface(                                               
    fn=predict_gesto,                                               # Função chamada ao enviar vídeo
    inputs=gr.Video(label="Envie um vídeo ou grave com a webcam"),  # Entrada de vídeo
    outputs=gr.Textbox(label="Predições por frame"),                # Saída como texto
    live=False,                                                     # Não é necessário carregar em submit se live = True
    allow_flagging="never"                                          # Não permite marcar exemplos problemáticos no Grádio -> Interface mais limpa e sem botões extras
)

iface.launch()  # Inicia a interface web