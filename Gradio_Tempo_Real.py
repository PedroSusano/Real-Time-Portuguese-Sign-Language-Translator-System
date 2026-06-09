import cv2
import time
import numpy as np
import mediapipe as mp
import gradio as gr
from tensorflow.keras.models import load_model
from collections import deque

# # Número de frames fixo que cada sequência deve ter
SEQ_LENGTH = 30

# Carregar modelo e classes
model = load_model("modelo_lstm_pose_hands.h5")
classes = np.load("classes.npy", allow_pickle=True)

# Configuração do MediaPipe
mp_hands = mp.solutions.hands           # Módulo para deteção de mãos
mp_pose = mp.solutions.pose             # Módulo para deteção da pose/corpo
mp_draw = mp.solutions.drawing_utils    # Utilitário para desenhar landmarks na imagem

# Iniciar os modelos do MediaPipe
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.5)
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Criar uma fila que guarda os últimos SEQ_LENGTH frames (Sequência deslizante)
seq = deque(maxlen=SEQ_LENGTH)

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

# Função de processamento de frame
def process_frame(frame):
    '''
    Recebe um frame BGR do OpenCV e retorna os landmarks normalizados.
    '''

    # Espelhar a imagem porque se espelhou a imagem nos vídeos que foram utilizados no treino do modelo
    frame = cv2.flip(frame, 1)

    # Converter para RGB (MediaPipe usa RGB, OpenCV usa BGR)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Processar a imagem com MediaPipe para obter landmarks
    results_hands = hands.process(rgb)
    results_pose = pose.process(rgb)

    # Mãos
    # Extração dos landmarks das mãos
    # Lista que vai guardar as coordenadas (x, y, z) das mãos
    hand_landmarks_flat = []
    if results_hands.multi_hand_landmarks:
        # Adiciona todos os valores x, depois y, depois z dos 21 pontos da mão
        for handLms in results_hands.multi_hand_landmarks:
            hand_landmarks_flat.extend([lm.x for lm in handLms.landmark] +      # Usou-se um loop e extend para adicionar uma mão de cada vez
                                       [lm.y for lm in handLms.landmark] +
                                       [lm.z for lm in handLms.landmark])
            
            # Desenhar os landmarks da mão no frame
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

    # Se não foram detetadas as 2 mãos -> Completar o vetor com zeros até 126 valores (para garantir o mesmo tamanho)
    while len(hand_landmarks_flat) < 126:   # 2 mãos × 21 landmarks × 3 (x, y, z)
        hand_landmarks_flat.append(0.0)

    # Extração dos landmarks do corpo
    # Lista que vai guardar as coordenadas (x, y, z) do corpo/pose
    pose_landmarks_flat = []
    if results_pose.pose_landmarks:

        # Extrair as coordenadas x, y, z dos 33 pontos do corpo
        pose_landmarks_flat = [lm.x for lm in results_pose.pose_landmarks.landmark] + \
                              [lm.y for lm in results_pose.pose_landmarks.landmark] + \
                              [lm.z for lm in results_pose.pose_landmarks.landmark]
        
        # Desenhar os landmarks da pose no frame
        mp_draw.draw_landmarks(frame, results_pose.pose_landmarks, mp_pose.POSE_CONNECTIONS)
    
    # Se não houver deteção, preenche o vetor com zeros (garante tamanho constante -> 99)
    else:
        pose_landmarks_flat = [0.0]*99  # 33×3

    # Normalizar os landmarks combinados e adicionar ao deque
    landmarks_norm = normalizar_landmarks(hand_landmarks_flat, pose_landmarks_flat)
    seq.append(landmarks_norm)  # Mantém apenas SEQ_LENGTH frames -> o deque adiciona landmarks_norm na extremidade direita e se já houver 30 elementos no deque, o elemento mais antigo (à esquerda) é automaticamente removido.

    # Previsão
    if len(seq) == SEQ_LENGTH:                          # só prediz se a sequência tiver 30 frames completos (SEQ_LENGTH) que é os que o modelo espera
        try:                                            # colocou-se try e except para evitar que o programa feche quando não é detetada pose/corpo nem mãos porque o model.predict(x) espera um array 3D com formato exato (1, SEQ_LENGTH, 225)
            x = np.expand_dims(seq, axis=0)             # adiciona dimensão batch para a LSTM. Antes seq.shape = (SEQ_LENGTH, 225) depois (1, SEQ_LENGTH, 225) porque o LSTM espera sempre um batch de entradas
            pred = model.predict(x, verbose=0)[0]       # retorna probabilidades por classe -> predição da rede
            classe = classes[np.argmax(pred)]           # índice da classe mais provável
            prob = np.max(pred)                         # probabilidade associada ao gesto

            # Exibir nome do gesto e probabilidade no vídeo se a probabilidade for superior a 75%
            if prob > 0.75:
                cv2.putText(frame, f"{classe} ({prob:.2f})", (10,50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)
            else:
                classe = "Sem gesto claro"
                cv2.putText(frame, classe, (10,50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)
        except Exception as e:
            print("Erro na predição:", e)
    else:
        classe = "Aguardando sequência..."
        cv2.putText(frame, classe, (10,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)

    # Retornar frame com desenhos dos landmarks + texto do gesto
    return frame, classe

# Iniciar a webcam (ID = 0 remete para a webcam padrão)
cap = cv2.VideoCapture(0)

def get_frame():
    '''
    Função para o Gradio Timer capturar e processar frames continuamente.
    '''
    success, frame = cap.read() # Imagem da camâra

    # Retorna frame preto e mensagem de erro se a webcam falhar
    if not success:
        return np.zeros((480,640,3), dtype=np.uint8), "Erro na deteção de imagem da webcam"
    return process_frame(frame)

# Utilização de Gradio Blocks para criar interface
with gr.Blocks() as demo:
    gr.Markdown("## Reconhecimento de Gestos em Tempo Real")

    # Elemento para mostrar o vídeo da webcam
    video_out = gr.Image(type="numpy")

    # Elemento para mostrar a predição de gesto
    texto_gesto = gr.Textbox(label="Gesto Reconhecido", lines=1)

    # Timer para atualização contínua (aproximadamente 10 FPS)
    timer = gr.Timer(value=0.1) # 0.1s = 10 frames por segundo, ou seja o get_frame() será chamado a cada 0,1 segundos
    timer.tick(fn=get_frame, inputs=None, outputs=[video_out, texto_gesto])

# Lançar a interface no navegador
demo.launch(inbrowser=True)
