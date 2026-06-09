import cv2
import mediapipe as mp
import numpy as np
import os
import time

# Configuração do MediaPipe
mp_hands = mp.solutions.hands         # Módulo para deteção de mãos
mp_pose = mp.solutions.pose           # Módulo para deteção da pose/corpo
mp_draw = mp.solutions.drawing_utils  # Utilitário para desenhar landmarks na imagem

# Pasta onde os dados (sequências de landmarks em arrays numpy) serão guardados
DATA_DIR = "dados_gestos_pose_hands"
os.makedirs(DATA_DIR, exist_ok=True)  # Criar a pasta se ainda não existir

GESTO = input("Nome do gesto a gravar: ")
#SEQ_LENGTH = 30  # Número de frames por sequência (Apenas referência, utilizado no treino e reconhecimento em tempo real)

# Iniciar a webcam (ID = 0 remete para a webcam padrão)
cap = cv2.VideoCapture(0)

# Iniciar os modelos do MediaPipe
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
pose = mp_pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.7)

frames = []         # Lista para guardar os frames capturados (sequência de landmarks)
gravando = False    # Estado atual da gravação (antes de carregar s que inicia a gravação)

print("Pressiona 's' para começar/parar a gravação e 'q' para fechar a janela.")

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

# Loop principal de deteção
while True:
    ret, frame = cap.read()         # Captura frame da câmera
    if not ret:
        break                       # Fechar se não conseguir capturar a imagem da webcam
    
    # Espelhar a imagem para uma interação mais natural porque a webcam mostra a imagem espelhada quando as pessoas forem utilizar
    frame = cv2.flip(frame, 1)

    # Converter para RGB (MediaPipe usa RGB, OpenCV usa BGR)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Processar a imagem com MediaPipe para obter landmarks
    results_hands = hands.process(rgb)
    results_pose = pose.process(rgb)

    # Lista que vai guardar as coordenadas (x, y, z) das mãos
    hand_landmarks_flat = []

    # Extração dos landmarks das mãos
    if results_hands.multi_hand_landmarks:
        for idx, handLms in enumerate(results_hands.multi_hand_landmarks):
            # Adiciona todos os valores x, depois y, depois z dos 21 pontos da mão
            hand_landmarks_flat.extend([lm.x for lm in handLms.landmark] +      # Usou-se um loop e extend para adicionar uma mão de cada vez
                                       [lm.y for lm in handLms.landmark] +
                                       [lm.z for lm in handLms.landmark])
            
            # Desenhar os landmarks da mão no frame
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

    # Se não foram detetadas as 2 mãos -> Completar o vetor com zeros até 126 valores (para garantir o mesmo tamanho)
    while len(hand_landmarks_flat) < 126:  # 2 mãos × 21 landmarks × 3 (x, y, z)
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

    # Se o modo de gravação estiver ativo, guarda os landmarks normalizados deste frame
    if gravando:
        landmarks_normalizados = normalizar_landmarks(hand_landmarks_flat, pose_landmarks_flat)
        frames.append(landmarks_normalizados)

    # Mostrar na imagem se está a gravar ou não
    cv2.putText(frame, f"Gravando: {gravando}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255) if gravando else (255,255,255),2)
    cv2.imshow("Coletar Gestos Pose+Hands", frame)

    # Controlo através do teclado
    key = cv2.waitKey(1) & 0xFF

    # Alternar entre começar/parar a gravação
    if key == ord('s'):
        gravando = not gravando

        # Quando para de gravar, guarda os frames num ficheiro .npy
        if not gravando and len(frames) > 0:
            filename = f"{GESTO}_{int(time.time())}.npy"
            np.save(os.path.join(DATA_DIR, filename), np.array(frames))
            print(f"Sequência de {len(frames)} frames guardada em {filename}")
            frames = [] # Limpa para a próxima sequência
        elif gravando:
            print("Gravação iniciada...")

    # Sair do programa
    elif key == ord('q'):
        break

# Libertar a câmara e fechar as janelas abertas pelo OpenCV
cap.release()
cv2.destroyAllWindows()
