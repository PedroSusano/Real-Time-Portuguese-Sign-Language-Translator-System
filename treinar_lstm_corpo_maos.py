import numpy as np
import os
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

# Diretório onde foram guardadas as sequências .npy criadas no ficheiro anterior (coletar_dados_corpo_maos.py)
DATA_DIR = "dados_gestos_pose_hands"

# Número de frames fixo que cada sequência deve ter
SEQ_LENGTH = 30

# Função para amostragem uniforme das sequências -> dado que as redes LSTM exigem input com dimensão fixa e os vídeos apresentam durações diferentes
def amostragem_uniforme(seq, target_len=SEQ_LENGTH):
    '''
    Ajusta o número de frames de uma sequência/vídeo para target_len.
    - Se a sequência tiver mais frames -> seleciona frames uniformemente espaçados.
    - Se tiver menos → repete o último frame até atingir target_len.
    '''
    seq = np.array(seq)

    # Caso 1 — sequência com frames suficientes
    if len(seq) >= target_len:
        # np.linspace cria índices igualmente espaçados entre 0 e len(seq)-1
        idxs = np.linspace(0, len(seq) - 1, target_len).astype(int)
        return seq[idxs]
    
    # Caso 2 — sequência curta: completa repetindo o último frame
    else:
        pad = np.tile(seq[-1], (target_len - len(seq),1))
        return np.vstack([seq, pad])

# Leitura dos ficheiros e preparação dos dados
X, y = [], [] # X = dados (sequências), y = classes (gestos)

# Percorrer todos os ficheiros na pasta de dados
for f in os.listdir(DATA_DIR):
    if f.endswith(".npy"):                              # Percorrer todos os ficheiros na pasta de dados
        gesto = f.split("_")[0]                         # Extrair o nome do gesto a partir do nome do ficheiro (ex: "abraco_1761952617.npy" -> "abraco")
        seq = np.load(os.path.join(DATA_DIR, f))        # Carregar o array (frames x landmarks)

        # Ignorar gravações muito curtas (menos de 5 frames)
        if len(seq) >= 5:
            seq_uniforme = amostragem_uniforme(seq, SEQ_LENGTH)
            X.append(seq_uniforme)
            y.append(gesto)

# Converter listas em arrays NumPy
X = np.array(X)
y = np.array(y)
print("Formato de X:", X.shape)
# Espera-se algo como: (n_amostras, 30, 225)
# n_amostras = nº de ficheiros gravados
# 30 = nº de frames por sequência
# 225 = nº de valores por frame (126 das mãos + 99 da pose)


# Codificação das classes (gestos)
# Transformar os nomes dos gestos (strings) em números inteiros (por ex: "abraco" -> 0, "dar" -> 1)
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Guardar o mapeamento das classes para serem usadas na fase de reconhecimento -> o modelo apenas dá o índice da classe mas nós queremos que apareça a palavra (por ex: le.classes_ = ['dar', 'abraco', 'apoiar', 'acompanhar'] se o modelo der índice 2 a palavra exibida vai ser apoiar)
np.save("classes.npy", le.classes_)

# Converter os rótulos numéricos para formato one-hot (por ex: [0, 1, 0, 0]) -> porque foi utilizado categorical_crossentropy na função loss, então para treino de classificação multi-classe o keras espera rótulos em formato one-hot
y_cat = to_categorical(y_encoded)

# Criação do modelo LSTM
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(SEQ_LENGTH, X.shape[2])),
    Dropout(0.3), # Dropout de 0.3 para desligar aleatoriamente 30% dos neurónios desta camada a cada batch (apenas durante o treino) -> utilizado para reduzir overfitting
    LSTM(64),     # Segunda camada do LSTM
    Dense(64, activation='relu'),
    Dense(len(np.unique(y_encoded)), activation='softmax') # A última camada usa softmax o que converte cada gesto em probabilidades
])

# Compilação do modelo — define o otimizador, função de perda e métrica
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
#es = EarlyStopping(monitor='val_loss', patience=40, restore_best_weights=True)

# Treino do modelo com 20% dos dados para validação
model.fit(X, y_cat, epochs=1282, batch_size=16, validation_split=0.2)#, callbacks=[es])

# Guardar o modelo
model.save("modelo_lstm_pose_hands.h5")
print("Modelo salvo com sucesso!")
