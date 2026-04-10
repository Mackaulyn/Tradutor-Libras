import cv2
import mediapipe as mp
import pickle
import numpy as np
import pyttsx3
import threading
import time

# 1. Inicializar Voz
def falar(texto):
    def acao():
        try:
            # Iniciamos o motor, falamos e fechamos IMEDIATAMENTE
            engine_local = pyttsx3.init()
            engine_local.say(texto)
            engine_local.runAndWait()
            # Del nos objetos ajuda a liberar memória RAM na hora
            del engine_local
        except:
            pass
    t = threading.Thread(target=acao, daemon=True)
    t.start()

# 2. Carregar o Modelo Treinado
modelo_dict = pickle.load(open('modelo_libras.p', 'rb'))
modelo = modelo_dict # Se salvou o objeto direto no script anterior

# 3. Configurar MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
ultima_letra = ""

while cap.isOpened():
    success, img = cap.read()
    if not success: break

    img = cv2.flip(img, 1)
    results = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    if results.multi_hand_landmarks:
        lista_pontos = []
        # Lógica para pegar as duas mãos (igual ao gravador)
        for hand_idx in range(2):
            if hand_idx < len(results.multi_hand_landmarks):
                for lm in results.multi_hand_landmarks[hand_idx].landmark:
                    lista_pontos.extend([lm.x, lm.y, lm.z])
            else:
                lista_pontos.extend([0] * 63)
        
        # 4. Fazer a Previsão
        previsao = modelo.predict([np.asarray(lista_pontos)])
        letra_atual = previsao[0]

        # Só fala se a letra mudar E se passou um tempinho (ex: 1.5 segundos)
        # Isso evita que ele tente falar "B" dez vezes seguidas enquanto você posiciona a mão
        if letra_atual != ultima_letra:
        # Só manda falar se o sinal mudou DE VERDADE
        # E damos um print no terminal para conferir sem lag
            print(f"Detectado: {letra_atual}")
            falar(letra_atual)
            ultima_letra = letra_atual
            time.sleep(0.5)
        
        # TRUQUE DO LAG: Forçamos o OpenCV a processar a imagem 
        # antes de qualquer outra coisa
        cv2.waitKey(1)

        # Desenhar na tela
        cv2.putText(img, f"Sinal: {letra_atual}", (10, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        for hand_lms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_lms, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Tradutor Libras com Voz", img)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()