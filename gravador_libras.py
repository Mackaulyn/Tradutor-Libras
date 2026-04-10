import cv2
import mediapipe as mp
import csv
import os

# Configurações do MediaPipe (Agora para 2 mãos)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

print("=== GRAVADOR DE SINAIS LIBRAS ===")
print("Instruções:")
print("1. Digite o nome do sinal (ex: LETRA_A)")
print("2. Faça o sinal na câmera")
print("3. Pressione 'S' para SALVAR os pontos")
print("4. Pressione 'Q' para SAIR")

nome_sinal = input("Qual sinal vamos gravar agora? ").upper()

while cap.isOpened():
    success, img = cap.read()
    if not success: break

    img = cv2.flip(img, 1)
    results = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    if results.multi_hand_landmarks:
        for hand_lms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_lms, mp_hands.HAND_CONNECTIONS)
            
        # Pressione 's' para salvar
        if cv2.waitKey(1) & 0xFF == ord('s'):
            lista_pontos = []
            
            # Garante sempre 2 mãos (21 pontos x 3 coord x 2 mãos = 126 valores)
            for hand_idx in range(2):
                if hand_idx < len(results.multi_hand_landmarks):
                    for lm in results.multi_hand_landmarks[hand_idx].landmark:
                        lista_pontos.extend([lm.x, lm.y, lm.z])
                else:
                    # Se não tiver a 2ª mão, preenche com zeros
                    lista_pontos.extend([0] * 63)
            
            arquivo_existe = os.path.isfile('dados_libras.csv')
            with open('dados_libras.csv', mode='a', newline='') as f:
                writer = csv.writer(f)
                if not arquivo_existe:
                    # AQUI ESTAVA O ERRO: Agora é range(126)
                    header = ['label'] + [f'p_{i}' for i in range(126)]
                    writer.writerow(header)
                writer.writerow([nome_sinal] + lista_pontos)
            
            print(f"✅ Sinal '{nome_sinal}' gravado com 126 pontos!")

    cv2.imshow("Gravador de Dados - Libras", img)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()