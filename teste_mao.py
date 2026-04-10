import cv2
import mediapipe as mp

# Configurações do MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

# Abrir a Webcam
cap = cv2.VideoCapture(0)

print("Abrindo a câmera... Posicione sua mão na frente dela.")
print("Pressione 'q' para fechar.")

while cap.isOpened():
    success, img = cap.read()
    if not success:
        print("Erro ao acessar a webcam.")
        break

    # Inverter a imagem horizontalmente (efeito espelho) e converter para RGB
    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Processar a imagem
    results = hands.process(img_rgb)

    # Se detectar mãos, desenhar os pontos
    if results.multi_hand_landmarks:
        for hand_lms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_lms, mp_hands.HAND_CONNECTIONS)

    # Mostrar na tela
    cv2.imshow("Teste de Captura - Libras", img)

    # Fechar com a tecla 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()