import cv2
import numpy as np
import os

print("Christian Garcia Jimenez Nc = 0068")
# ==========================================
# DATOS DEL ALUMNO PARA TÍTULOS
# ==========================================
autor = "Christian Garcia Jimenez Nc = 0068"

# ==========================================
# 1. CONFIGURACIÓN DE RUTAS (Tu estructura)
# ==========================================
ruta_entrada = os.path.join("imagenes_entrada", "rostro.jpg")
carpeta_salida = "imagenes_salida"
os.makedirs(carpeta_salida, exist_ok=True)

# Cargar la imagen original
img_original = cv2.imread(ruta_entrada)

if img_original is None:
    raise FileNotFoundError(f"No se encontró la imagen en: {ruta_entrada}")

# Mostrar imagen original
cv2.imshow(f"1. Imagen Original - {autor}", img_original)
cv2.waitKey(0)

# ==========================================
# 2. SEPARACIÓN DE CANALES BGR
# ==========================================
canal_azul = img_original.copy()
canal_azul[:, :, 1] = 0
canal_azul[:, :, 2] = 0

canal_verde = img_original.copy()
canal_verde[:, :, 0] = 0
canal_verde[:, :, 2] = 0

canal_rojo = img_original.copy()
canal_rojo[:, :, 0] = 0
canal_rojo[:, :, 1] = 0

canales_bgr = np.hstack((canal_azul, canal_verde, canal_rojo))
cv2.imshow(f"2. Canales Blue - Green - Red - {autor}", canales_bgr)
cv2.waitKey(0)

# ==========================================
# 3. ESCALA DE GRISES
# ==========================================
img_gray = cv2.imread(ruta_entrada, cv2.IMREAD_GRAYSCALE)
cv2.imshow(f"3. Escala de Grises (1 canal) - {autor}", img_gray)
cv2.waitKey(0)

# ==========================================
# 4. DETECCIÓN DE ROSTRO Y OJOS
# ==========================================
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eyes_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

faces_detected = face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5)

if len(faces_detected) == 0:
    print("No se detectó ningún rostro en la imagen.")
    cv2.destroyAllWindows()
    exit()

(x, y, w, h) = faces_detected[0]

# Dibujar rectángulo verde alrededor del rostro
img_deteccion = img_original.copy()
cv2.rectangle(img_deteccion, (x, y), (x + w, y + h), (0, 255, 0), 2)
cv2.imshow(f"4. Deteccion de Rostro - {autor}", img_deteccion)
cv2.waitKey(0)

# Detectar ojos dentro de la región del rostro
roi_gray = img_gray[y:y+h, x:x+w]
eyes = eyes_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=5)

ojos_centros = []
for (ex, ey, ew, eh) in eyes:
    cv2.rectangle(img_deteccion, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 255, 255), 2)
    centro_x = x + ex + ew // 2
    centro_y = y + ey + eh // 2
    ojos_centros.append((centro_x, centro_y))

cv2.imshow(f"5. Deteccion de Ojos - {autor}", img_deteccion)
cv2.waitKey(0)

# ==========================================
# 5. ENDEREZAR / ROTAR IMAGEN
# ==========================================
angle = 0.0
if len(ojos_centros) >= 2:
    ojos_centros = sorted(ojos_centros[:2], key=lambda c: c[0])
    ojo_izq, ojo_der = ojos_centros[0], ojos_centros[1]
    
    dx = ojo_der[0] - ojo_izq[0]
    dy = ojo_der[1] - ojo_izq[1]
    angle = np.degrees(np.arctan2(dy, dx))

rows, cols = img_original.shape[:2]
M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
img_rotated = cv2.warpAffine(img_original, M, (cols, rows))

# Actualizar coordenadas del rostro a la imagen rotada
esquinas = np.array([
    [x, y, 1],
    [x + w, y, 1],
    [x, y + h, 1],
    [x + w, y + h, 1]
])
esquinas_rotadas = M.dot(esquinas.T).T

x_rot = int(np.min(esquinas_rotadas[:, 0]))
y_rot = int(np.min(esquinas_rotadas[:, 1]))
w_rot = int(np.max(esquinas_rotadas[:, 0])) - x_rot
h_rot = int(np.max(esquinas_rotadas[:, 1])) - y_rot

comparacion_rotacion = np.hstack((img_original, img_rotated))
cv2.imshow(f"6. Original vs Rotada ({angle:.2f} grados) - {autor}", comparacion_rotacion)
cv2.waitKey(0)

# ==========================================
# 6. VISTA PREVIA DE CUADROS Y RECORTE EXACTO (CUADRO INTERIOR)
# ==========================================
p = 25

# Coordenadas del cuadro interior (rostro exacto)
x_in1 = max(0, x_rot)
y_in1 = max(0, y_rot)
x_in2 = min(cols, x_rot + w_rot)
y_in2 = min(rows, y_rot + h_rot)

# Coordenadas del cuadro exterior (referencia con padding)
x1 = max(0, x_rot - p)
y1 = max(0, y_rot - p)
x2 = min(cols, x_rot + w_rot + p)
y2 = min(rows, y_rot + h_rot + p)

# Crear copia para mostrar ambos cuadros
img_cuadros_recorte = img_rotated.copy()
# Cuadro interior: área exacta que se recortará
cv2.rectangle(img_cuadros_recorte, (x_in1, y_in1), (x_in2, y_in2), (0, 255, 0), 2)
# Cuadro exterior: referencia con margen
cv2.rectangle(img_cuadros_recorte, (x1, y1), (x2, y2), (0, 255, 0), 2)

cv2.imshow(f"7. Area de Recorte (Cuadro Interior vs Padding) - {autor}", img_cuadros_recorte)
cv2.waitKey(0)

# Recortar usando las coordenadas del cuadro interior (y_in1:y_in2, x_in1:x_in2)
crop = img_rotated[y_in1:y_in2, x_in1:x_in2]
cv2.imwrite(os.path.join(carpeta_salida, "crop.jpg"), crop)
cv2.imshow(f"8. Rostro Recortado (crop.jpg) - {autor}", crop)
cv2.waitKey(0)

# ==========================================
# 7. REDIMENSIONAMIENTO
# ==========================================
ancho_final, alto_final = 224, 224

resize_cubic = cv2.resize(crop, (ancho_final, alto_final), interpolation=cv2.INTER_CUBIC)
resize_lanczos = cv2.resize(crop, (ancho_final, alto_final), interpolation=cv2.INTER_LANCZOS4)

cv2.imwrite(os.path.join(carpeta_salida, "rostro_final.jpg"), resize_lanczos)

comparacion_resize = np.hstack((resize_cubic, resize_lanczos))
cv2.imshow(f"9. Redimensionado: Cubic vs Lanczos - {autor}", comparacion_resize)
cv2.waitKey(0)

cv2.destroyAllWindows()
print("Proceso finalizado. Imágenes guardadas en la carpeta 'imagenes_salida'.")
print("Christian Garcia Jimenez Nc = 0068")