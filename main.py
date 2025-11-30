import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import time
from entrenamiento_1_9 import predict_digit

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QApplication, QLabel, QWidget, QHBoxLayout,
    QVBoxLayout, QPushButton
)
from PyQt5.QtGui import QImage, QPixmap

import sys
import os

# -------- FUNCION PARA RUTAS EN EXE --------
def resource_path(rel_path):
    """Devuelve la ruta correcta tanto en Python normal como en el .exe"""
    if hasattr(sys, '_MEIPASS'):
        return os.path.join(sys._MEIPASS, rel_path)
    return rel_path


# -------- FUNCIONES ORIGINALES --------
def count_fingers(landmarks):
    tips = [8, 12, 16, 20]
    cnt = 0
    for tip in tips:
        if landmarks[tip].y < landmarks[tip - 2].y:
            cnt += 1
    return cnt


def preprocess_canvas(mini_canvas_bgr):
    gray = cv2.cvtColor(mini_canvas_bgr, cv2.COLOR_BGR2GRAY)
    inv = 255 - gray
    _, thresh = cv2.threshold(inv, 50, 255, cv2.THRESH_BINARY)
    ys, xs = np.where(thresh > 0)
    if len(xs) == 0:
        return None

    x0, x1 = np.min(xs), np.max(xs)
    y0, y1 = np.min(ys), np.max(ys)
    crop = inv[y0:y1 + 1, x0:x1 + 1]

    h, w = crop.shape
    scale = 20.0 / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(crop, (new_w, new_h))

    canvas28 = np.zeros((28, 28), dtype=np.uint8)
    x_off = (28 - new_w) // 2
    y_off = (28 - new_h) // 2
    canvas28[y_off:y_off + new_h, x_off:x_off + new_w] = resized

    return canvas28.astype(np.float32) / 255.0


# -------- INTERFAZ PyQt5 COMPLETA --------
class AirDrawUI(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("AirDraw IA — Interfaz Futurista")
        self.setStyleSheet("background-color: #10131a; color: white;")

        # Cámara
        self.cap = cv2.VideoCapture(0)

        # Canvas
        self.canvas = None
        self.mini_canvas = np.ones((240, 426, 3), dtype=np.uint8) * 255
        self.prev_x, self.prev_y = None, None

        self.draw_color = (255, 0, 0)
        self.last_pred = ""
        self.last_conf = 0.0
        self.last_pred_time = 0.0
        self.cooldown = 1.5

        # Modelo con ruta dinámica
        try:
            model_path = resource_path("mnist_1_9_cnn.h5")
            self.model = tf.keras.models.load_model(model_path)
        except Exception as e:
            print("Error cargando modelo:", e)
            self.model = None

        # MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(max_num_hands=1)

        # -------- INTERFAZ GRÁFICA --------
        layout = QHBoxLayout()

        # CAMARA
        self.label_camera = QLabel()
        self.label_camera.setStyleSheet("border: 2px solid #00aaff;")
        layout.addWidget(self.label_camera)

        # PANEL DERECHO
        right_panel = QVBoxLayout()

        # TÍTULO
        titulo = QLabel("INTELIGENCIA ARTIFICIAL")
        titulo.setStyleSheet("font-size: 32px; font-weight: bold; color: #00d4ff;")
        titulo.setAlignment(Qt.AlignCenter)

        # IMAGEN DECORATIVA con ruta dinámica
        img_label = QLabel()
        logo_path = resource_path("logo.png")
        img = QPixmap(logo_path)
        if not img.isNull():
            img_label.setPixmap(img.scaled(400, 600))
        img_label.setStyleSheet("border: 2px solid #00aaff;")

        # BOTÓN RECONOCER
        self.btn_reconocer = QPushButton("Reconocer Número")
        self.btn_reconocer.setStyleSheet("""
            QPushButton {
                background-color: #00aaff;
                color: black;
                font-size: 22px;
                font-weight: bold;
                padding: 12px;
                border-radius: 12px;
            }
            QPushButton:hover {
                background-color: #00e0ff;
            }
        """)
        self.btn_reconocer.clicked.connect(self.predict_by_button)

        # LABEL RESULTADO
        self.label_resultado = QLabel("Predicción: ...")
        self.label_resultado.setStyleSheet("font-size: 26px; color: #00ffcc;")
        self.label_resultado.setAlignment(Qt.AlignCenter)

        # AGREGAR AL PANEL DERECHO
        right_panel.addWidget(titulo)
        right_panel.addWidget(img_label)
        right_panel.addWidget(self.btn_reconocer)
        right_panel.addWidget(self.label_resultado)

        layout.addLayout(right_panel)
        self.setLayout(layout)

        # Timer
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(15)


    def predict_by_button(self):
        if self.model is None:
            self.label_resultado.setText("Modelo no cargado")
            return

        proc = preprocess_canvas(self.mini_canvas)
        if proc is None:
            self.label_resultado.setText("No hay dibujo para reconocer")
            return

        digit, conf = predict_digit(self.model, proc)
        self.label_resultado.setText(f"Predicción: {digit} | Conf: {conf:.2f}")


    # -------- LOOP PRINCIPAL --------
    def update_frame(self):
        ok, frame = self.cap.read()
        if not ok:
            return

        frame = cv2.flip(frame, 1)

        # Crear canvas si es necesario
        if self.canvas is None or self.canvas.shape != frame.shape:
            self.canvas = np.zeros_like(frame)

        # Procesar mano
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)

        if result.multi_hand_landmarks:
            lm = result.multi_hand_landmarks[0].landmark
            h, w, _ = frame.shape

            cx = int(lm[8].x * w)
            cy = int(lm[8].y * h)

            fingers = count_fingers(lm)

            # Borrar
            if fingers == 4:
                self.canvas[:] = 0
                self.mini_canvas[:] = 255
                self.prev_x, self.prev_y = None, None
                self.last_pred = ""

            # Dibujar
            elif fingers == 1:
                if self.prev_x is None:
                    self.prev_x, self.prev_y = cx, cy

                cv2.line(self.canvas, (self.prev_x, self.prev_y), (cx, cy), self.draw_color, 15)

                mpx, mpy = self.prev_x // 3, self.prev_y // 3
                mx, my = cx // 3, cy // 3
                cv2.line(self.mini_canvas, (mpx, mpy), (mx, my), self.draw_color, 6)

                self.prev_x, self.prev_y = cx, cy

            # Predicción automática con 2 dedos
            elif fingers == 2:
                now = time.time()
                if self.model and now - self.last_pred_time > self.cooldown:
                    proc = preprocess_canvas(self.mini_canvas)
                    if proc is not None:
                        d, c = predict_digit(self.model, proc)
                        self.label_resultado.setText(f"Predicción: {d} | Conf: {c:.2f}")
                        self.last_pred_time = now

        else:
            self.prev_x, self.prev_y = None, None

        # Hacer overlay
        self.canvas = cv2.resize(self.canvas, (frame.shape[1], frame.shape[0]))
        combined = cv2.addWeighted(frame, 0.6, self.canvas, 0.7, 0)

        # Mostrar en PyQt
        qimg = QImage(
            combined.data, combined.shape[1], combined.shape[0],
            combined.strides[0], QImage.Format_BGR888
        )
        self.label_camera.setPixmap(QPixmap.fromImage(qimg))




if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = AirDrawUI()
    win.show()
    sys.exit(app.exec_())

