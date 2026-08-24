# Importacion de Librerias
#import numpy as np
import cv2 as cv
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

def cam():
    # Objeto que utiliza la camara para capturar fotogramas
    capture = cv.VideoCapture(0)

    try:
        #Validacion de la camara
        if not capture.isOpened():
            print('Error no se puede abrir la cámara')
            return

        cv.namedWindow('HandCam', cv.WINDOW_NORMAL)
        cv.resizeWindow('HandCam', 1000, 800)

        while True:
            # Capturar fotograma a fotograma
            ret, frame = capture.read()

            if not ret:
                print('No se pudo recibir el fotograma')
                break

            # Mostrar el frame
#           color = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            cv.imshow('HandCam', frame)
            if cv.waitKey(1) == ord('q'):
                break  
    
    finally:
        # Limpiar la captura
        capture.release()
        cv.destroyAllWindows()

cam()

def media_pipe_task():
    #ruta del modelo de media pipe
    model_path = 'model/hand_landmarker.task'
    try:

        base_option = mp.tasks.BaseOptions
        hand_land_maker = mp.tasks.vision.HandLandmarker
        hand_land_maker_options = mp.tasks.vision.HandLandmarkerOptions
        hand_land_maker_result = mp.tasks.vision.HandLandmarkerResult
        vision_run_mode = mp.tasks.vision.RunningMode

        options = hand_land_maker_options(
            base_option=base_option )

    finally:
        pass