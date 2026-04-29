import cv2
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from ocr_classifier import OCRClassifier


class LdaNormalBayesClassifier(OCRClassifier):
    def __init__(self, ocr_char_size=(25, 25)):
        super().__init__(ocr_char_size)
        self.lda = None
        self.classifier = None
        self.classifier_name = "LDA + NormalBayes"

    def train(self, images_dict):
        # Paso 1: Extracción de vectores de características 
        # Cada imagen de 25x25 se aplana a un vector fila de 625 columnas.
        X = []
        y = []

        for char, images in images_dict.items():
            label = self.char2label(char)
            for img in images:
                # Vector fila de 625 columnas (niveles de gris 0-255)
                X.append(img.flatten())
                y.append(label)

        # Matriz C de características (n_muestras x 625) y vector E de etiquetas
        X = np.array(X, dtype=np.float64)   # scikit-learn trabaja con float64
        y = np.array(y, dtype=np.int32)

        print(f"Matriz de características: {X.shape}")
        print(f"Número de clases: {len(np.unique(y))}")

        # Paso 2: Reducción de dimensionalidad con LDA 
        # LDA proyecta los 625 píxeles al subespacio de máxima separabilidad entre clases.
        # Número máximo de componentes = N_clases - 1 = 61.
        # Ref: https://scikit-learn.org/stable/modules/lda_qda.html
        self.lda = LinearDiscriminantAnalysis()
        X_lda = self.lda.fit_transform(X, y)

        # Paso 3: Entrenamiento del clasificador Bayesiano Normal (OpenCV) 
        # NormalBayesClassifier asume distribución gaussiana por clase.
        # REQUISITO: OpenCV ml exige np.float32 para features y np.int32 para labels.
        # Ref: https://docs.opencv.org/4.x/dc/dd6/ml_intro.html
        self.classifier = cv2.ml.NormalBayesClassifier_create()
        self.classifier.train(X_lda.astype(np.float32), cv2.ml.ROW_SAMPLE, y)

        return X_lda, y

    def predict(self, img):
        if self.lda is None or self.classifier is None:
            raise ValueError("Clasificador no entrenado")

        # Aplanar a vector fila y proyectar con LDA
        x = img.flatten().reshape(1, -1).astype(np.float64)
        x_lda = self.lda.transform(x).astype(np.float32)

        # Predecir con Normal Bayes de OpenCV
        _, results = self.classifier.predict(x_lda)

        return int(results[0, 0])

    def predict_batch(self, images_dict):
        if self.lda is None or self.classifier is None:
            raise ValueError("Clasificador no entrenado")

        X = []
        gt_labels = []

        for char, images in images_dict.items():
            label = self.char2label(char)
            for img in images:
                X.append(img.flatten())
                gt_labels.append(label)

        X = np.array(X, dtype=np.float64)
        gt_labels = np.array(gt_labels, dtype=np.int32)

        # Proyectar todo el bloque con LDA de una vez
        X_lda = self.lda.transform(X).astype(np.float32)

        # Predecir todo el bloque de una vez con OpenCV
        _, results = self.classifier.predict(X_lda)
        predicted_labels = results.flatten().astype(np.int32)

        return gt_labels, predicted_labels