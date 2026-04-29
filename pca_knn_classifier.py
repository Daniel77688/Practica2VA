import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from ocr_classifier import OCRClassifier


class PcaKnnClassifier(OCRClassifier):
    def __init__(self, ocr_char_size=(25, 25), n_components=61, k=5):
        super().__init__(ocr_char_size)
        self.n_components = n_components
        self.k = k
        self.pca = None
        self.classifier = None
        self.classifier_name = f"PCA({n_components}) + KNN(k={k})"

    def train(self, images_dict):
        # Paso 1: Extracción de vectores de características 
        # Idéntico al sistema básico: niveles de gris aplanados (625 columnas)
        X = []
        y = []

        for char, images in images_dict.items():
            label = self.char2label(char)
            for img in images:
                X.append(img.flatten())
                y.append(label)

        X = np.array(X, dtype=np.float64)
        y = np.array(y, dtype=np.int32)

        print(f"Matriz de características: {X.shape}")
        print(f"Número de clases: {len(np.unique(y))}")

        # Paso 2: Reducción de dimensionalidad con PCA 
        # PCA es NO supervisado: solo usa X para encontrar los ejes de máxima varianza.
        # A diferencia de LDA, no usa las etiquetas y no garantiza máxima separabilidad.
        # Ref: https://scikit-learn.org/stable/modules/decomposition.html#pca
        self.pca = PCA(n_components=self.n_components)
        X_pca = self.pca.fit_transform(X)

        print(f"Dimensión tras PCA: {X_pca.shape[1]}")
        print(f"Varianza explicada acumulada: {np.sum(self.pca.explained_variance_ratio_)*100:.1f}%")

        # Paso 3: Entrenamiento del clasificador KNN
        # KNN no aprende un modelo explícito: en predicción busca los k vecinos
        # más cercanos en el espacio PCA y vota por la clase mayoritaria.
        # n_jobs=-1 usa todos los núcleos de la CPU en paralelo.
        # Ref: https://scikit-learn.org/stable/modules/neighbors.html
        self.classifier = KNeighborsClassifier(n_neighbors=self.k, n_jobs=-1)
        self.classifier.fit(X_pca, y)

        print(f"KNN entrenado con k={self.k}")
        return X_pca, y

    def predict(self, img):
        if self.pca is None or self.classifier is None:
            raise ValueError("Clasificador no entrenado")

        x = img.flatten().reshape(1, -1).astype(np.float64)
        x_pca = self.pca.transform(x)
        y_pred = self.classifier.predict(x_pca)

        return int(y_pred[0])

    def predict_batch(self, images_dict):
        if self.pca is None or self.classifier is None:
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

        # Proyectar con PCA y predecir en bloque
        X_pca = self.pca.transform(X)
        predicted_labels = self.classifier.predict(X_pca).astype(np.int32)

        return gt_labels, predicted_labels