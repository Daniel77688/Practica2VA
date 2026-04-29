import cv2
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from skimage.feature import hog
from ocr_classifier import OCRClassifier


class HogNormalBayesClassifier(OCRClassifier):
    def __init__(self, ocr_char_size=(25, 25), orientations=9, pixels_per_cell=(5, 5), cells_per_block=(2, 2)):
        super().__init__(ocr_char_size)
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block
        self.lda = None
        self.classifier = None
        self.classifier_name = (f"HoG(orient={orientations}, "
                                f"ppc={pixels_per_cell}, cpb={cells_per_block}) "
                                f"+ LDA + NormalBayes")

    def _extract_hog(self, img):
        # Extracción del descriptor HoG:
        # block_norm='L2-Hys' aplica normalización por bloque (más robusta frente a variaciones de contraste).
        # Ref: https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_hog.html
        features = hog(
            img,
            orientations=self.orientations,
            pixels_per_cell=self.pixels_per_cell,
            cells_per_block=self.cells_per_block,
            block_norm='L2-Hys',
            feature_vector=True
        )
        return features

    def train(self, images_dict):
        # Paso 1: Extracción de descriptores HoG 
        X = []
        y = []

        for char, images in images_dict.items():
            label = self.char2label(char)
            for img in images:
                hog_features = self._extract_hog(img)
                X.append(hog_features)
                y.append(label)

        X = np.array(X, dtype=np.float64)
        y = np.array(y, dtype=np.int32)

        print(f"Matriz de características HoG: {X.shape}")
        print(f"Número de clases: {len(np.unique(y))}")

        # Paso 2: Reducción de dimensionalidad con LDA 
        self.lda = LinearDiscriminantAnalysis()
        X_lda = self.lda.fit_transform(X, y)

        print(f"Dimensión tras LDA: {X_lda.shape[1]}")

        # Paso 3: Entrenamiento del clasificador Bayesiano Normal (OpenCV)
        # NormalBayesClassifier modela cada clase con una distribución gaussiana multivariante.
        # REQUISITO: OpenCV ml exige np.float32 para features y np.int32 para labels.
        # Ref: https://docs.opencv.org/4.x/dc/dd6/ml_intro.html
        self.classifier = cv2.ml.NormalBayesClassifier_create()
        self.classifier.train(X_lda.astype(np.float32), cv2.ml.ROW_SAMPLE, y)

        return X_lda, y

    def predict(self, img):
        if self.lda is None or self.classifier is None:
            raise ValueError("Clasificador no entrenado")

        hog_features = self._extract_hog(img).reshape(1, -1).astype(np.float64)
        x_lda = self.lda.transform(hog_features).astype(np.float32)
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
                hog_features = self._extract_hog(img)
                X.append(hog_features)
                gt_labels.append(label)

        X = np.array(X, dtype=np.float64)
        gt_labels = np.array(gt_labels, dtype=np.int32)

        # Proyectar con LDA y predecir en bloque
        X_lda = self.lda.transform(X).astype(np.float32)
        _, results = self.classifier.predict(X_lda)
        predicted_labels = results.flatten().astype(np.int32)

        return gt_labels, predicted_labels