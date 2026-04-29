import argparse
import os
import string
import time
import matplotlib.pyplot as plt
import cv2
import numpy as np
import sklearn.metrics
from lda_normal_bayes_classifier import LdaNormalBayesClassifier
from pca_knn_classifier import PcaKnnClassifier
from hog_normal_bayes_classifier import HogNormalBayesClassifier

def preprocess_char_image(img, char_size=(25, 25)):
    # 1. Umbralizado adaptativo (binarización inversa: carácter blanco, fondo negro)
    thresh = cv2.adaptiveThreshold(
        img, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11, 2
    )

    # 2. Búsqueda de contornos externos
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        # 3. Recortar por el boundingRect del contorno de mayor área
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        char_roi = img[y:y+h, x:x+w]
    else:
        # Fallback: usar la imagen completa
        char_roi = img

    # 4. Redimensionar a tamaño fijo (25x25) → vector de 625 niveles de gris
    char_roi = cv2.resize(char_roi, char_size)

    return char_roi


def load_ocr_data(data_path, char_size=(25, 25)):
    images_dict = {}

    # Construir la lista de (carácter, ruta_relativa) para los 62 caracteres
    char_dirs = []
    for d in '0123456789':
        char_dirs.append((d, d))
    for u in string.ascii_uppercase:
        char_dirs.append((u, os.path.join('may', u)))
    for l in string.ascii_lowercase:
        char_dirs.append((l, os.path.join('min', l)))

    total_loaded = 0
    t0 = time.time()
    print(f"Cargando datos desde {data_path}")

    for char, rel_path in char_dirs:
        full_path = os.path.join(data_path, rel_path)
        if not os.path.exists(full_path):
            print(f"No existe: {full_path}")
            continue

        images_dict[char] = []
        file_list = sorted([f for f in os.listdir(full_path) if f.endswith('.png')])

        for img_name in file_list:
            img = cv2.imread(os.path.join(full_path, img_name), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            char_roi = preprocess_char_image(img, char_size)
            images_dict[char].append(char_roi)
            total_loaded += 1

    elapsed = time.time() - t0
    print(f"Total: {total_loaded} imágenes cargadas en {elapsed:.1f}s")

    return images_dict


def plot_confusion_matrix(cm, labels=None, title='Confusion matrix', cmap='Blues'):
    plt.figure(figsize=(14, 12))
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    if labels is not None:
        tick_marks = np.arange(len(labels))
        plt.xticks(tick_marks, labels, rotation=90, fontsize=6)
        plt.yticks(tick_marks, labels, fontsize=6)
    else:
        tick_marks = np.arange(cm.shape[0])
        plt.xticks(tick_marks, range(cm.shape[0]), fontsize=6)
        plt.yticks(tick_marks, range(cm.shape[0]), fontsize=6)
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.colorbar()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description='Trains and executes a given classifier for OCR over testing images')
    parser.add_argument(
        '--classifier', type=str, default="lda_bayes",
        help='Classifier: lda_bayes | pca_knn | hog_bayes')
    parser.add_argument(
        '--train_path', default="./train_ocr",
        help='Select the training data dir')
    parser.add_argument(
        '--validation_path', default="./test_ocr",
        help='Select the validation data dir')

    args = parser.parse_args()

    # 1) Cargar las imágenes de entrenamiento y sus etiquetas.
    # Se aplica: umbralizar + findContours + boundingRect + resize(25x25)
    print("\nPASO 1: Cargando imágenes de entrenamiento")
    train_images_dict = load_ocr_data(args.train_path)

    # 2) Cargar datos de validación y sus etiquetas.
    # Mismo preprocesamiento que en entrenamiento.
    print("\nPASO 2: Cargando imágenes de validación")
    val_images_dict = load_ocr_data(args.validation_path)

    # 3) Entrenar clasificador
    print(f"\nPASO 3: Entrenando clasificador '{args.classifier}'")

    if args.classifier == "lda_bayes":
        clf = LdaNormalBayesClassifier(ocr_char_size=(25, 25))
    elif args.classifier == "pca_knn":
        clf = PcaKnnClassifier(ocr_char_size=(25, 25), n_components=61, k=5)
    elif args.classifier == "hog_bayes":
        clf = HogNormalBayesClassifier(ocr_char_size=(25, 25))
    else:
        print(f"Clasificador '{args.classifier}' no reconocido, usando lda_bayes.")
        clf = LdaNormalBayesClassifier(ocr_char_size=(25, 25))

    t0 = time.time()
    clf.train(train_images_dict)
    print(f"Tiempo de entrenamiento: {time.time() - t0:.1f}s")

    # 4) Ejecutar el clasificador sobre los datos de validación
    # Se usa predict_batch para mayor eficiencia (LDA en bloque).
    print("\nPASO 4: Evaluando clasificador sobre datos de validación")
    t0 = time.time()
    gt_labels, predicted_labels = clf.predict_batch(val_images_dict)
    print(f"Tiempo de predicción: {time.time() - t0:.1f}s")

    # 5) Evaluar los resultados
    print("\nPASO 5: Resultados de la evaluación")

    # Accuracy
    accuracy = sklearn.metrics.accuracy_score(gt_labels, predicted_labels)
    print(f"Accuracy = {accuracy * 100:.2f}%")

    # Classification report (precision, recall, f1-score por clase)
    all_chars = '0123456789' + string.ascii_letters
    target_names = [f"'{c}' ({i+1})" for i, c in enumerate(all_chars)]

    # Solo incluir las clases que aparecen en los datos
    unique_labels = sorted(set(gt_labels) | set(predicted_labels))
    filtered_names = [target_names[l-1] for l in unique_labels]

    print("Classification Report (por clase):")
    print(sklearn.metrics.classification_report(
        gt_labels, predicted_labels,
        labels=unique_labels,
        target_names=filtered_names
    ))

    # Confusion matrix
    cm = sklearn.metrics.confusion_matrix(gt_labels, predicted_labels, labels=unique_labels)
    plot_confusion_matrix(cm, labels=filtered_names, title=f'Confusion Matrix - {args.classifier}')
    plt.savefig("confusion_matrix.png", dpi=150, bbox_inches='tight')
    plt.show()