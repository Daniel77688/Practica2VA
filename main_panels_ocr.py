import argparse
import os
import time
import cv2
import numpy as np
from sklearn.linear_model import RANSACRegressor
from evaluar_clasificadores_OCR import load_ocr_data, preprocess_char_image
from lda_normal_bayes_classifier import LdaNormalBayesClassifier


def suppress_contained_rects(rects, overlap_thresh=0.7):
    if len(rects) < 2:
        return rects

    keep = [True] * len(rects)
    for i in range(len(rects)):
        if not keep[i]:
            continue
        xi, yi, wi, hi = rects[i]
        ai = wi * hi
        for j in range(len(rects)):
            if i == j or not keep[j]:
                continue
            xj, yj, wj, hj = rects[j]
            aj = wj * hj

            # Calcular intersección
            x1 = max(xi, xj)
            y1 = max(yi, yj)
            x2 = min(xi + wi, xj + wj)
            y2 = min(yi + hi, yj + hj)

            if x2 > x1 and y2 > y1:
                inter = (x2 - x1) * (y2 - y1)
                smaller = min(ai, aj)
                if inter / smaller > overlap_thresh:
                    # Eliminar el más pequeño
                    if ai < aj:
                        keep[i] = False
                    else:
                        keep[j] = False

    return [r for r, k in zip(rects, keep) if k]


def detect_characters(panel_img):
    if len(panel_img.shape) == 3:
        gray = cv2.cvtColor(panel_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = panel_img.copy()

    img_h, img_w = gray.shape[:2]

    # Umbralización adaptativa BINARY sobre la imagen original:
    # El texto blanco (brillante) queda como blanco en la máscara.
    # C=2 (suave, similar al entrenamiento) en vez de C=10 (demasiado agresivo).
    block = max(11, (min(img_h, img_w) // 8) | 1)  # blockSize impar, proporcional
    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block, -3
    )

    # RETR_LIST: encuentra TODOS los contornos (incluso dentro del borde).
    # Después suprimimos los rectángulos contenidos dentro de otros
    # (agujeros internos de O, D, B, A, 0, etc.).
    contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    char_rects = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        aspect = w / h if h > 0 else 0

        # Filtrar ruido y borde del panel
        if area < 20:
            continue
        if area > 0.12 * (img_h * img_w):
            continue
        if h < max(6, 0.03 * img_h):
            continue
        if h > 0.55 * img_h:
            continue
        if aspect < 0.1 or aspect > 1.5:
            continue

        # Filtrar detecciones pegadas al borde de la imagen
        # (son artefactos del marco del panel, no caracteres reales)
        margin = max(3, int(0.01 * min(img_h, img_w)))
        if x < margin or y < margin:
            continue
        if (x + w) > (img_w - margin) or (y + h) > (img_h - margin):
            continue

        char_rects.append((x, y, w, h))

    # Suprimir rectángulos contenidos dentro de otros (agujeros de letras).
    # Si rect A está mayormente dentro de rect B, eliminamos A.
    char_rects = suppress_contained_rects(char_rects)

    return char_rects, gray


def filter_rects_by_size(char_rects):
    if len(char_rects) < 3:
        return char_rects
    heights = [h for (_, _, _, h) in char_rects]
    median_h = np.median(heights)
    return [(x, y, w, h) for (x, y, w, h) in char_rects
            if median_h / 2.5 < h < median_h * 2.5]


def find_text_lines_ransac(char_rects, min_inliers=2):
    if not char_rects:
        return []

    heights = [h for (_, _, _, h) in char_rects]
    median_h = np.median(heights)
    residual_threshold = median_h * 0.5

    remaining = list(char_rects)
    lines = []

    while len(remaining) >= min_inliers:
        centers = np.array([(x + w / 2, y + h / 2) for (x, y, w, h) in remaining])
        cx = centers[:, 0].reshape(-1, 1)
        cy = centers[:, 1]

        if len(remaining) < 2:
            lines.append(list(remaining))
            break

        try:
            ransac = RANSACRegressor(
                residual_threshold=residual_threshold,
                min_samples=2, max_trials=300
            )
            ransac.fit(cx, cy)
            inlier_mask = ransac.inlier_mask_
        except Exception:
            lines.append(list(remaining))
            break

        inliers = [remaining[i] for i in range(len(remaining)) if inlier_mask[i]]
        outliers = [remaining[i] for i in range(len(remaining)) if not inlier_mask[i]]

        if len(inliers) < min_inliers:
            lines.append(list(remaining))
            break

        inliers.sort(key=lambda r: r[0])
        lines.append(inliers)
        remaining = outliers

    lines.sort(key=lambda line: np.mean([y + h / 2 for (x, y, w, h) in line]))
    return lines


def read_panel(panel_img, classifier, char_size=(25, 25)):
    char_rects, gray = detect_characters(panel_img)

    if not char_rects:
        return ""

    char_rects = filter_rects_by_size(char_rects)
    if not char_rects:
        return ""

    text_lines = find_text_lines_ransac(char_rects)

    line_strings = []
    for line in text_lines:
        line_text = ""
        for (x, y, w, h) in line:
            # 1. Recortar de la imagen original en grises
            char_roi = gray[y:y+h, x:x+w]

            # 2. INVERTIR: texto blanco→oscuro, fondo azul→claro
            #    Así queda como las imágenes de entrenamiento (oscuro sobre claro)
            char_roi = cv2.bitwise_not(char_roi)

            # 3. Normalizar contraste para que el fondo sea blanco (~255)
            #    y el texto sea oscuro (~0), como en entrenamiento
            char_roi = cv2.normalize(char_roi, None, 0, 255, cv2.NORM_MINMAX)

            # 4. Usar EXACTAMENTE el mismo preprocesamiento que en entrenamiento:
            #    adaptiveThreshold + findContours + boundingRect + resize(25x25)
            char_processed = preprocess_char_image(char_roi, char_size)

            # 5. Clasificar
            label = classifier.predict(char_processed)
            char = classifier.label2char(label)
            line_text += char

        if line_text:
            line_strings.append(line_text)

    return "+".join(line_strings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='OCR reading of cropped highway panels')
    parser.add_argument('--classifier', type=str, nargs="?", default="lda_bayes")
    parser.add_argument('--train_path', default="./train_ocr")
    parser.add_argument('--test_path', default="./test_ocr_panels")
    parser.add_argument('--output', default="./test_ocr_panels/resultado.txt")
    args = parser.parse_args()

    print("PASO 1: Cargando datos de entrenamiento")
    train_images_dict = load_ocr_data(args.train_path)

    print("\nPASO 2: Entrenando clasificador")
    clf = LdaNormalBayesClassifier(ocr_char_size=(25, 25))
    t0 = time.time()
    clf.train(train_images_dict)
    print(f"Tiempo de entrenamiento: {time.time() - t0:.1f}s")

    print("\nPASO 3: Procesando paneles")
    panel_files = sorted([f for f in os.listdir(args.test_path) if f.endswith('.png')])
    print(f"{len(panel_files)} imágenes.")

    results = []
    for i, fname in enumerate(panel_files):
        panel_img = cv2.imread(os.path.join(args.test_path, fname))
        if panel_img is None:
            continue
        h, w = panel_img.shape[:2]
        text_ocr = read_panel(panel_img, clf)
        results.append(f"{fname};0;0;{w};{h};panel;1.0;{text_ocr}")
        print(f"[{i+1:3d}/{len(panel_files)}] {fname:20s} -> {text_ocr}")

    with open(args.output, 'w', encoding='utf-8') as f:
        for line in results:
            f.write(line + '\n')

    print(f"\nResultado: {args.output}")