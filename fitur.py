"""Ekstraksi fitur bersama (training & pengujian identik).
Segmentasi: energi tepi (Sobel) + komponen terhubung + convex hull, karena botol bening
tidak dapat dipisahkan dari background dengan ambang intensitas (Otsu)."""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

FITUR = ['Mean_S', 'Mean_V', 'Contrast', 'Homogeneity', 'Highlight', 'Edge_Dens']
W, H = 270, 480


def _edge_map(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 1.2)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return np.sqrt(gx ** 2 + gy ** 2)


def segmentasi(img, k=5.0, dil=21, frac=0.30, sig=8):
    e = _edge_map(img)
    med = np.median(e)
    mad = np.median(np.abs(e - med)) * 1.4826
    m = (e > max(med + k * mad, 6.0)).astype(np.uint8) * 255
    for ks in [(int(W * 0.5), 1), (1, int(H * 0.6))]:      # buang garis panjang (tepi meja/dinding)
        ln = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, ks))
        m = cv2.subtract(m, cv2.dilate(ln, np.ones((5, 5), np.uint8)))
    m[:6, :] = 0; m[-6:, :] = 0; m[:, :6] = 0; m[:, -6:] = 0
    md = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil, dil)))
    n, lab, _, _ = cv2.connectedComponentsWithStats(md)
    if n <= 1:
        return None, None
    scores = [e[(lab == i) & (m > 0)].sum() for i in range(1, n)]
    best = int(np.argmax(scores)) + 1
    bx, by, bw, bh = cv2.boundingRect((lab == best).astype(np.uint8))
    keep = np.zeros(m.shape, bool)
    for i in range(1, n):
        if i == best or scores[i - 1] >= 0.10 * scores[best - 1]:
            x, y, w, h = cv2.boundingRect((lab == i).astype(np.uint8))
            gx_ = max(0, max(bx, x) - min(bx + bw, x + w)); gy_ = max(0, max(by, y) - min(by + bh, y + h))
            if i == best or (gx_ < 40 and gy_ < 60):
                keep |= (lab == i)
    core = (m > 0) & keep
    dens = cv2.GaussianBlur(core.astype(np.float32), (0, 0), sig)
    dm = (dens > frac * dens.max()).astype(np.uint8) * 255
    dm = cv2.dilate(dm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    cs, _ = cv2.findContours(dm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None, None
    hull = cv2.convexHull(np.vstack(cs))
    mask = np.zeros(m.shape, np.uint8)
    cv2.drawContours(mask, [hull], -1, 255, -1)
    return mask, hull


def ekstrak(img):
    if img is None:
        return None
    img = cv2.resize(img, (W, H))
    mask, c = segmentasi(img)
    if mask is None:
        return None
    area = cv2.contourArea(c) / (W * H)
    if area < 0.02 or area > 0.97:          # objek hilang / seluruh frame
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    inside = mask > 0
    mean_s = cv2.mean(hsv[:, :, 1], mask=mask)[0]
    mean_v = cv2.mean(hsv[:, :, 2], mask=mask)[0]
    x, y, w, h = cv2.boundingRect(c)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[y:y + h, x:x + w]
    q = (gray // 16).astype(np.uint8)
    glcm = graycomatrix(q, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=16, symmetric=True, normed=True)
    highlight = float((hsv[:, :, 2][inside] > 240).mean())      # porsi piksel sangat terang (pantulan)
    edge_dens = float(_edge_map(img)[inside].mean())            # kerapatan tepi di dalam botol
    vals = [mean_s, mean_v, graycoprops(glcm, 'contrast').mean(),
            graycoprops(glcm, 'homogeneity').mean(), highlight, edge_dens]
    return dict(zip(FITUR, vals))