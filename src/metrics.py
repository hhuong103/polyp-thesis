"""Binary, per-image metrics shared by training, calibration and the API."""
import cv2
import numpy as np


def scores(pred, gold):
    pred, gold = np.asarray(pred, dtype=bool), np.asarray(gold, dtype=bool)
    if pred.shape != gold.shape or pred.ndim != 2:
        raise ValueError('Prediction and ground truth must have the same 2D shape')
    tp = int(np.count_nonzero(pred & gold))
    fp = int(np.count_nonzero(pred & ~gold))
    fn = int(np.count_nonzero(~pred & gold))
    return {'dice': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0,
            'iou': tp / (tp + fp + fn) if tp + fp + fn else 1.0,
            'false_positive_pixels': fp, 'false_negative_pixels': fn}


def restore_mask(probability, shape, threshold=.5):
    if not 0 < threshold < 1:
        raise ValueError('Threshold must be strictly between 0 and 1')
    pred = (np.asarray(probability) >= threshold).astype(np.uint8)
    return cv2.resize(pred, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def assess_severity(pred, probability=None):
    """Estimate polyp severity (none / mild / moderate / severe) from segmentation mask morphology."""
    mask = np.asarray(pred, dtype=bool)
    if mask.ndim != 2:
        raise ValueError('Prediction mask must be a 2D array')
    height, width = mask.shape
    total_pixels = height * width
    fg_pixels = int(np.count_nonzero(mask))
    if fg_pixels == 0 or total_pixels == 0:
        return {
            'level': 'none',
            'binary_level': 'none',
            'label': 'No polyp detected',
            'binary_label': 'Not detected',
            'badge': 'NOT DETECTED',
            'score': 0.0,
            'area_percent': 0.0,
            'diameter_percent': 0.0,
            'border_irregularity': 0.0,
            'lesion_count': 0,
            'mean_confidence': 0.0 if probability is not None else None,
            'reasons': [
                'No pixels exceeded the 0.5 segmentation threshold'
                if probability is not None
                else 'No foreground polyp pixels present in the Ground Truth mask'
            ],
            'recommendation': (
                'No suspected polyp region was detected in this frame. '
                'If clinically suspected, review alternative views or compare against a Ground Truth mask.'
                if probability is not None
                else 'No polyp region is marked in the uploaded Ground Truth mask.'
            ),
        }

    area_percent = round(fg_pixels / total_pixels * 100.0, 3)
    binary_u8 = mask.astype(np.uint8)
    contours, _ = cv2.findContours(binary_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_region_area = max(16, int(0.0005 * total_pixels))
    valid_contours = [c for c in contours if cv2.contourArea(c) >= min_region_area] or list(contours)
    lesion_count = len(valid_contours)

    largest = max(valid_contours, key=cv2.contourArea)
    contour_area = float(cv2.contourArea(largest))
    perimeter = float(cv2.arcLength(largest, True))
    circularity = (4.0 * np.pi * contour_area / (perimeter * perimeter)) if perimeter > 0 else 1.0
    if contour_area <= 0:
        circularity = 1.0
    border_irregularity = round(float(np.clip(1.0 - circularity, 0.0, 1.0)), 3)

    _, _, bw, bh = cv2.boundingRect(largest)
    frame_diag = float(np.hypot(width, height))
    diameter_percent = round(float(np.hypot(bw, bh) / frame_diag * 100.0), 2) if frame_diag > 0 else 0.0

    mean_confidence = None
    if probability is not None:
        prob_arr = np.asarray(probability, dtype=np.float32)
        if prob_arr.shape != mask.shape:
            prob_arr = cv2.resize(prob_arr, (width, height), interpolation=cv2.INTER_LINEAR)
        mean_confidence = round(float(np.clip(prob_arr[mask].mean(), 0.0, 1.0)), 3)

    area_score = min(100.0, (area_percent / 28.0) * 100.0)
    diameter_score = min(100.0, (diameter_percent / 65.0) * 100.0)
    irregularity_score = min(100.0, (border_irregularity / 0.45) * 100.0)
    multiplicity_score = min(100.0, max(0, lesion_count - 1) * 50.0)
    score = round(
        0.55 * area_score
        + 0.20 * diameter_score
        + 0.15 * irregularity_score
        + 0.10 * multiplicity_score,
        1,
    )

    binary_level = 'severe' if score >= 50.0 else 'mild'
    binary_label = 'Severe' if binary_level == 'severe' else 'Mild'

    if score < 40.0:
        level = 'mild'
        label = 'Mild severity'
        badge = 'MILD · LOW RISK'
        recommendation = (
            'Small lesion with relatively compact morphology (Assessment: Mild). '
            'Routine surveillance or endoscopic polypectomy may be considered per clinical guidance.'
        )
    elif score < 65.0:
        level = 'moderate'
        label = f'Moderate severity ({binary_label})'
        badge = 'MODERATE · FOLLOW-UP'
        recommendation = (
            'Moderate lesion size or increasing border complexity. '
            'Gastroenterology specialist review and histopathological biopsy are recommended.'
        )
    else:
        level = 'severe'
        label = 'Severe condition'
        badge = 'SEVERE · HIGH RISK'
        recommendation = (
            'Large lesion occupying a substantial area of the frame, multifocal involvement, or highly irregular borders (Assessment: Severe). '
            'Prompt endoscopic intervention and histopathological biopsy are strongly recommended.'
        )

    reasons = []
    if area_percent < 8.0:
        reasons.append(f'Small polyp area ({area_percent}% of frame)')
    elif area_percent < 20.0:
        reasons.append(f'Moderate polyp area ({area_percent}% of frame)')
    else:
        reasons.append(f'Large polyp area ({area_percent}% of frame)')

    reasons.append(f'Relative lesion diameter is {diameter_percent}% of frame diagonal')

    if border_irregularity < 0.28:
        reasons.append(f'Relatively smooth/regular contour (irregularity {border_irregularity})')
    else:
        reasons.append(f'Irregular/complex border contour (irregularity {border_irregularity})')

    if lesion_count > 1:
        reasons.append(f'Multifocal lesions detected ({lesion_count} distinct regions)')
    else:
        reasons.append('Single focal lesion (1 concentrated region)')

    return {
        'level': level,
        'binary_level': binary_level,
        'label': label,
        'binary_label': binary_label,
        'badge': badge,
        'score': score,
        'area_percent': area_percent,
        'diameter_percent': diameter_percent,
        'border_irregularity': border_irregularity,
        'lesion_count': lesion_count,
        'mean_confidence': mean_confidence,
        'reasons': reasons,
        'recommendation': recommendation,
    }
