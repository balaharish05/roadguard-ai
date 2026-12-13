CLASS_WEIGHTS = {
    "pothole": 1.0,
    "alligator_crack": 0.8,
    "transverse_crack": 0.5,
    "longitudinal_crack": 0.4,
    "crack": 0.5,
    "D00": 0.4, "D10": 0.5, "D20": 0.8, "D40": 1.0,
}


def severity_score(cls_name, box_area, img_area, conf):
    # Damage    boxes are usually small, so scale the ratio up (capped at 1)
    area_ratio = min((box_area / img_area) * 10, 1.0)
    weight = CLASS_WEIGHTS.get(cls_name.lower(), CLASS_WEIGHTS.get(cls_name, 0.5))
    score = weight * (0.6 * area_ratio + 0.4 * conf)

    if score >= 0.6:
        level = "High"
    elif score >= 0.35:
        level = "Medium"
    else:
        level = "Low"

    return round(score, 3), level