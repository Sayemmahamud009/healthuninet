"""report v1 - structured report generation + closed-loop verification (template based).
The report is built ONLY from model findings (organ, finding, confidence, lesion size),
then verified field-by-field against those same findings. Any mismatch or low
confidence flags the case for manual review. No free-text hallucination possible.
"""

CONFIDENCE_THRESHOLD = 0.65

FINDING_TEXT = {
    ("breast", "benign"): "A well-circumscribed hypoechoic lesion is seen, features favour a benign lesion.",
    ("breast", "malignant"): "An irregular hypoechoic mass is seen, features are suspicious for malignancy.",
    ("breast", "normal"): "No focal lesion is identified in the scanned breast tissue.",
    ("thyroid", "benign"): "A thyroid nodule is seen, features favour a benign nodule.",
    ("thyroid", "malignant"): "A thyroid nodule is seen, features are suspicious for malignancy.",
    ("liver", "normal"): "Liver echotexture appears within normal limits.",
    ("liver", "fatty"): "Increased liver echogenicity is seen, consistent with fatty infiltration (steatosis).",
    ("kidney", "healthy"): "Kidney size and echotexture appear within normal limits.",
    ("kidney", "pathological"): "Abnormality is seen in the kidney, further evaluation is advised.",
    ("kidney", "normal"): "Kidney size and echotexture appear within normal limits.",
    ("kidney", "abnormal"): "Abnormality is seen in the kidney, further evaluation is advised.",
}

RECOMMENDATION = {
    "benign": "Clinical correlation and follow-up ultrasound as advised by the treating physician.",
    "malignant": "Urgent referral for specialist evaluation and histopathological confirmation (FNAC/biopsy) is advised.",
    "normal": "No immediate intervention suggested; routine follow-up.",
    "fatty": "Lifestyle modification and metabolic evaluation (lipid profile, LFT, blood sugar) as advised by the treating physician.",
    "pathological": "Specialist referral for further evaluation is advised.",
    "abnormal": "Specialist referral for further evaluation is advised.",
}

def generate_report(organ, finding, organ_conf, finding_conf, lesion_area_pct=None):
    """Build a structured report dict from model findings."""
    impression = FINDING_TEXT.get((organ, finding),
                                  f"Finding '{finding}' noted in the {organ}.")
    size_text = None
    if lesion_area_pct is not None and finding not in ("normal",):
        size_text = (f"Lesion occupies approximately {lesion_area_pct:.1f}% "
                     f"of the scanned image area (segmentation estimate).")
    report = {
        "organ": organ,
        "finding": finding,
        "organ_confidence": round(float(organ_conf), 3),
        "finding_confidence": round(float(finding_conf), 3),
        "findings_text": impression,
        "size_text": size_text,
        "recommendation": RECOMMENDATION.get(finding, "Clinical correlation advised."),
    }
    report["text"] = render_text(report)
    return report

def render_text(r):
    lines = [
        "ULTRASOUND REPORT (AI-assisted, research prototype)",
        f"Organ examined: {r['organ'].capitalize()}",
        f"Findings: {r['findings_text']}",
    ]
    if r["size_text"]:
        lines.append(r["size_text"])
    lines += [
        f"Impression: {r['finding'].capitalize()} {r['organ']} "
        f"(model confidence {r['finding_confidence']:.2f}).",
        f"Recommendation: {r['recommendation']}",
        "Note: AI-assisted result for research only. Final diagnostic "
        "responsibility remains with the treating physician.",
    ]
    return "\n".join(lines)

def verify_report(report, organ, finding, organ_conf, finding_conf):
    """Closed-loop check: report fields must match the image findings.
    Returns (ok, problems list)."""
    problems = []
    if report["organ"] != organ:
        problems.append(f"organ mismatch: report={report['organ']} image={organ}")
    if report["finding"] != finding:
        problems.append(f"finding mismatch: report={report['finding']} image={finding}")
    if organ.lower() not in report["text"].lower():
        problems.append("organ name missing from report text")
    if finding.lower() not in report["text"].lower():
        problems.append("finding name missing from report text")
    if finding_conf < CONFIDENCE_THRESHOLD:
        problems.append(f"low finding confidence {finding_conf:.2f} < {CONFIDENCE_THRESHOLD}")
    if organ_conf < CONFIDENCE_THRESHOLD:
        problems.append(f"low organ confidence {organ_conf:.2f} < {CONFIDENCE_THRESHOLD}")
    return len(problems) == 0, problems

if __name__ == "__main__":
    print("report v1 self-test")
    cases = [
        ("breast", "malignant", 1.00, 0.86, 12.4),
        ("thyroid", "benign", 1.00, 0.78, 8.1),
        ("liver", "normal", 1.00, 0.56, None),
    ]
    for organ, finding, oc, fc, area in cases:
        r = generate_report(organ, finding, oc, fc, area)
        ok, problems = verify_report(r, organ, finding, oc, fc)
        print("\n" + r["text"])
        print("VERIFIED OK" if ok else f"FLAGGED FOR MANUAL REVIEW: {problems}")
