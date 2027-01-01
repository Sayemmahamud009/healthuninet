"""report v3 (image-specific details + new organs) - structured report generation + closed-loop verification (template based).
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
    ("gallbladder", "normal"): "Gallbladder appears within normal limits, no obvious stone or wall thickening seen.",
    ("gallbladder", "abnormal"): "Abnormality is seen in the gallbladder, further evaluation is advised.",
    ("spleen", "normal"): "Spleen size and echotexture appear within normal limits.",
    ("spleen", "abnormal"): "Abnormality is seen in the spleen, further evaluation is advised.",
    ("pancreas", "normal"): "Pancreas appears within normal limits in the scanned views.",
    ("pancreas", "abnormal"): "Abnormality is seen in the pancreas, further evaluation is advised.",
    ("ovary", "normal"): "Ovary appears within normal limits in the scanned views.",
    ("ovary", "abnormal"): "Abnormality is seen in the ovary, further evaluation is advised.",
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
        _what = "Kidney region" if organ == "kidney" else "Lesion"
        size_text = (f"{_what} occupies approximately {lesion_area_pct:.1f}% "
                     f"of the scanned image area (segmentation estimate).")
    if finding_conf >= 0.90:
        certainty = "The model is highly confident in this finding."
    elif finding_conf >= 0.65:
        certainty = "The model is moderately confident in this finding."
    else:
        certainty = "Model confidence is low; manual review by a radiologist is strongly advised."
    report = {
        "certainty_text": certainty,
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
    if r.get("certainty_text"):
        lines.append(r["certainty_text"])
    lines += [
        f"Impression: {r['finding'].capitalize()} {r['organ']} "
        f"(model confidence {r['finding_confidence']:.2f}).",
        f"Recommendation: {r['recommendation']}",
        "Note: AI-assisted result for research only. Final diagnostic "
        "responsibility remains with the treating physician.",
    ]
    return "\n".join(lines)

FINDING_TEXT_BN = {
    ("breast", "benign"): "সুনির্দিষ্ট সীমানাযুক্ত হাইপোইকোইক লিশন দেখা যাচ্ছে, বৈশিষ্ট্য benign লিশনের পক্ষে।",
    ("breast", "malignant"): "অনিয়মিত হাইপোইকোইক মাস দেখা যাচ্ছে, বৈশিষ্ট্য malignancy-র জন্য সন্দেহজনক।",
    ("breast", "normal"): "স্ক্যান করা breast টিস্যুতে কোনো focal লিশন পাওয়া যায়নি।",
    ("thyroid", "benign"): "Thyroid nodule দেখা যাচ্ছে, বৈশিষ্ট্য benign nodule-এর পক্ষে।",
    ("thyroid", "malignant"): "Thyroid nodule দেখা যাচ্ছে, বৈশিষ্ট্য malignancy-র জন্য সন্দেহজনক।",
    ("liver", "normal"): "Liver-এর echotexture স্বাভাবিক সীমার মধ্যে আছে।",
    ("liver", "fatty"): "Liver-এর echogenicity বেড়ে গেছে, যা fatty infiltration (steatosis)-এর সাথে সামঞ্জস্যপূর্ণ।",
    ("kidney", "healthy"): "Kidney-র আকার ও echotexture স্বাভাবিক সীমার মধ্যে আছে।",
    ("kidney", "pathological"): "Kidney-তে অস্বাভাবিকতা দেখা যাচ্ছে, আরও মূল্যায়ন পরামর্শ দেওয়া হচ্ছে।",
    ("kidney", "normal"): "Kidney-র আকার ও echotexture স্বাভাবিক সীমার মধ্যে আছে।",
    ("kidney", "abnormal"): "Kidney-তে অস্বাভাবিকতা দেখা যাচ্ছে, আরও মূল্যায়ন পরামর্শ দেওয়া হচ্ছে।",
    ("gallbladder", "normal"): "Gallbladder স্বাভাবিক সীমার মধ্যে আছে, স্পষ্ট পাথর বা wall thickening দেখা যাচ্ছে না।",
    ("gallbladder", "abnormal"): "Gallbladder-এ অস্বাভাবিকতা দেখা যাচ্ছে, আরও মূল্যায়ন পরামর্শ দেওয়া হচ্ছে।",
    ("spleen", "normal"): "Spleen-এর আকার ও echotexture স্বাভাবিক সীমার মধ্যে আছে।",
    ("spleen", "abnormal"): "Spleen-এ অস্বাভাবিকতা দেখা যাচ্ছে, আরও মূল্যায়ন পরামর্শ দেওয়া হচ্ছে।",
    ("pancreas", "normal"): "স্ক্যান করা view-তে pancreas স্বাভাবিক সীমার মধ্যে আছে।",
    ("pancreas", "abnormal"): "Pancreas-এ অস্বাভাবিকতা দেখা যাচ্ছে, আরও মূল্যায়ন পরামর্শ দেওয়া হচ্ছে।",
    ("ovary", "normal"): "স্ক্যান করা view-তে ovary স্বাভাবিক সীমার মধ্যে আছে।",
    ("ovary", "abnormal"): "Ovary-তে অস্বাভাবিকতা দেখা যাচ্ছে, আরও মূল্যায়ন পরামর্শ দেওয়া হচ্ছে।",
}
RECOMMENDATION_BN = {
    "benign": "চিকিৎসকের পরামর্শ অনুযায়ী clinical correlation ও follow-up ultrasound।",
    "malignant": "জরুরি specialist মূল্যায়ন ও histopathological confirmation (FNAC/biopsy) পরামর্শ দেওয়া হচ্ছে।",
    "normal": "তাৎক্ষণিক হস্তক্ষেপের প্রয়োজন নেই; নিয়মিত follow-up।",
    "fatty": "জীবনযাত্রা পরিবর্তন ও metabolic মূল্যায়ন (lipid profile, LFT, blood sugar) চিকিৎসকের পরামর্শ অনুযায়ী।",
    "pathological": "আরও মূল্যায়নের জন্য specialist referral পরামর্শ দেওয়া হচ্ছে।",
    "abnormal": "আরও মূল্যায়নের জন্য specialist referral পরামর্শ দেওয়া হচ্ছে।",
}
ORGAN_BN = {"breast": "Breast (স্তন)", "thyroid": "Thyroid (থাইরয়েড)", "liver": "Liver (যকৃত)", "kidney": "Kidney (কিডনি)", "gallbladder": "Gallbladder (পিত্তথলি)", "spleen": "Spleen (প্লীহা)", "pancreas": "Pancreas (অগ্ন্যাশয়)", "ovary": "Ovary (ডিম্বাশয়)"}

def render_text_bn(r):
    lines = [
        "আল্ট্রাসাউন্ড রিপোর্ট (AI-সহায়ক, গবেষণা প্রোটোটাইপ)",
        f"পরীক্ষিত অঙ্গ: {ORGAN_BN.get(r['organ'], r['organ'])}",
        f"Findings: {FINDING_TEXT_BN.get((r['organ'], r['finding']), r['findings_text'])}",
    ]
    if r["size_text"]:
        lines.append(r["size_text"])
    if r.get("certainty_text"):
        lines.append(r["certainty_text"])
    lines += [
        f"Impression: {r['finding'].capitalize()} {r['organ']} "
        f"(model confidence {r['finding_confidence']:.2f})।",
        f"পরামর্শ: {RECOMMENDATION_BN.get(r['finding'], r['recommendation'])}",
        "নোট: এটি শুধুমাত্র গবেষণার জন্য AI-সহায়ক ফলাফল। চূড়ান্ত রোগনির্ণয়ের "
        "দায়িত্ব চিকিৎসকের।",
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
    print("report v3 (image-specific details + new organs) self-test")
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
