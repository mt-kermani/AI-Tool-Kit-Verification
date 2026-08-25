from collections import Counter

required_tools = ["t_handle_hex", "l_hex", "open_wrench", "box_wrench"]

confidence_threshold = 0.6


def inspect_kit(detections, required_tools, confidence_threshold):

    detected_tools = []

    for detection in detections:
        if detection["confidence"] >= confidence_threshold:
            detected_tools.append(detection["class"])

            print(
                "Accepted:",
                detection["class"],
                "--",
                round(detection["confidence"] * 100, 1),
                "%"
            )
        else:
            print(
                "Rejected:",
                detection["class"],
                "--",
                round(detection["confidence"] * 100, 1),
                "%"
            )

    required_count = Counter(required_tools)
    detected_count = Counter(detected_tools)

    missing = required_count - detected_count
    extra = detected_count - required_count

    if not missing and not extra:
        status = "Pass"
    else:
        status = "Fail"

    result = {
        "status": status,
        "detected_tools": detected_tools,
        "required_count": dict(required_count),
        "detected_count": dict(detected_count),
        "missing": dict(missing),
        "extra": dict(extra)
    }

    return result
