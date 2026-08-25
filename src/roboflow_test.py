import os
from PIL import Image
from inference_sdk import InferenceHTTPClient
from inspection_logic import inspect_kit, required_tools, confidence_threshold


# Connect to local Roboflow inference server
client = InferenceHTTPClient(
    api_url="http://localhost:9001",
    api_key=os.environ["ROBOFLOW_API_KEY"]
)


# Select image
image = Image.open("test_image-10.jpg")


# Run V6 model
roboflow_result = client.run_workflow(
    workspace_name="mehdi-kermani",
    workflow_id="ai-tool-kit-verification-vai-tool-kit-verification-6-yolo26n-t1-logic",
    images={
        "image": image
    },
    use_cache=False
)


# Extract model predictions
predictions = roboflow_result[0]["predictions"]["predictions"]

detections = []

for prediction in predictions:
    detections.append({
        "class": prediction["class"],
        "confidence": prediction["confidence"]
    })


# Run kit inspection logic
inspection_result = inspect_kit(
    detections,
    required_tools,
    confidence_threshold
)


# -----------------------------
# PRINT FINAL INSPECTION REPORT
# -----------------------------

print("\n")
print("=" * 45)
print("AI TOOL KIT INSPECTION")
print("=" * 45)

print("\nDETECTIONS:")

for detection in detections:

    tool = detection["class"]
    confidence = detection["confidence"] * 100

    if detection["confidence"] >= confidence_threshold:
        status = "ACCEPTED"
    else:
        status = "REJECTED"

    print(
        f"{tool:<18} "
        f"{confidence:>6.1f}%   "
        f"{status}"
    )


print("\nREQUIRED KIT:")

for tool, quantity in inspection_result["required_count"].items():
    print(f"{quantity} x {tool}")


print("\nDETECTED KIT:")

for tool, quantity in inspection_result["detected_count"].items():
    print(f"{quantity} x {tool}")


print("\n" + "-" * 45)

if inspection_result["status"].lower() == "pass":

    print("FINAL RESULT: PASS")

else:

    print("FINAL RESULT: FAIL")

    if inspection_result["missing"]:
        print("\nMissing:")

        for tool, quantity in inspection_result["missing"].items():
            print(f"{quantity} x {tool}")

    if inspection_result["extra"]:
        print("\nExtra:")

        for tool, quantity in inspection_result["extra"].items():
            print(f"{quantity} x {tool}")


print("-" * 45)
