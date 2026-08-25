# AI Vision Tool-Kit Verification System

**A low-cost computer-vision prototype for automatic tool presence and quantity verification using YOLO, Python, and local inference.**

> **Portfolio focus:** Mechatronics student exploring AI vision and intelligent physical systems  
> **Final model:** YOLO26 Nano — Version 6  
> **Final manually annotated dataset:** 90 images  
> **Total captured image library:** 140 images  
> **Operational confidence threshold:** 50%  
> **Deployment:** Local inference through Docker + Roboflow Inference Server  
> **Hardware:** HP EliteBook Dragonfly + iPhone camera  
> **Prototype hardware cost:** approximately 0 AED

---

## 1. Project Overview

This project was created as a hands-on introduction to **AI vision for physical systems**.

The objective was not simply to train an object detector. I wanted to build a small end-to-end inspection system that could take a real image, identify physical components, count them, compare the detected quantities against a required tool kit, and automatically produce an inspection decision.

The final system performs the following pipeline:

```text
Image
  ↓
YOLO26 object detection
  ↓
Class + confidence + bounding box
  ↓
50% confidence filtering
  ↓
Python component counting
  ↓
Compare with required BOM
  ↓
Missing / extra analysis
  ↓
PASS / FAIL
```

The project began as a short learning sprint. I deliberately kept the problem small and used existing AI tools so that I could experience the full workflow—from physical data collection to local deployment—instead of spending the entire project on model theory.

---

## 2. Industrial Problem

In manufacturing, assembly, maintenance, packaging, and kitting operations, a worker may need to verify that the correct components are present before a kit or subassembly moves to the next step.

A simplified manual process is:

```text
Worker observes kit
        ↓
Identifies components
        ↓
Counts components
        ↓
Compares against required list
        ↓
Accepts or rejects kit
```

The project explores a machine-vision alternative:

```text
Camera
   ↓
AI perception
   ↓
Component identification
   ↓
Automatic counting
   ↓
Required-vs-detected comparison
   ↓
Inspection decision
```

This is a simplified form of a **visual poka-yoke / automated inspection gate**.

---

## 3. Defined Tool Kit

Four tool classes were used:

| Class name | Physical component |
|---|---|
| `t_handle_hex` | T-handle hex key |
| `l_hex` | L-shaped hex key |
| `open_wrench` | Open-end wrench |
| `box_wrench` | Double box-end wrench |

The nominal Bill of Materials (BOM) was:

```text
1 × t_handle_hex
1 × l_hex
1 × open_wrench
1 × box_wrench
```

The system therefore had to solve two separate problems:

1. **Perception:** What objects are visible?
2. **Inspection logic:** Are the correct object types present in the correct quantities?

---

## 4. Project Constraints

The project was intentionally completed under simple constraints:

- no industrial camera;
- no GPU workstation;
- no dedicated test rig;
- no factory or construction-site access during development;
- white home desk used as the inspection surface;
- iPhone used for image acquisition;
- HP EliteBook Dragonfly used for development;
- approximately zero hardware budget;
- limited access to the physical tools after the original data-collection phase;
- finite image library of 140 photographs.

These constraints led to an important scope decision:

> The final prototype is a **controlled tabletop inspection system**, not a general-purpose detector for arbitrary factory environments.

---

## 5. Dataset Development

### 5.1 Image collection

A total of approximately **140 original photographs** were captured.

The image library included:

- single-tool images;
- two-tool configurations;
- three-tool configurations;
- complete four-tool configurations;
- different object positions;
- different object rotations;
- irregular layouts;
- close spacing;
- partial overlap;
- horizontal arrangements;
- modest lighting variation;
- missing-component configurations;
- a limited distractor/unknown-object case.

The original collection intentionally contained approximately 10 single-object photographs per class, followed by increasingly realistic multi-object configurations.

### 5.2 Final annotation volume

By the final training iteration, approximately **90 real images were manually annotated**.

The remaining photographs were used selectively for development testing or preserved because access to the physical tools was no longer available.

### 5.3 Annotation method

The project used standard **axis-aligned object-detection bounding boxes**.

Each visible target tool received one bounding box and one of the four class labels:

```text
t_handle_hex
l_hex
open_wrench
box_wrench
```

The annotation rule was:

- include the complete physical object;
- exclude shadows where practical;
- keep the box reasonably tight;
- do not distort a box merely to avoid overlap with another box;
- allow annotation boxes to overlap when the physical tools are close together.

### 5.4 Annotation consistency lesson

During later iterations I noticed that some newer `l_hex` annotations were tighter than earlier annotations and occasionally risked clipping part of the tool.

That exposed an important machine-learning principle:

> **Ground-truth consistency matters.**

A bounding box is part of the target the model learns. Tight boxes are useful, but clipping the physical object can give the network inconsistent information about object extent.

---

## 6. Why YOLO?

The detector used **YOLO26 Nano** with transfer learning.

The Nano model was chosen because:

- the custom dataset was small;
- rapid training iterations were important;
- the project was intended to run on ordinary laptop hardware;
- the objective was to learn the complete AI-vision engineering workflow rather than maximize model size.

At a simplified level, YOLO transforms image pixels through a neural network that progressively learns visual patterns such as edges, corners, geometry, textures, and combinations of features. It then predicts:

- **object class**;
- **bounding-box location**;
- **confidence score**.

The model is the perception layer; it does not itself know whether a tool kit should pass or fail.

---

# 7. Model Development

Six model versions were created. V1 and V2 were exploratory iterations; V3, V4, and V6 were evaluated using the same 10-image diagnostic benchmark at a fixed 50% confidence threshold.

## Version 1 — Baseline

**Training data:** approximately 30 manually annotated images  
**Purpose:** establish the first working detector

Exploratory testing showed:

- standard four-tool arrangement: **3 of 4 objects detected correctly**;
- irregular four-tool arrangement: **0 of 4**;
- irregular arrangement with overlap: **0 of 4**.

This was a clear generalization failure.

The model could recognize some tools when the scene resembled its limited training distribution, but it did not yet generalize to different orientations and layouts.

---

## Version 2 — Rotation Augmentation Experiment

**Underlying real annotations:** approximately 30 images  
**Major change:** rotation augmentation increased to approximately **±45°**

This produced a major improvement in exploratory tests.

Examples included:

- standard arrangement improving from 3/4 to **4/4** detected;
- partial recovery on irregular arrangements;
- improved recognition under rotated scenes.

This showed that orientation diversity mattered substantially.

However, the experiment also exposed a limitation of aggressive rotation for long, thin objects: when an object becomes diagonal, an axis-aligned rectangular box can contain substantially more background.

V2 therefore demonstrated both the value and the risk of synthetic augmentation.

---

## Version 3 — More Real Data

**Manual annotations:** approximately 50 images  
**Rotation augmentation:** approximately **±30°**  
**Brightness augmentation:** approximately **±15%**

V3 was the first version evaluated on the repeated 10-image diagnostic benchmark at a fixed 50% confidence threshold.

### V3 diagnostic result

- Correct target-tool recognitions: **28 / 38 = 73.7%**
- Images with completely correct perception: **2 / 10 = 20%**

The model was substantially more capable than V1, but irregular arrangements still caused missed detections and class confusion.

---

## Version 4 — Targeted Dataset Expansion

**Manual annotations:** approximately 80 images  
**Rotation augmentation:** approximately **±30°**  
**Brightness augmentation:** approximately **±15%**

Additional real images were selected specifically to improve:

- `l_hex` recognition;
- `open_wrench` vs `box_wrench` discrimination;
- irregular orientation;
- close spacing;
- partial overlap;
- single-object class identity.

### V4 diagnostic result

- Correct target-tool recognitions: **29 / 38 = 76.3%**
- Images with completely correct perception: **3 / 10 = 30%**

V4 improved overall performance only modestly, but standard arrangements became much more reliable.

A key remaining weakness was `l_hex` generalization under irregular layouts.

---

## Version 5 — Aggressive Rotation Failure

**Manual annotations:** approximately 90 images  
**Rotation augmentation:** approximately **±45°**  
**Brightness augmentation:** approximately **±15%**

V5 performed substantially worse, including poor recognition on simple configurations that earlier versions handled successfully.

The version was rejected.

This was one of the most important project findings:

> **More augmentation is not automatically better.**

The augmentation distribution must remain representative of the intended physical environment.

For this dataset, returning to very aggressive rotation after expanding the real dataset degraded performance rather than improving it.

---

## Version 6 — Final Model

**Manual annotations:** approximately 90 images  
**Rotation augmentation:** approximately **±25°**  
**Brightness augmentation:** approximately **±15%**  
**Model:** YOLO26 Nano

Reducing rotation from ±45° to ±25° produced a major recovery relative to V5.

V6 was frozen as the final model so that the project could move from endless model tuning to system integration and completion.

---

# 8. Diagnostic Benchmark

## 8.1 Test methodology

V3, V4, and V6 were compared using the **same 10-image diagnostic set** and a fixed **50% confidence threshold**.

The diagnostic set included:

- 2 standard four-tool configurations;
- irregular four-tool arrangements;
- a horizontal arrangement;
- an overlapping arrangement;
- missing-component cases;
- one case containing an additional screw/distractor.

Because these same images were reused to guide later model decisions, they are best described as a **development diagnostic benchmark**, not a completely untouched final validation set.

## 8.2 Version comparison

| Model | Correct target objects | Object-level correct recognition | Completely correct images |
|---|---:|---:|---:|
| **V3** | 28 / 38 | **73.7%** | 2 / 10 (**20%**) |
| **V4** | 29 / 38 | **76.3%** | 3 / 10 (**30%**) |
| **V6** | 32 / 38 | **84.2%** | 5 / 10 (**50%**) |

### Headline V6 result

> **V6 correctly recognized 32 of 38 target-tool instances (84.2%) across the 10-image diagnostic benchmark at a fixed 50% confidence threshold.**

This is an **object-level correct recognition rate**, not a generic claim of “84.2% model accuracy.”

A complete inspection scene is more demanding: one missed or misclassified component can make the entire scene incorrect.

---

## 8.3 V6 class-level recognition

Across the same 10-image diagnostic benchmark:

| Class | Correct / Present | Recognition rate |
|---|---:|---:|
| `t_handle_hex` | 10 / 10 | **100%** |
| `open_wrench` | 9 / 10 | **90%** |
| `box_wrench` | 8 / 10 | **80%** |
| `l_hex` | 5 / 8 | **62.5%** |

The strongest class was `t_handle_hex`.

The dominant remaining weakness was `l_hex`.

---

## 8.4 Controlled standard arrangements

Both standard four-tool configurations in the V6 diagnostic set were recognized completely correctly:

**2 / 2 standard configurations**

This supports the decision to frame the prototype as a **controlled inspection station**.

However, two samples are not sufficient to claim statistically validated 100% standard-condition accuracy.

---

# 9. Main Failure Modes

## 9.1 L-Hex Generalization

`l_hex` was the weakest V6 class, with **5/8 = 62.5%** correct recognition on the diagnostic benchmark.

Observed failure modes included:

- missed detections;
- detection below the 50% threshold;
- confusion with `open_wrench`;
- degradation under irregular orientation or overlap.

The L-shaped hex key is thin, low-texture, and visually dominated by simple elongated geometry, making consistent orientation coverage and annotation especially important.

---

## 9.2 Wrench-Class Confusion

The model occasionally confused visually similar elongated metallic tools.

Observed patterns included:

```text
l_hex → open_wrench
box_wrench → open_wrench
```

This suggests that the model sometimes learned a broader feature pattern such as:

```text
elongated + metallic + tool-like geometry
```

instead of fully discriminating the defining geometry of each class.

---

## 9.3 Distractor / Unknown Objects

One diagnostic image contained an additional screw.

V6 correctly detected the four target tools but also classified the screw as `box_wrench`.

This highlighted a limitation of the training distribution:

> The detector had very limited negative/distractor training.

The project therefore demonstrated that object detection is not only about showing the model positive examples. A production system also needs sufficient examples of **what should not be detected**.

---

## 9.4 Confidence Is Not Certainty

Some incorrect predictions occurred with relatively high confidence.

This reinforced an important lesson:

> A confidence score is the model's internal prediction score; it is not proof that the prediction is correct.

Threshold tuning alone cannot solve confident class confusion.

---

# 10. Final Local Inference Result

The final V6 model was connected to Python and executed locally.

One standard test image produced:

| Class | Confidence |
|---|---:|
| `t_handle_hex` | **92.9%** |
| `open_wrench` | **91.6%** |
| `box_wrench` | **87.1%** |
| `l_hex` | **71.5%** |

All four predictions exceeded the operational 50% confidence threshold.

The detections were then passed into the Python inspection logic, which returned:

```text
FINAL RESULT: PASS
```

---

# 11. Inspection Logic

YOLO provides perception. A separate Python layer converts that perception into an inspection decision.

The required tool list is represented as a BOM:

```python
required_tools = [
    "t_handle_hex",
    "l_hex",
    "open_wrench",
    "box_wrench"
]
```

The model returns detections containing at least:

```python
{
    "class": "open_wrench",
    "confidence": 0.916
}
```

The Python application then:

1. accepts predictions at or above the 50% confidence threshold;
2. rejects lower-confidence predictions;
3. counts accepted classes using `collections.Counter`;
4. counts the required BOM;
5. calculates missing components;
6. calculates extra components;
7. returns PASS only if no required quantity is missing and no known class is extra.

Conceptually:

```text
Required count − Detected count = Missing

Detected count − Required count = Extra
```

Example:

```text
Required:
1 × t_handle_hex
1 × l_hex
1 × open_wrench
1 × box_wrench

Detected:
1 × t_handle_hex
1 × open_wrench
1 × box_wrench

Result:
FAIL
Missing: 1 × l_hex
```

This separation is important:

> **YOLO solves perception; Python implements process logic.**

---

# 12. Local Deployment Architecture

The first implementation attempted Roboflow serverless inference. To make the final prototype locally executable, the system was moved to a local inference server.

Final deployment stack:

```text
Windows
   ↓
WSL2
   ↓
Docker Desktop
   ↓
Roboflow Inference Server
   ↓
YOLO26 V6 workflow
   ↓
Python application
   ↓
BOM inspection logic
```

The local inference server runs on:

```text
http://localhost:9001
```

The Python program sends the image to the local inference server, extracts class and confidence information from the model response, and passes those detections into the inspection function.

This completed the full path from a physical image to an automated engineering decision.

---

# 13. Software Architecture

The final software is intentionally separated into two layers.

## `inspection_logic.py`

Responsible for:

- confidence filtering;
- component counting;
- required-vs-detected comparison;
- missing items;
- extra items;
- PASS / FAIL status.

## `roboflow_test.py`

Responsible for:

- loading an image;
- connecting to the local inference server;
- executing the V6 workflow;
- extracting predictions;
- converting Roboflow predictions into the inspection format;
- calling `inspect_kit()`;
- displaying the final inspection report.

This keeps perception/inference separate from business/inspection logic.

---

# 14. Final System Flow

```text
test_image.jpg
       ↓
PIL image loader
       ↓
Python InferenceHTTPClient
       ↓
Local Roboflow server :9001
       ↓
YOLO26 V6
       ↓
Raw predictions
       ↓
Extract class + confidence
       ↓
50% threshold
       ↓
Accepted detections
       ↓
Counter()
       ↓
Compare with required BOM
       ↓
Missing / Extra
       ↓
PASS / FAIL
```

---

# 15. Technology Stack

### AI / Computer Vision

- YOLO26 Nano
- Roboflow
- Roboflow Workflows
- Roboflow Inference SDK

### Programming

- Python 3.12
- `collections.Counter`
- Pillow / PIL

### Local Deployment

- Docker Desktop
- WSL2
- Ubuntu
- Roboflow Inference Server

### Development

- VS Code
- Windows
- HP EliteBook Dragonfly

### Data Acquisition

- iPhone camera
- controlled white-desk inspection surface

---

# 16. What I Learned

This project changed my understanding of AI vision from simply:

> “Train a model that recognizes objects.”

to an engineering process:

```text
Define the physical problem
        ↓
Define operating conditions
        ↓
Collect data
        ↓
Annotate consistently
        ↓
Train a baseline
        ↓
Test failure cases
        ↓
Modify data / augmentation
        ↓
Retrain
        ↓
Freeze the model
        ↓
Integrate perception with logic
        ↓
Deploy
```

The most important lessons were:

### 1. Dataset quality can matter more than model complexity

The project used the same small YOLO architecture throughout.

The largest performance changes came from changing:

- real training data;
- orientation diversity;
- augmentation;
- annotation quality.

### 2. Augmentation has an optimum range

Rotation augmentation helped substantially early in development.

However, V5 showed that increasing rotation to ±45° on the later dataset could significantly reduce performance.

Reducing it to ±25° in V6 produced a strong recovery.

The lesson was not simply “rotation is good” or “45° is bad.”

It was:

> **Augmentation must match the real operating distribution.**

### 3. Annotation quality defines the ground truth

The model learns from the boxes and labels it is given.

Inconsistent boxes—particularly boxes that clip thin components—can introduce contradictory supervision.

### 4. High confidence can still be wrong

A high prediction confidence does not guarantee correctness.

Confident misclassification must be addressed through data and class discrimination, not simply threshold adjustment.

### 5. Controlled physical conditions are part of machine-vision engineering

Background, camera position, lighting, object scale, orientation, and overlap all influence model reliability.

A practical industrial system often improves reliability by controlling the physical scene rather than expecting the AI model to solve unlimited variation.

### 6. Perception alone does not create industrial value

Object detection only answers:

> “What does the camera see?”

The useful system emerged only after combining perception with:

```text
Counting
   +
Required BOM
   +
Decision logic
   =
Automatic inspection
```

---

# 17. Limitations

This is a learning prototype, not a production-ready industrial inspection system.

Current limitations include:

- only four target classes;
- small custom dataset;
- approximately 90 manually annotated training images;
- only one physical example of each tool class;
- controlled white background;
- limited lighting diversity;
- limited negative/distractor examples;
- class confusion between elongated metallic tools;
- weaker `l_hex` generalization;
- limited severe-overlap performance;
- no industrial camera;
- no PLC integration;
- no real production-line validation;
- reused diagnostic images for V3/V4/V6 development comparison;
- no large untouched final validation set.

The original project target was **>90% kit-level performance**.

The broader challenge benchmark did not reach that level. The final V6 achieved **84.2% target-object recognition** and **50% completely correct diagnostic images** across a deliberately challenging 10-image development set.

The two standard configurations were both successful, suggesting that a more tightly controlled inspection station is a viable direction, but the sample size is too small to claim validated 100% controlled-condition performance.

---

# 18. Future Development

If this prototype were continued toward an industrial implementation, the next priorities would be:

1. collect a larger dataset using multiple physical examples of each tool;
2. create a dedicated untouched test set before model development;
3. add negative/distractor examples;
4. improve `l_hex` orientation coverage;
5. improve open-vs-box-wrench discrimination;
6. standardize annotation guidelines;
7. use a fixed camera mount;
8. use controlled industrial lighting;
9. define a physical inspection tray / region of interest;
10. log every inspection result;
11. add a simple GUI;
12. integrate with a PLC, stack light, buzzer, or production interlock.

A future industrial architecture could become:

```text
Industrial Camera
       ↓
AI Vision Model
       ↓
Component Detection
       ↓
BOM Verification
       ↓
PASS / FAIL
       ↓
PLC / Production Control
       ↓
Continue / Stop / Alarm
```

---

# 19. Suggested Repository Structure

```text
AI_Tool_Kit_Verification/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── inspection_logic.py
│   └── roboflow_test.py
│
├── samples/
│   ├── sample_input.jpg
│   └── sample_output.jpg
│
├── results/
│   ├── model_test_sheet.xlsm
│   └── model_comparison.md
│
└── docs/
    ├── architecture.png
    └── demo.gif
```

---

# 20. Security

Roboflow API credentials must **not** be committed to GitHub.

The application reads the credential from an environment variable:

```python
api_key=os.environ["ROBOFLOW_API_KEY"]
```

The actual key should remain outside the repository.

Recommended `.gitignore` entries include:

```text
.env
__pycache__/
*.pyc
```

If a credential is accidentally exposed publicly, it should be revoked and regenerated.

---

# 21. Project Outcome

The final deliverable is an end-to-end prototype connecting:

```text
Physical object
      ↓
Camera image
      ↓
AI perception
      ↓
Component classification
      ↓
Confidence filtering
      ↓
Quantity verification
      ↓
Automated decision
```

The most valuable outcome was not a single accuracy number.

It was completing the entire engineering loop—from defining a physical-world inspection problem and creating the dataset, through repeated model experimentation, to deploying the final model locally and connecting it to executable inspection logic.

For me, as a **mechatronics student exploring AI vision**, this project provided direct experience with how machine perception becomes part of a larger intelligent physical system.
::: ​​