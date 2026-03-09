
# Brain Stroke Classification with Swin Transformer (CT Images)

## Background Introduction

Stroke occurs when the blood supply to part of the brain is interrupted or reduced, preventing brain tissue from getting oxygen and nutrients. This can lead to brain cell damage or death.

Common symptoms include:
- Facial drooping  
- Weakness on one side of the body  
- Slurred speech  
- Blurred vision  

Stroke is a medical emergency, and treatment is most effective within **3–4.5 hours** of symptom onset.

---

## Dataset Description

This dataset consists of **head CT cross-sectional images** collected as part of the *Artificial Intelligence in Healthcare competition* held in Istanbul in **2021**, covering years **2019–2020**.

- **Total Images**:  
  - No stroke: **4,428**  
  - Ischemia: **1,131**  
  - Bleeding: **1,094**

- 📂 **Dataset Source**:  
  [Kaggle – Brain Stroke CT Dataset](https://www.kaggle.com/datasets/ozguraslank/brain-stroke-ct-dataset/data)

- **Annotation**: Anonymized, curated, and labeled by a team of **7 radiologists**

---

## Model: Swin Transformer Tiny (PyTorch)

We use the **Swin-Tiny Transformer** for image classification, fine-tuned for a **3-class stroke classification** task.

### Model Setup

```python
from transformers import AutoImageProcessor, SwinForImageClassification
import torch.nn as nn

# Load Swin Transformer (Tiny variant)
model = SwinForImageClassification.from_pretrained("microsoft/swin-tiny-patch4-window7-224")

# Modify final classifier layer for 3 classes
in_features = model.classifier.in_features
model.classifier = nn.Linear(in_features, 3)
```

### Training Details
- Loss Function: **Focal Loss (γ = 2.0)**
- Optimizer: Adam (lr=0.0001)
- Scheduler: ReduceLROnPlateau (monitoring validation performance)
- Device: GPU if available


*This project was a group assignment completed collaboratively, with team members jointly contributing to data preprocessing, model development, and documentation.
