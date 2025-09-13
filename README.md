
---

# Face Detection Documentation

![Friends Example](examples/FRIENDS_Detected.jpg)
![HIMYM Example](examples/HIMYM_Detected.jpg)

## Table of Contents

* [Model Architecture](#model-architecture)
* [Training](#training)
* [Usage](#usage)

---

## Model Architecture

### Overview

YOLO-inspired anchor-free detection model. The main idea is to break the image down into a grid and transform each box in the grid into a prediction rather than using anchors. This is done by directly using the output of a `nn.Conv2d`. The direct output of the model needs to be converted into bounding boxes. The approach in this implementation is to convert the output into YOLO's normalized `xcen, ycen, w, h` format as well as a `conf` (confidence) score.

### ConvBNAct Layer

```python
# Convolution, Batch Normalization, Activation Layer
class ConvBNAct(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__(
            # Extracts features from the input
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            # Normalizes the extracted features: quicker, more stable training
            nn.BatchNorm2d(out_channels),
            # Introduces non-linearity: can interpret more complex features
            nn.SiLU()
        )
```

### Face Detection Model

```python
class DetectionModel(nn.Module):
    def __init__(self, weights=None, device=None, img_size=128, decode_preds=True):
        super().__init__()
        # Instantiating class-available variables
        self.img_size = img_size
        self.decode_preds = decode_preds
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Defines "backbone" of the model: main feature extractor, handles any image size
        self.backbone = models.efficientnet_b1(weights=EfficientNet_B1_Weights.IMAGENET1K_V1).features.to(self.device)

        # Defines "neck" of the model: compresses features into a compact representation
        self.neck = nn.Sequential(
            ConvBNAct(1280, 1000, 3, padding=1),
            ConvBNAct(1000, 800, 3, padding=1),
            ConvBNAct(800, 400, 3, padding=1)
        ).to(self.device)

        # Defines "Bbox Head" of the model: converts neck output into a bbox of size 1x4
        self.bbox_head = nn.Sequential(
            nn.Conv2d(400, 256, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(256, 4, 1)
        ).to(self.device)

        # Defines "Objectiveness Head" of the model: converts neck output into confidence values of size 1x1
        self.obj_head = nn.Sequential(
            nn.Conv2d(400, 64, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 1, 1)
        ).to(self.device)

        if weights:
            self.load_state_dict(torch.load(weights, map_location=self.device))

        self.to(self.device)

    def forward(self, x):
        # Passes input through backbone
        x = self.backbone(x)
        # Passes backbone output through neck
        x = self.neck(x)
        # Passes neck output through bbox_head
        bbox = self.bbox_head(x)
        # Passes neck output through obj_head
        obj = self.obj_head(x)
        # Concatenates the output of bbox_head and obj_head into a single prediction tensor
        x = torch.cat([bbox, obj], dim=1)
        # Automatically decodes the prediction if self.decode_preds = True
        if self.decode_preds:
            x = self.decode_predictions(x, x.shape[2], x.shape[3])
        # Returns the final output of size 1x5
        return x
```

### Decoding Predictions

```python
# Converts raw model outputs into bounding boxes in (xcen, ycen, w, h, conf) format
# Self because it is a method in the DetectionModel class
def decode_predictions(self, preds, H, W, conf_thresh=0.01):
    B, _, _, _ = preds.shape
    preds = preds.permute(0, 2, 3, 1).contiguous()  # Move channel to last dimension

    stride_x = self.img_size / W  # Scaling factor for x coordinates
    stride_y = self.img_size / H  # Scaling factor for y coordinates

    all_boxes = []

    for b in range(B):
        pred = preds[b]
        conf = torch.sigmoid(pred[..., 4])  # Apply sigmoid to confidence channel
        conf_mask = conf > conf_thresh    # Filter boxes below threshold
        boxes = []

        ys, xs = conf_mask.nonzero(as_tuple=True)
        for y, x in zip(ys, xs):
            px, py, pw, ph = pred[y, x, :4]
            pconf = conf[y, x].item()

            # Convert relative coordinates to absolute image coordinates
            cx = (x + px.item()) * stride_x
            cy = (y + py.item()) * stride_y
            w = pw.item() * stride_x
            h = ph.item() * stride_y

            boxes.append([cx, cy, w, h, pconf])

        all_boxes.append(boxes)

    return all_boxes
```

---

## Training

Trained on WiderFace Dataset off of Kaggle: [Link to WiderFace](https://www.kaggle.com/datasets/canomercik/wider-face-dataset-for-yolov12-format)

### Overview

Trained with minimal transforms with a high learning rate on images of size 256x256. Then fine-tuned with a lower learning rate and harsher transforms on images of size 512x512.

### Transforms

#### Base Training

```python
train_transform = T.Compose([
        # Resize to desired image size
        T.Resize((IMG_SIZE, IMG_SIZE)),
        # Convert to Tensor
        T.ToTensor(),
        # Normalize each image channel to reduce variation
        T.Normalize(mean=[0.485, 0.456, 0.406], 
                    std=[0.229, 0.224, 0.225]),
    ])
```

#### Fine Tuning

```python
train_transform = T.Compose([
        # Resize to desired image size
        T.Resize((IMG_SIZE, IMG_SIZE)),
        # Randomly change brightness, contrast, saturation, and hue
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        # Convert some images to grayscale
        T.RandomGrayscale(p=0.1),
        # Apply random autocontrast
        T.RandomAutocontrast(p=0.2),
        # Apply random equalization
        T.RandomEqualize(p=0.2),
        # Reduce number of bits per channel randomly
        T.RandomPosterize(bits=4, p=0.05),
        # Apply solarization (invert pixels above threshold)
        T.RandomSolarize(threshold=128, p=0.05),
        # Adjust image sharpness
        T.RandomAdjustSharpness(sharpness_factor=1.5, p=0.2),
        # Apply Gaussian blur
        T.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 2.0)),
        # Convert to Tensor
        T.ToTensor(),
        # Randomly erase small regions of the image
        T.RandomErasing(p=0.1, scale=(0.02, 0.02), ratio=(0.3, 3.3), value=0),
        # Normalize each image channel to reduce variation
        T.Normalize(mean=[0.485, 0.456, 0.406], 
                    std=[0.229, 0.224, 0.225]),
    ])
```

### Hyperparameters

* Epochs (Base Training): 50
* Epochs (Fine Tuning): 8
* Optimizer: `torch.optim.AdamW`
* LR (Base Training): 1e-3
* LR (Fine Tuning): 1e-4
* LR Scheduler: `torch.optim.lr_scheduler.StepLR(step_size=5, gamma=0.5)`
* Weight Decay: 1e-5
* Image Size (Base Training): 256x256
* Image Size (Fine Tuning): 512x512
* Manual Seed: 69

### Loss Function

```python
class DetectionLoss(nn.Module):
    def __init__(self, bbox_loss_weight=1.0, obj_loss_weight=1.0, pos_weight=5.0):
        super().__init__()
        self.bbox_loss_fn = nn.SmoothL1Loss(reduction='none')
        self.obj_loss_fn = nn.BCEWithLogitsLoss(reduction='none')
        self.bbox_loss_weight = bbox_loss_weight
        self.obj_loss_weight = obj_loss_weight
        self.pos_weight = pos_weight

    def forward(self, preds, bbox_target, obj_target):
        B, _, H, W = preds.shape
        bbox_pred = preds[:, :4, :, :]
        obj_pred = preds[:, 4:5, :, :]
        bbox_targets = bbox_target.permute(0, 3, 1, 2)
        obj_targets = obj_target.permute(0, 3, 1, 2)
        mask = obj_targets > 0
        num_objects = mask.sum()

        if num_objects > 0:
            bbox_loss = (self.bbox_loss_fn(bbox_pred, bbox_targets) * mask).sum() / num_objects
        else:
            bbox_loss = torch.tensor(0.0, device=preds.device)

        obj_loss = (self.obj_loss_fn(obj_pred, obj_targets) * (1 + (self.pos_weight - 1) * obj_targets)).mean()
        total_loss = self.bbox_loss_weight * bbox_loss + self.obj_loss_weight * obj_loss
        return total_loss * 100
```

---

## Usage

### Python Usage

#### PyTorch

Please reference this implementation: [Live\_Detection.py](Live_Detection.py)

#### OnnxRuntime

Please reference this implementation: [Live\_Detection\_Onnx.py](Live_Detection_Onnx.py)

---
