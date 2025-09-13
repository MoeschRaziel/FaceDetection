import cv2
import numpy as np
from PIL import Image
import torchvision.transforms as T
import onnxruntime as ort
import time

def decode_predictions(preds, img_size, conf_thresh=0.3):
    B, _, H, W = preds.shape
    stride_x = img_size / W
    stride_y = img_size / H
    all_boxes = []
    for b in range(B):
        pred = np.transpose(preds[b], (1, 2, 0))
        conf = 1 / (1 + np.exp(-pred[..., 4]))
        mask = conf > conf_thresh
        ys, xs = np.where(mask)
        boxes = []
        for y, x in zip(ys, xs):
            px, py, pw, ph = pred[y, x, :4]
            pconf = conf[y, x]
            cx = (x + px) * stride_x
            cy = (y + py) * stride_y
            w = pw * stride_x
            h = ph * stride_y
            boxes.append([cx, cy, w, h, float(pconf)])
        all_boxes.append(boxes)
    return all_boxes

def detect_and_save(image_path, onnx_path, output_path, conf_threshold=0.5, model_input_size=512, providers=None):
    providers = providers or ["CPUExecutionProvider"]
    sess = ort.InferenceSession(onnx_path, providers=providers)
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name

    try:
        frame = cv2.imread(image_path)
        if frame is None:
            raise FileNotFoundError(f"Image not found at {image_path}")
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    def preprocess_frame(frame):
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        orig_w, orig_h = img.size
        scale = min(model_input_size / orig_w, model_input_size / orig_h)
        new_w, new_h = int(orig_w * scale), int(orig_h * scale)
        pad_left = (model_input_size - new_w) // 2
        pad_top = (model_input_size - new_h) // 2
        pad_right = model_input_size - new_w - pad_left
        pad_bottom = model_input_size - new_h - pad_top
        transform = T.Compose([
            T.Resize((new_h, new_w)),
            T.Pad((pad_left, pad_top, pad_right, pad_bottom), fill=(114, 114, 114)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        tensor = transform(img).unsqueeze(0).numpy()
        return tensor, scale, pad_left, pad_top, orig_w, orig_h

    inp, scale, pad_left, pad_top, orig_w, orig_h = preprocess_frame(frame)
    ort_outs = sess.run([output_name], {input_name: inp})
    det_pred = decode_predictions(ort_outs[0], model_input_size, conf_threshold)

    output_frame = frame.copy()
    detections = []
    
    for xcen, ycen, w, h, conf in det_pred[0]:
        if conf < conf_threshold:
            continue
        
        xcen_orig = (xcen - pad_left) / scale
        ycen_orig = (ycen - pad_top) / scale
        w_orig = w / scale
        h_orig = h / scale
        
        x1 = int(max(0, xcen_orig - w_orig / 2))
        y1 = int(max(0, ycen_orig - h_orig / 2))
        x2 = int(min(orig_w - 1, xcen_orig + w_orig / 2))
        y2 = int(min(orig_h - 1, ycen_orig + h_orig / 2))

        if x2 <= x1 or y2 <= y1:
            continue
            
        detections.append({
            'bbox': [x1, y1, x2, y2],
            'confidence': conf
        })

        cv2.rectangle(output_frame, (x1, y1), (x2, y2), (0, 255, 0), 5)
        cv2.putText(output_frame, f"{conf:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

    cv2.imwrite(output_path, output_frame)
    print(f"Detected {len(detections)} faces and saved the result to {output_path}")
    return detections

if __name__ == "__main__":
    image_path = r"examples\FRIENDS.jpg"
    onnx_path = r"FaceDetection.onnx"
    output_path = r"examples\FRIENDS_Detected.jpg"
    
    detections = detect_and_save(image_path, onnx_path, output_path, conf_threshold=0.8, model_input_size=512)
    print(f"Detections found: {detections}")