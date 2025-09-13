import cv2
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as T
import time
from Face_Detection_Model import DetectionModel

def live_detection(weights_path, conf_threshold=0.5, model_input_size=512, device=None):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    try:
        model = DetectionModel(
            weights=weights_path,
            img_size=model_input_size,
            decode_preds=True,
            device=device
        )
        model.eval()
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    window_name = f"Detections (Left: Original | Right: {model_input_size}x{model_input_size} Input)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1600, 900)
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
        return transform(img).unsqueeze(0).to(device), scale, pad_left, pad_top, orig_w, orig_h
    print("Press 'q' to quit")
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame")
            break
        frame_idx += 1
        orig_frame = frame.copy()
        input_tensor, scale, pad_left, pad_top, orig_w, orig_h = preprocess_frame(frame)
        start_time = time.time()
        with torch.no_grad():
            det_pred = model(input_tensor)
        inference_time = (time.time() - start_time) * 1000
        if isinstance(det_pred, torch.Tensor):
            det_pred = det_pred.cpu().numpy().tolist()
        model_img = T.ToPILImage()(input_tensor.squeeze(0).clamp(0, 1))
        resized_bgr = cv2.cvtColor(np.array(model_img), cv2.COLOR_RGB2BGR)
        detection_count = 0
        for xcen, ycen, w, h, conf in det_pred[0]:
            print(f"Raw BBox: xcen={xcen:.2f}, ycen={ycen:.2f}, w={w:.2f}, h={h:.2f}, conf={conf:.2f}")
            if conf < conf_threshold:
                continue
            detection_count += 1
            xcen_orig = (xcen - pad_left) / scale
            ycen_orig = (ycen - pad_top) / scale
            w_orig = w / scale
            h_orig = h / scale
            x1 = int(max(0, xcen_orig - w_orig / 2))
            y1 = int(max(0, ycen_orig - h_orig / 2))
            x2 = int(min(orig_w - 1, xcen_orig + w_orig / 2))
            y2 = int(min(orig_h - 1, ycen_orig + h_orig / 2))
            if x2 <= x1 or y2 <= y1:
                print(f"Invalid BBox: x1={x1}, y1={y1}, x2={x2}, y2={y2}, xcen_orig={xcen_orig:.2f}, ycen_orig={ycen_orig:.2f}, w_orig={w_orig:.2f}, h_orig={h_orig:.2f}, conf={conf:.2f}")
                continue
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{conf:.2f}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            rx1 = int(max(0, xcen - w / 2))
            ry1 = int(max(0, ycen - h / 2))
            rx2 = int(min(model_input_size - 1, xcen + w / 2))
            ry2 = int(min(model_input_size - 1, ycen + h / 2))
            if rx2 > rx1 and ry2 > ry1:
                cv2.rectangle(resized_bgr, (rx1, ry1), (rx2, ry2), (0, 255, 0), 1)
                cv2.putText(resized_bgr, f"{conf:.2f}", (rx1, ry1 - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), 1)
        info_texts = [
            f"Device: {device}",
            f"Inference: {inference_time:.2f} ms",
            f"Faces: {detection_count}",
            f"Frame: {frame_idx}"
        ]
        for i, text in enumerate(info_texts):
            cv2.putText(frame, text, (10, 40 + i * 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            cv2.putText(frame, text, (10, 40 + i * 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        resized_bgr_display = cv2.resize(resized_bgr, (frame.shape[1], frame.shape[0]))
        combined = np.hstack((frame, resized_bgr_display))
        cv2.imshow(window_name, combined)
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    weights_path = r"FaceDetectionWeights.pt"
    live_detection(weights_path, conf_threshold=0.8, model_input_size=512)