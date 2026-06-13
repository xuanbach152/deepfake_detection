import torch
import timm
import cv2
import numpy as np
import os
import urllib.request
from torchvision import transforms
from PIL import Image

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============ FACE DETECTOR (OpenCV DNN) ============
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache")
PROTO_PATH = os.path.join(CACHE_DIR, "deploy.prototxt")
MODEL_PATH = os.path.join(CACHE_DIR, "face_model.caffemodel")

PROTO_URL = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
MODEL_URL = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"

face_net = None

def get_face_detector():
    global face_net
    if face_net is not None:
        return face_net
    
    os.makedirs(CACHE_DIR, exist_ok=True)
    
    if not os.path.exists(PROTO_PATH):
        print("Downloading face detector model...")
        urllib.request.urlretrieve(PROTO_URL, PROTO_PATH)
    
    if not os.path.exists(MODEL_PATH):
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Face detector ready!")
    
    face_net = cv2.dnn.readNetFromCaffe(PROTO_PATH, MODEL_PATH)
    return face_net

# ============ TRANSFORM ============
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ============ LOAD MODEL ============
def load_image_model(model_path):
    model = timm.create_model('efficientnet_b4', pretrained=False, num_classes=2)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    model.to(DEVICE)
    return model
# ============ CROP FACE ============
def crop_face(image):
    """
    Detect va crop khuon mat tu anh PIL bang OpenCV DNN.
    Tra ve anh mat da crop, hoac anh goc neu khong tim thay.
    """
    net = get_face_detector()
    
    img_array = np.array(image)
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    h, w = img_bgr.shape[:2]
    
    blob = cv2.dnn.blobFromImage(img_bgr, 1.0, (300, 300), (104, 177, 123))
    net.setInput(blob)
    detections = net.forward()
    
    best_conf = 0
    best_box = None
    
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5 and confidence > best_conf:
            best_conf = confidence
            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)
            best_box = (x1, y1, x2, y2)
    
    if best_box is None:
        return image, False
    
    x1, y1, x2, y2 = best_box
    bw = x2 - x1
    bh = y2 - y1
    margin_x = int(bw * 0.25)
    margin_y = int(bh * 0.25)
    
    x1 = max(0, x1 - margin_x)
    y1 = max(0, y1 - int(margin_y * 1.3))
    x2 = min(w, x2 + margin_x)
    y2 = min(h, y2 + margin_y)
    
    face_crop = img_array[y1:y2, x1:x2]
    if face_crop.size == 0:
        return image, False
    
    return Image.fromarray(face_crop), True

def predict_image(model, image):
    face_image, face_found = crop_face(image)

    img_tensor = transform(face_image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        fake_prob = probs[0][0].item()
        real_prob = probs[0][1].item()

    if fake_prob > 0.56:
        label = "FAKE"
    else:
        label = "REAL"

    confidence = max(real_prob, fake_prob)

    return {
        "label": label,
        "confidence": confidence,
        "real_prob": real_prob,
        "fake_prob": fake_prob,
        "face_found": face_found,
        "face_image": face_image
    }