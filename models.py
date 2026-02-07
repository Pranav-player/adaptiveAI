import io
import time
from PIL import Image
import torch
import torchvision.transforms as T
import torchvision.models as models

# Simple wrapper to load two pretrained models
_device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

def load_models():
    mobilenet = models.mobilenet_v2(pretrained=True).to(_device).eval()
    resnet = models.resnet18(pretrained=True).to(_device).eval()
    preprocess = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return {
        "mobilenet": mobilenet,
        "resnet": resnet,
        "preprocess": preprocess,
    }

def pil_to_tensor(img_pil, preprocess):
    return preprocess(img_pil).unsqueeze(0).to(_device)

def predict(model, input_tensor):
    t0 = time.time()
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.nn.functional.softmax(logits, dim=1)
        top_prob, top_idx = probs.topk(1, dim=1)
    latency = time.time() - t0
    return float(top_prob.item()), int(top_idx.item()), latency
