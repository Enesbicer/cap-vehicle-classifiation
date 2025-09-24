import torch
from torchvision import models, transforms
from pathlib import Path
from PIL import Image
from sdks.novavision.src.base.download import Download
from sdks.novavision.src.base.logger import LoggerManager
from sdks.novavision.src.base.application import Application

logger = LoggerManager()

# Dataset class names
CLASS_NAMES = ["Bus", "Car", "Motorcycle", "Pick-up", "Suv", "Truck", "Van"]


def load_efficientnet_b7(config: dict):
    """
    Loads custom trained EfficientNet-B7 model for 7-class vehicle dataset.
    Applies device and FP16 settings.
    """
    application = Application()
    device_type = application.get_param(config=config, name="ConfigDevice")  # "CPU" / "GPU"
    use_half = application.get_param(config=config, name="Half")  # True / False

    weight_path = download_from_drive_if_not_exists(
        url="https://drive.google.com/file/d/15xBrNv1-NdmSjHC_xJ7DhNPKHXcgWc2B/view?usp=drivesdk",  # kendi Drive linkin
        filename="efficientnet_b7_vehicles.pth"
    )

    device = torch.device("cuda:0" if device_type == "GPU" and torch.cuda.is_available() else "cpu")

    # 7 sınıflı model oluştur
    model = models.efficientnet_b7(weights=None, num_classes=len(CLASS_NAMES))

    # Custom ağırlıkları yükle
    state_dict = torch.load(weight_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)

    if use_half and device.type != "cpu":
        model = model.half()

    model.eval()
    logger.info(f"EfficientNet-B7 loaded from {weight_path} | Device: {device} | FP16: {use_half}")
    return model, device, use_half


def predict_image(model, device, image_path: str, use_half: bool = False, topk: int = 5):
    """
    Run inference with EfficientNet-B7 on a single image.
    Returns top-k class names with probabilities.
    """
    preprocess = transforms.Compose([
        transforms.Resize(600),  # EfficientNet-B7 için standart input
        transforms.CenterCrop(600),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    img = Image.open(image_path).convert("RGB")
    input_tensor = preprocess(img).unsqueeze(0).to(device)
    if use_half:
        input_tensor = input_tensor.half()

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.nn.functional.softmax(outputs[0], dim=0)

    top_probs, top_indices = torch.topk(probs, topk)
    top_classes = [CLASS_NAMES[idx] for idx in top_indices]
    return list(zip(top_classes, top_probs.tolist()))


def download_from_drive_if_not_exists(url: str, filename: str, storage_dir="/storage"):
    """
    Downloads the model file from Google Drive using Download SDK if not exists.
    """
    path = Path(storage_dir) / filename
    if path.exists():
        logger.info(f"Model already exists: {path}")
        return str(path)

    try:
        logger.info(f"Downloading model: {filename}")
        Path(storage_dir).mkdir(parents=True, exist_ok=True)
        download_result = Download.download_from_drive(url, str(path))
        if download_result is not None:
            logger.info(f"Model downloaded successfully: {filename}")
            return str(path)
        else:
            raise Exception(f"Download failed for {filename}")
    except Exception as e:
        logger.error(f"EfficientNet-B7 download failed: {filename} | Error: {e}")
        raise e
