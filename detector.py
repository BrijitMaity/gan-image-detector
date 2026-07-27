import cv2
import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from torchvision import transforms
from PIL import Image
from models import PerceptualExtractor
from pathlib import Path
import logging
from typing import Dict, Any, Union

logger = logging.getLogger(__name__)

class ImageDetector:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Initializing ImageDetector on device: {self.device}")
        
        self.extractor = PerceptualExtractor().to(self.device)
        self.extractor.eval()
        
        # Standard ImageNet transform for the ResNet model
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def preprocess_for_model(self, image_path: Union[str, Path]) -> torch.Tensor:
        try:
            img = Image.open(image_path).convert("RGB")
            img_tensor = self.transform(img)
            return img_tensor.unsqueeze(0).to(self.device)
        except Exception as e:
            logger.error(f"Failed to preprocess image {image_path}: {e}")
            raise

    def get_frequency_score(self, img_cv: np.ndarray) -> float:
        """Calculate Laplacian variance to detect high-frequency noise/sharpness."""
        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def load_image_cv2(self, path: Union[str, Path]) -> np.ndarray:
        # Strictly verify the file is a valid image before passing it to OpenCV
        try:
            with Image.open(path) as img:
                img.verify()
        except Exception as e:
            logger.error(f"File safety check failed for {path}: Not a valid image. ({e})")
            raise ValueError("The provided file failed security verification. It is not a valid image format.")
            
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"OpenCV could not read image at {path}")
        return img

    def compare_images(self, path_original: Union[str, Path], path_suspect: Union[str, Path]) -> Dict[str, Any]:
        """
        Compare two images using structural, frequency, pixel, and deep AI metrics.
        """
        path_original = Path(path_original)
        path_suspect = Path(path_suspect)

        try:
            img_orig = self.load_image_cv2(path_original)
            img_susp = self.load_image_cv2(path_suspect)
        except Exception as e:
            logger.error(f"Comparison aborted: {e}")
            return {"error": str(e)}

        # 1. Structural Comparison
        size_modified = False
        if img_orig.shape != img_susp.shape:
            size_modified = True
            logger.warning(f"Image {path_suspect.name} has a different resolution than original. Auto-resizing for metrics.")
            img_susp_resized = cv2.resize(img_susp, (img_orig.shape[1], img_orig.shape[0]))
        else:
            img_susp_resized = img_susp

        gray_orig = cv2.cvtColor(img_orig, cv2.COLOR_BGR2GRAY)
        gray_susp = cv2.cvtColor(img_susp_resized, cv2.COLOR_BGR2GRAY)

        score_ssim, diff = ssim(gray_orig, gray_susp, full=True)
        try:
            score_psnr = psnr(img_orig, img_susp_resized)
        except ZeroDivisionError:
            score_psnr = float('inf')
        except Exception:
            score_psnr = 0.0

        pixel_diff = 1.0 - diff.mean() 
        diff_percentage = pixel_diff * 100.0

        # 2. AI Perceptual Similarity (ResNet18)
        tens_orig = self.preprocess_for_model(path_original)
        tens_susp = self.preprocess_for_model(path_suspect)
        
        with torch.no_grad():
            feat_orig = self.extractor(tens_orig)
            feat_susp = self.extractor(tens_susp)
            
            # Cosine similarity between deep features (1.0 means identical AI perception)
            ai_similarity = F.cosine_similarity(feat_orig, feat_susp).item()

        # 3. Frequency Analysis (Laplacian Variance)
        freq_orig = self.get_frequency_score(img_orig)
        freq_susp = self.get_frequency_score(img_susp_resized)
        freq_diff = abs(freq_orig - freq_susp) / (freq_orig + 1e-6)

        # 4. Final Decision Logic
        diff_img = cv2.absdiff(img_orig, img_susp_resized)
        total_difference = int(np.sum(diff_img))
        
        is_fake = False
        if size_modified or total_difference > 0 or ai_similarity < 0.99:
            is_fake = True
            
            # Confidence Calculation
            base_conf = 80.0 if (size_modified or total_difference > 0) else 50.0
            ai_boost = (1.0 - ai_similarity) * 50.0  # Big penalty for AI perceptual drift
            struct_boost = (1.0 - score_ssim) * 20.0
            freq_boost = min(freq_diff * 10, 10.0)
            
            accuracy_confidence = base_conf + ai_boost + struct_boost + freq_boost
            accuracy_confidence = min(accuracy_confidence, 100.0)
        else:
            accuracy_confidence = 100.0

        return {
            "is_fake": is_fake,
            "accuracy_confidence": round(accuracy_confidence, 2),
            "ssim": round(score_ssim, 4),
            "psnr": round(score_psnr, 2),
            "diff_percentage": round(diff_percentage, 2),
            "ai_similarity": round(ai_similarity, 4),
            "freq_diff_ratio": round(freq_diff, 4),
            "size_modified": size_modified
        }
