# GAN Image Detector (Enterprise Edition)

An industry-level Python tool designed to detect subtle modifications, watermarks, or AI-generated anomalies in images. It compares "suspect" images against a "master original" using mathematical structural comparisons and deep perceptual AI features.

## 🚀 Features
- **Deep Perceptual AI Matching**: Uses a pre-trained ResNet18 (ImageNet) to extract deep AI features and calculates Cosine Similarity to detect deepfake patterns and invisible GAN noise.
- **Byte-Level Verification**: Strictly verifies magic bytes in image headers to prevent malicious execution, and checks 100% pixel-perfect matching.
- **Structural Integrity (SSIM/PSNR)**: Measures structural pattern differences and quality degradation.
- **Parallel Processing**: Uses `ThreadPoolExecutor` for insanely fast bulk processing.
- **Visual Desktop GUI**: A beautiful, easy-to-use Tkinter application for visual analysis.
- **Excel Reporting**: Automatically outputs structured detection reports to an Excel file.

## 📦 Installation

1. **Ensure Python 3.8+ is installed.**
2. **Clone the repository.**
3. **Set up a Virtual Environment**:
   ```bash
   python -m venv venv
   # On Windows use: .\venv\Scripts\activate
   # On Mac/Linux use: source venv/bin/activate
   ```
4. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🛠️ Usage

### Using the Desktop GUI
Simply run the GUI to select your original and suspect images visually:
```bash
python gui.py
```

### Using the Command Line Interface (Bulk Processing)
Place your single master reference image in `data/original/` and all test images in `data/test/`.
```bash
python main.py --original-dir data/original --test-dir data/test --workers 4
```

Detected FAKE images will be moved to `output/detected_fakes/`, and REAL images to `output/detected_real/`. A detailed `.xlsx` report will be generated in `output/`.

## 🔒 Security & Robustness
- **No Information Leakage**: Raw stack traces are never exposed to the user. All critical errors are securely routed to internal log files (`secure_crash.log`).
- **Verified Safe Loading**: Every image goes through strict `PIL` header validation to ensure it's not a corrupted or malicious file pretending to be an image.
- **Enterprise Standards**: Completely type-hinted, robust cross-platform path management (`pathlib`), and fully standard Python `logging`.
