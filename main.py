import os
import argparse
import logging
from pathlib import Path
import concurrent.futures
from detector import ImageDetector
from reporter import Reporter
import shutil

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("Main")

def process_image(test_path: Path, master_original_path: Path, detector: ImageDetector, output_dir: Path) -> dict:
    logger.info(f"Analyzing {test_path.name}...")
    try:
        metrics = detector.compare_images(master_original_path, test_path)
        
        if "error" in metrics:
            logger.error(f"Error processing {test_path.name}: {metrics['error']}")
            return None

        entry = {
            "Filename": test_path.name,
            "Original_Reference": master_original_path.name,
            "Is_Fake": metrics["is_fake"],
            "Confidence_Accuracy(%)": metrics["accuracy_confidence"],
            "SSIM_Index": metrics["ssim"],
            "Pixel_Diff(%)": metrics["diff_percentage"],
            "AI_Similarity": metrics["ai_similarity"],
            "Freq_Diff_Ratio": metrics["freq_diff_ratio"],
            "Size_Modified": metrics["size_modified"]
        }
        
        # Save images to respective folders
        dest_folder = output_dir / ("detected_fakes" if metrics["is_fake"] else "detected_real")
        dest_folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(test_path, dest_folder / test_path.name)
        
        status = "[FAKE]" if metrics["is_fake"] else "[REAL]"
        logger.info(f"Result for {test_path.name}: {status} | Confidence: {metrics['accuracy_confidence']}%")
        return entry
        
    except Exception as e:
        logger.error(f"An unexpected internal error occurred while processing {test_path.name}. Stack trace hidden for security.")
        import traceback
        with open("secure_crash.log", "a") as f:
            f.write(f"--- CRASH LOG FOR {test_path.name} ---\n")
            f.write(traceback.format_exc())
        return None

def main():
    parser = argparse.ArgumentParser(description="Industry Level GAN Image Detector")
    parser.add_argument("--original-dir", type=str, default="data/original", help="Directory containing the master original image")
    parser.add_argument("--test-dir", type=str, default="data/test", help="Directory containing images to test")
    parser.add_argument("--output-dir", type=str, default="output", help="Directory to save results and reports")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel workers for processing")
    args = parser.parse_args()

    orig_dir = Path(args.original_dir)
    test_dir = Path(args.test_dir)
    out_dir = Path(args.output_dir)
    
    logger.info("Initializing GAN Image Detector...")
    
    detector = ImageDetector()
    reporter = Reporter(out_dir / "detection_report.xlsx")
    
    original_images = sorted(list(orig_dir.glob("*.*")))
    test_images = sorted(list(test_dir.glob("*.*")))

    if not original_images:
        logger.error(f"No original images found in {orig_dir}")
        return
    
    master_original_path = original_images[0]
    logger.info(f"Using Master Original: {master_original_path.name}")

    if not test_images:
        logger.warning(f"No test images found in {test_dir}")
        return

    logger.info(f"Found {len(test_images)} test images. Processing with {args.workers} workers...")

    results = []
    # Using ThreadPoolExecutor since most of OpenCV and PyTorch ops release the GIL or are I/O bound
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_path = {executor.submit(process_image, p, master_original_path, detector, out_dir): p for p in test_images}
        for future in concurrent.futures.as_completed(future_to_path):
            res = future.result()
            if res:
                results.append(res)

    if results:
        reporter.save_report(results)
    else:
        logger.warning("No results to save.")

if __name__ == "__main__":
    main()
