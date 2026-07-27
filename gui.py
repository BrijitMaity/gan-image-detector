import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import os
from detector import ImageDetector
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("GUI")

class GANDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("GAN Image Detector - Enterprise Edition")
        self.root.geometry("850x650")
        
        # We need a text box first to show loading messages
        # Let's define frames first
        self.top_frame = tk.Frame(root)
        self.top_frame.pack(pady=20)
        
        self.mid_frame = tk.Frame(root)
        self.mid_frame.pack(pady=10)
        
        self.bottom_frame = tk.Frame(root)
        self.bottom_frame.pack(pady=10, fill=tk.BOTH, expand=True)
        
        self.result_text = tk.Text(self.bottom_frame, font=("Consolas", 11), state=tk.DISABLED, wrap=tk.WORD, bg="#1e1e1e", fg="#00ff00")
        self.result_text.pack(padx=20, pady=10, fill=tk.BOTH, expand=True)
        
        self.append_text("Loading deep perceptual AI models... please wait.\n")
        self.root.update()
        
        self.detector = ImageDetector()
        
        self.orig_path = None
        self.test_path = None
        
        self.lbl_orig = tk.Label(self.mid_frame, text="Original Image\n(Select an image)", bg="lightgray", width=40, height=15)
        self.lbl_orig.grid(row=0, column=0, padx=20)
        
        self.lbl_test = tk.Label(self.mid_frame, text="Test Image\n(Select an image)", bg="lightgray", width=40, height=15)
        self.lbl_test.grid(row=0, column=1, padx=20)
        
        self.btn_orig = tk.Button(self.top_frame, text="1. Select Master Original", command=self.load_original, font=("Arial", 10, "bold"))
        self.btn_orig.grid(row=0, column=0, padx=10)
        
        self.btn_test = tk.Button(self.top_frame, text="2. Select Suspect Image", command=self.load_test, font=("Arial", 10, "bold"))
        self.btn_test.grid(row=0, column=1, padx=10)
        
        self.btn_run = tk.Button(self.top_frame, text="3. Run Detection", command=self.run_detection, bg="darkred", fg="white", font=("Arial", 12, "bold"))
        self.btn_run.grid(row=0, column=2, padx=30)
        
        self.append_text("Welcome to the GAN Image Detector GUI.\nPlease load a Master Original and a Suspect Image, then click Run Detection.")

    def load_original(self):
        path = filedialog.askopenfilename(title="Select Original Image", filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp")])
        if path:
            self.orig_path = Path(path)
            self.display_image(self.orig_path, self.lbl_orig)

    def load_test(self):
        path = filedialog.askopenfilename(title="Select Suspect Image", filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp")])
        if path:
            self.test_path = Path(path)
            self.display_image(self.test_path, self.lbl_test)

    def display_image(self, path: Path, label):
        try:
            img = Image.open(path)
            img.thumbnail((300, 300))
            img_tk = ImageTk.PhotoImage(img)
            label.config(image=img_tk, text="")
            label.image = img_tk
        except Exception as e:
            logger.error(f"Could not load image: {e}")
            messagebox.showerror("Error", f"Could not load image:\n{e}")

    def run_detection(self):
        if not self.orig_path or not self.test_path:
            messagebox.showwarning("Warning", "Please select BOTH an Original and a Suspect image first.")
            return
            
        self.append_text("Analyzing images, please wait...\n")
        self.root.update()
        
        try:
            metrics = self.detector.compare_images(self.orig_path, self.test_path)
            
            if "error" in metrics:
                self.append_text(f"Error: {metrics['error']}\n")
                return
                
            is_fake = metrics['is_fake']
            conf = metrics['accuracy_confidence']
            ssim_score = metrics['ssim']
            diff_pct = metrics['diff_percentage']
            ai_sim = metrics['ai_similarity']
            freq_diff = metrics['freq_diff_ratio']
            size_mod = metrics['size_modified']
            
            result_str = "FAKE / MODIFIED" if is_fake else "REAL / ORIGINAL"
            
            output = f"--- DETECTION COMPLETE ---\n"
            output += f"FINAL VERDICT: {result_str} (Confidence: {conf}%)\n\n"
            output += "=== REASONING & METRICS ===\n"
            
            if size_mod:
                output += "-> WARNING: Image size/resolution is different from the original. Immediate FLAG.\n\n"
                
            output += f"[1] Pixel Difference: {diff_pct}%\n"
            if diff_pct > 0:
                output += "    -> Even a >0% difference means pixels were mathematically altered.\n"
            else:
                output += "    -> 0% difference means it is a perfect byte-for-byte structural copy.\n"
                
            output += f"\n[2] Structural Similarity (SSIM): {ssim_score}\n"
            if ssim_score < 1.0:
                output += "    -> A score less than 1.0 indicates structural tampering or lossy compression.\n"
            else:
                output += "    -> A perfect 1.0 means the underlying image structure is identical.\n"
                
            output += f"\n[3] AI Perceptual Similarity (ResNet18): {ai_sim}\n"
            if ai_sim < 0.99:
                output += "    -> A lower score indicates deep perceptual drift. The AI detects modified textures or deepfake patterns.\n"
            else:
                output += "    -> 0.99+ means the deep AI features match the original perfectly.\n"
                
            output += f"\n[4] Frequency Difference Ratio: {freq_diff}\n"
            if freq_diff > 0.001:
                output += "    -> High variance in frequency typically reveals hidden watermarks or aggressive sharpening.\n"
            else:
                output += "    -> Normal frequency signature.\n"
                
            self.append_text(output)
            
        except Exception as e:
            logger.exception("Critical error during GUI Analysis.")
            self.append_text("\n[ERROR] An unexpected internal error occurred. Please check the secure application logs. The raw stack trace has been hidden for security purposes.\n")

    def append_text(self, text):
        self.result_text.config(state=tk.NORMAL)
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, text)
        self.result_text.config(state=tk.DISABLED)

if __name__ == "__main__":
    root = tk.Tk()
    app = GANDetectionApp(root)
    root.mainloop()
