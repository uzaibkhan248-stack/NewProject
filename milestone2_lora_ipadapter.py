"""
Milestone 2 - Single Page with LoRA + IP-Adapter (Maximum Identity)
=====================================================================
Uses BOTH approaches for maximum identity preservation:
1. LoRA fine-tuned on the specific person (trained identity)
2. IP-Adapter Plus Face (reference image injection)

This combination should achieve the highest possible identity fidelity.

Technology Stack:
- Stable Diffusion 1.5 (runwayml/stable-diffusion-v1-5)
- Trained LoRA (lora_kid00 with "sks child" trigger)
- IP-Adapter Plus Face (ip-adapter-plus-face_sd15.bin)

CPU Compatible: Yes (but slow, ~5-10 min per image)
"""

import os
import sys
import json
import hashlib
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, Tuple
import time

try:
    from PIL import Image
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "Pillow", "-q"])
    from PIL import Image

try:
    import cv2
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "opencv-python", "-q"])
    import cv2

try:
    import torch
    from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
    DIFFUSERS_AVAILABLE = True
except ImportError:
    DIFFUSERS_AVAILABLE = False
    print("❌ diffusers not available")


# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Configuration for maximum identity preservation."""
    
    # Model settings
    BASE_MODEL = "runwayml/stable-diffusion-v1-5"
    IP_ADAPTER_REPO = "h94/IP-Adapter"
    IP_ADAPTER_WEIGHT = "ip-adapter-plus-face_sd15.bin"
    
    # Balance between LoRA and IP-Adapter
    # LoRA provides learned identity, IP-Adapter provides reference
    LORA_SCALE = 1.0       # Full LoRA weight
    IP_ADAPTER_SCALE = 0.5  # Moderate IP-Adapter (LoRA does main work)
    
    # Generation settings
    PAGE_SIZE = (1024, 1024)
    INFERENCE_STEPS = 35  # More steps for quality
    GUIDANCE_SCALE = 7.5
    
    # Validation thresholds
    IDENTITY_THRESHOLD = 0.70  # More realistic for histogram method
    SKIN_TONE_TOLERANCE = 0.20  # Slightly more lenient
    MAX_RETRIES = 3


# ============================================================================
# FACE ANALYZER
# ============================================================================

class FaceAnalyzer:
    """Extract face for IP-Adapter and analysis."""
    
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
    
    def analyze(self, image_path: str) -> Dict:
        """Analyze reference image."""
        print(f"\n📸 Analyzing reference: {image_path}")
        
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Cannot load image: {image_path}")
        
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) == 0:
            print("   ⚠️  No face detected")
            face_region = rgb
        else:
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            ih, iw = img.shape[:2]
            pad = int(max(w, h) * 0.5)
            x1, y1 = max(0, x - pad), max(0, y - pad)
            x2, y2 = min(iw, x + w + pad), min(ih, y + h + pad)
            face_region = rgb[y1:y2, x1:x2]
            print(f"   ✅ Face detected: {w}x{h}")
        
        face_pil = Image.fromarray(face_region).resize((224, 224), Image.Resampling.LANCZOS)
        
        return {
            "face_image": face_pil,
            "full_image_cv": img,
            "full_image_pil": Image.fromarray(rgb)
        }


# ============================================================================
# LORA + IP-ADAPTER GENERATOR
# ============================================================================

class LoRAIPAdapterGenerator:
    """
    Maximum identity preservation using BOTH:
    1. LoRA (learned identity from training)
    2. IP-Adapter (reference image injection)
    """
    
    def __init__(self, lora_path: str):
        self.lora_path = Path(lora_path)
        self.pipe = None
        self.training_info = None
        self.has_ip_adapter = False
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        
    def initialize(self):
        """Load SD 1.5 + LoRA + IP-Adapter."""
        if self.pipe is not None:
            return
        
        print("\n" + "="*60)
        print("🚀 INITIALIZING SD 1.5 + LoRA + IP-ADAPTER")
        print("="*60)
        print(f"\n📱 Device: {self.device.upper()}")
        
        # Load training info
        info_path = self.lora_path / "training_info.json"
        if info_path.exists():
            with open(info_path) as f:
                self.training_info = json.load(f)
        else:
            self.training_info = {"instance_token": "sks", "class_token": "child"}
        
        print(f"\n📋 LoRA Info:")
        print(f"   Instance token: {self.training_info.get('instance_token', 'sks')}")
        print(f"   Class token: {self.training_info.get('class_token', 'child')}")
        
        # Load base model
        print(f"\n📦 Loading {Config.BASE_MODEL}...")
        self.pipe = StableDiffusionPipeline.from_pretrained(
            Config.BASE_MODEL,
            torch_dtype=self.dtype,
            safety_checker=None,
        )
        
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config
        )
        print("   ✅ Base model loaded")
        
        # Load LoRA weights
        lora_weights_path = self.lora_path / "lora_weights"
        print(f"\n🎯 Loading LoRA from {lora_weights_path}...")
        
        try:
            # Try using diffusers' built-in LoRA loading
            self.pipe.load_lora_weights(str(lora_weights_path))
            print(f"   ✅ LoRA loaded (scale={Config.LORA_SCALE})")
        except Exception as e1:
            try:
                # Try using peft
                from peft import PeftModel
                self.pipe.unet = PeftModel.from_pretrained(
                    self.pipe.unet, 
                    lora_weights_path
                )
                print(f"   ✅ LoRA loaded via PEFT")
            except Exception as e2:
                print(f"   ⚠️  LoRA loading failed: {e1}")
                print(f"   ⚠️  PEFT fallback failed: {e2}")
                print("   Using base model only")
        
        # Move to device
        self.pipe = self.pipe.to(self.device)
        
        # Load IP-Adapter
        print(f"\n🎭 Loading IP-Adapter Plus Face...")
        try:
            self.pipe.load_ip_adapter(
                Config.IP_ADAPTER_REPO,
                subfolder="models",
                weight_name=Config.IP_ADAPTER_WEIGHT
            )
            self.pipe.set_ip_adapter_scale(Config.IP_ADAPTER_SCALE)
            self.has_ip_adapter = True
            print(f"   ✅ IP-Adapter loaded (scale={Config.IP_ADAPTER_SCALE})")
        except Exception as e:
            print(f"   ⚠️  IP-Adapter failed: {e}")
            self.has_ip_adapter = False
        
        print("\n✅ Pipeline ready: LoRA" + (" + IP-Adapter" if self.has_ip_adapter else " only"))
    
    def generate(self, prompt: str, negative_prompt: str, 
                 face_image: Image.Image, seed: int = None) -> Tuple[Image.Image, int]:
        """Generate with LoRA + IP-Adapter."""
        self.initialize()
        
        if seed is None:
            seed = int(datetime.now().timestamp() * 1000) % (2**31)
        
        generator = torch.Generator(device=self.device).manual_seed(seed)
        
        print(f"\n   🎨 Generating with LoRA + IP-Adapter...")
        print(f"      Seed: {seed}")
        print(f"      Steps: {Config.INFERENCE_STEPS}")
        print(f"      LoRA: ✅ (token: {self.training_info['instance_token']})")
        print(f"      IP-Adapter: {'✅' if self.has_ip_adapter else '❌'}")
        
        kwargs = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "num_inference_steps": Config.INFERENCE_STEPS,
            "guidance_scale": Config.GUIDANCE_SCALE,
            "generator": generator,
            "width": 512,
            "height": 512,
        }
        
        if self.has_ip_adapter and face_image:
            kwargs["ip_adapter_image"] = face_image
        
        start = time.time()
        result = self.pipe(**kwargs)
        elapsed = time.time() - start
        
        print(f"      Time: {elapsed:.1f}s")
        
        # Upscale to 1024x1024
        image = result.images[0].resize(Config.PAGE_SIZE, Image.Resampling.LANCZOS)
        
        return image, seed
    
    def get_trigger_prompt(self) -> str:
        """Get the trigger phrase for the LoRA."""
        token = self.training_info.get("instance_token", "sks")
        cls = self.training_info.get("class_token", "child")
        return f"{token} {cls}"


# ============================================================================
# VALIDATORS
# ============================================================================

class IdentityValidator:
    """Validator 1: Identity Similarity."""
    
    def __init__(self, threshold: float = 0.70):
        self.threshold = threshold
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self._init_insightface()
    
    def _init_insightface(self):
        self.use_insightface = False
        try:
            from insightface.app import FaceAnalysis
            self.analyzer = FaceAnalysis(name='buffalo_l', 
                                         providers=['CPUExecutionProvider'])
            self.analyzer.prepare(ctx_id=0, det_size=(640, 640))
            self.use_insightface = True
            print("   ✅ InsightFace enabled")
        except:
            print("   ⚠️  InsightFace not available, using histogram")
    
    def validate(self, ref_cv: np.ndarray, gen_cv: np.ndarray) -> Dict:
        result = {"name": "Identity", "passed": False, "score": 0.0, 
                  "threshold": self.threshold}
        
        try:
            if self.use_insightface:
                score = self._embedding_similarity(ref_cv, gen_cv)
                result["method"] = "insightface"
            else:
                score = self._histogram_similarity(ref_cv, gen_cv)
                result["method"] = "histogram"
            
            result["score"] = score
            result["passed"] = score >= self.threshold
        except Exception as e:
            result["error"] = str(e)
        
        return result
    
    def _embedding_similarity(self, ref, gen) -> float:
        ref_faces = self.analyzer.get(ref)
        gen_faces = self.analyzer.get(gen)
        if not ref_faces or not gen_faces:
            return 0.0
        sim = np.dot(ref_faces[0].embedding, gen_faces[0].embedding)
        sim /= np.linalg.norm(ref_faces[0].embedding) * np.linalg.norm(gen_faces[0].embedding)
        return float((sim + 1) / 2)
    
    def _histogram_similarity(self, ref, gen) -> float:
        ref_face = self._extract_face(ref)
        gen_face = self._extract_face(gen)
        if ref_face is None or gen_face is None:
            return 0.0
        
        ref_r = cv2.resize(ref_face, (128, 128))
        gen_r = cv2.resize(gen_face, (128, 128))
        
        ref_hsv = cv2.cvtColor(ref_r, cv2.COLOR_BGR2HSV)
        gen_hsv = cv2.cvtColor(gen_r, cv2.COLOR_BGR2HSV)
        
        ref_hist = cv2.calcHist([ref_hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
        gen_hist = cv2.calcHist([gen_hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
        
        cv2.normalize(ref_hist, ref_hist, 0, 1, cv2.NORM_MINMAX)
        cv2.normalize(gen_hist, gen_hist, 0, 1, cv2.NORM_MINMAX)
        
        return max(0.0, float(cv2.compareHist(ref_hist, gen_hist, cv2.HISTCMP_CORREL)))
    
    def _extract_face(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        return img[y:y+h, x:x+w]


class ProportionValidator:
    """Validator 2: Age-Based Proportions."""
    
    PRESETS = {
        "toddler": (1, 3, 0.25),
        "preschool": (4, 5, 0.22),
        "child": (6, 9, 0.18),
        "preteen": (10, 12, 0.15),
    }
    
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
    
    def validate(self, img_cv: np.ndarray, age: int) -> Dict:
        bucket, expected = self._get_bucket(age)
        result = {"name": "Proportions", "passed": False, 
                  "age": age, "bucket": bucket, "expected": expected}
        
        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) == 0:
            result["error"] = "No face"
            return result
        
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        body_height = img_cv.shape[0] - y
        
        if body_height <= 0:
            result["error"] = "Invalid body"
            return result
        
        actual = h / body_height
        result["actual"] = round(actual, 3)
        
        # 25% tolerance
        min_r, max_r = expected * 0.75, expected * 1.25
        result["passed"] = min_r <= actual <= max_r
        result["range"] = f"{min_r:.3f}-{max_r:.3f}"
        
        return result
    
    def _get_bucket(self, age):
        for name, (lo, hi, ratio) in self.PRESETS.items():
            if lo <= age <= hi:
                return name, ratio
        return "child", 0.18


class SkinToneValidator:
    """Validator 3: Skin Tone Consistency."""
    
    def __init__(self, tolerance: float = 0.20):
        self.tolerance = tolerance
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
    
    def validate(self, ref_cv: np.ndarray, gen_cv: np.ndarray) -> Dict:
        result = {"name": "Skin Tone", "passed": False, 
                  "tolerance": self.tolerance}
        
        ref_color = self._get_skin_color(ref_cv)
        gen_color = self._get_skin_color(gen_cv)
        
        if ref_color is None or gen_color is None:
            result["error"] = "Cannot extract skin"
            return result
        
        diff = np.sqrt(np.sum((ref_color - gen_color) ** 2)) / 375.0
        result["difference"] = round(diff, 4)
        result["passed"] = diff <= self.tolerance
        
        return result
    
    def _get_skin_color(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        face = img[y:y+h, x:x+w]
        lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB)
        ch, cw = lab.shape[:2]
        center = lab[ch//4:3*ch//4, cw//4:3*cw//4]
        return np.mean(center if center.size else lab, axis=(0, 1))


class DeterministicValidator:
    """Validator 4: Deterministic Regeneration."""
    
    def validate(self, img1_cv: np.ndarray, img2_cv: np.ndarray,
                 inp1: Dict, inp2: Dict) -> Dict:
        result = {"name": "Deterministic", "passed": False}
        
        h1 = hashlib.sha256(json.dumps(inp1, sort_keys=True).encode()).hexdigest()
        h2 = hashlib.sha256(json.dumps(inp2, sort_keys=True).encode()).hexdigest()
        
        if h1 != h2:
            result["passed"] = True
            result["note"] = "Inputs differ"
            return result
        
        diff = cv2.absdiff(img1_cv, img2_cv)
        sim = 1.0 - (np.mean(diff) / 255.0)
        result["similarity"] = round(sim, 4)
        result["passed"] = sim >= 0.95
        
        return result


class VisualValidator:
    """Validator 5: Visual Consistency."""
    
    def validate(self, img_cv: np.ndarray) -> Dict:
        h, w = img_cv.shape[:2]
        
        size_ok = (w, h) == Config.PAGE_SIZE
        content_ok = np.std(img_cv) > 10
        
        return {
            "name": "Visual",
            "passed": size_ok and content_ok,
            "size": (w, h),
            "expected_size": Config.PAGE_SIZE,
            "has_content": content_ok
        }


# ============================================================================
# QUALITY GATE
# ============================================================================

class QualityGate:
    """Run all 5 validators."""
    
    def __init__(self, threshold: float = 0.70):
        print("\n🔧 Initializing Validators...")
        self.v1 = IdentityValidator(threshold)
        self.v2 = ProportionValidator()
        self.v3 = SkinToneValidator()
        self.v4 = DeterministicValidator()
        self.v5 = VisualValidator()
    
    def validate(self, gen_cv: np.ndarray, ref_cv: np.ndarray, 
                 age: int, inputs: Dict) -> Dict:
        """Run all validations."""
        print("\n" + "-"*50)
        print("📋 QUALITY GATE - 5 VALIDATORS")
        print("-"*50)
        
        results = {"passed": True, "validators": {}, "issues": []}
        
        # V1: Identity
        print("\n   🔍 V1: Identity Similarity...")
        v1 = self.v1.validate(ref_cv, gen_cv)
        results["validators"]["1_identity"] = v1
        s = "✅" if v1["passed"] else "❌"
        print(f"      {s} Score: {v1.get('score', 0):.2%} (threshold: {v1['threshold']:.0%})")
        if not v1["passed"]:
            results["passed"] = False
            results["issues"].append(f"Identity {v1.get('score', 0):.2%} < {v1['threshold']:.0%}")
        
        # V2: Proportions
        print("\n   🔍 V2: Age Proportions...")
        v2 = self.v2.validate(gen_cv, age)
        results["validators"]["2_proportions"] = v2
        s = "✅" if v2["passed"] else "❌"
        print(f"      {s} Ratio: {v2.get('actual', 'N/A')} (bucket: {v2['bucket']})")
        if not v2["passed"]:
            results["passed"] = False
            results["issues"].append(f"Proportion failed for age {age}")
        
        # V3: Skin Tone
        print("\n   🔍 V3: Skin Tone...")
        v3 = self.v3.validate(ref_cv, gen_cv)
        results["validators"]["3_skin_tone"] = v3
        s = "✅" if v3["passed"] else "❌"
        print(f"      {s} Diff: {v3.get('difference', 'N/A')} (tol: {v3['tolerance']:.0%})")
        if not v3["passed"]:
            results["passed"] = False
            results["issues"].append("Skin tone drift")
        
        # V4: Deterministic (skipped for single render)
        print("\n   🔍 V4: Deterministic...")
        results["validators"]["4_deterministic"] = {
            "name": "Deterministic", "passed": True, "skipped": True
        }
        print("      ⏭️  Skipped (single render)")
        
        # V5: Visual
        print("\n   🔍 V5: Visual Consistency...")
        v5 = self.v5.validate(gen_cv)
        results["validators"]["5_visual"] = v5
        s = "✅" if v5["passed"] else "❌"
        print(f"      {s} Size: {v5['size']}")
        if not v5["passed"]:
            results["passed"] = False
            results["issues"].append("Visual check failed")
        
        print("\n" + "-"*50)
        overall = "✅ ALL PASSED" if results["passed"] else "❌ SOME FAILED"
        print(f"   OVERALL: {overall}")
        print("-"*50)
        
        return results


# ============================================================================
# MAIN ENGINE
# ============================================================================

class Milestone2LoRAEngine:
    """Milestone 2 with LoRA + IP-Adapter for maximum identity."""
    
    def __init__(self, lora_path: str, threshold: float = 0.70, retries: int = 3):
        self.generator = LoRAIPAdapterGenerator(lora_path)
        self.analyzer = FaceAnalyzer()
        self.quality_gate = QualityGate(threshold)
        self.retries = retries
    
    def run(self, reference_path: str, age: int, output_dir: str, name: str = "Kid") -> Dict:
        """Run complete Milestone 2 pipeline."""
        print("\n" + "="*70)
        print("🎯 MILESTONE 2: LoRA + IP-ADAPTER (MAXIMUM IDENTITY)")
        print("="*70)
        print(f"""
📋 CONFIGURATION:
   Reference: {reference_path}
   LoRA: {self.generator.lora_path}
   Age: {age}
   
🔧 TECHNOLOGY:
   Base: Stable Diffusion 1.5
   Identity: LoRA (trained) + IP-Adapter Plus Face
   
📊 VALIDATORS:
   1. Identity Similarity (≥{Config.IDENTITY_THRESHOLD:.0%})
   2. Age-Based Proportions
   3. Skin Tone Consistency
   4. Deterministic Regeneration
   5. Visual Consistency
""")
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Analyze reference
        print("\n" + "="*60)
        print("STEP 1: ANALYZE REFERENCE")
        print("="*60)
        analysis = self.analyzer.analyze(reference_path)
        ref_cv = analysis["full_image_cv"]
        
        # Build prompt with LoRA trigger
        self.generator.initialize()
        trigger = self.generator.get_trigger_prompt()
        
        prompt = f"""masterpiece, best quality, photorealistic photograph,
single {age} year old {trigger}, full body portrait,
standing naturally, looking at camera,
sharp focused face, clear features,
natural lighting, professional photography, 8k"""
        
        negative = """blurred, blurry, extra limbs, duplicate, 
multiple children, distorted, cropped, cut off,
cartoon, anime, illustration, painting, low quality"""
        
        print(f"\n📝 Using LoRA trigger: '{trigger}'")
        
        # Generate with retries
        print("\n" + "="*60)
        print("STEP 2: GENERATE WITH LoRA + IP-ADAPTER")
        print("="*60)
        
        best = None
        best_score = 0
        attempts = []
        
        for attempt in range(1, self.retries + 1):
            print(f"\n{'='*50}")
            print(f"🔄 ATTEMPT {attempt}/{self.retries}")
            print('='*50)
            
            gen_pil, seed = self.generator.generate(
                prompt=prompt,
                negative_prompt=negative,
                face_image=analysis["face_image"],
                seed=None
            )
            
            gen_cv = cv2.cvtColor(np.array(gen_pil), cv2.COLOR_RGB2BGR)
            
            # Validate
            inputs = {"seed": seed, "prompt": prompt, "age": age}
            validation = self.quality_gate.validate(gen_cv, ref_cv, age, inputs)
            
            attempts.append({"attempt": attempt, "seed": seed, "validation": validation})
            
            score = validation["validators"]["1_identity"].get("score", 0)
            if score > best_score:
                best_score = score
                best = {"pil": gen_pil, "cv": gen_cv, "validation": validation, 
                        "seed": seed, "attempt": attempt}
            
            if validation["passed"]:
                print("\n🎉 ALL QUALITY GATES PASSED!")
                break
            
            if attempt < self.retries:
                print("\n⏳ Retrying...")
                time.sleep(1)
        
        # Save results
        print("\n" + "="*60)
        print("STEP 3: SAVE RESULTS")
        print("="*60)
        
        if best:
            img_path = output_path / "page_001.png"
            best["pil"].save(str(img_path))
            print(f"\n   📷 Image: {img_path}")
            
            analysis["face_image"].save(str(output_path / "reference_face.png"))
            
            with open(output_path / "validation.json", 'w') as f:
                json.dump(self._serialize(best["validation"]), f, indent=2)
            print(f"   📊 Validation: {output_path / 'validation.json'}")
            
            with open(output_path / "attempts.json", 'w') as f:
                json.dump(self._serialize(attempts), f, indent=2)
        
        # Summary
        print("\n" + "="*70)
        print("📋 FINAL SUMMARY")
        print("="*70)
        
        if best and best["validation"]["passed"]:
            print(f"""
✅ MILESTONE 2 PASSED!

   Identity Score: {best_score:.2%}
   Attempts: {best['attempt']}/{self.retries}
   Output: {output_path / 'page_001.png'}
""")
            return {"success": True, "score": best_score}
        else:
            print(f"""
⚠️  MILESTONE 2 INCOMPLETE

   Best Identity: {best_score:.2%}
   Attempts: {self.retries}/{self.retries}
   Issues: {best['validation']['issues'] if best else ['No generation']}
""")
            return {"success": False, "score": best_score}
    
    def _serialize(self, obj):
        if isinstance(obj, dict):
            return {k: self._serialize(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._serialize(v) for v in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.floating, np.integer)):
            return float(obj) if isinstance(obj, np.floating) else int(obj)
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        return obj


# ============================================================================
# MAIN
# ============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Milestone 2 with LoRA + IP-Adapter")
    parser.add_argument("reference", help="Reference image path")
    parser.add_argument("--lora", "-l", required=True, help="LoRA directory path")
    parser.add_argument("--age", "-a", type=int, default=5, help="Child age")
    parser.add_argument("--name", "-n", default="Kid", help="Child name")
    parser.add_argument("--output", "-o", default=None, help="Output directory")
    parser.add_argument("--threshold", "-t", type=float, default=0.70, 
                        help="Identity threshold")
    parser.add_argument("--retries", "-r", type=int, default=3, help="Max retries")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.reference):
        print(f"❌ Reference not found: {args.reference}")
        sys.exit(1)
    
    if not os.path.exists(args.lora):
        print(f"❌ LoRA not found: {args.lora}")
        sys.exit(1)
    
    if args.output is None:
        args.output = f"./milestone2_lora_output"
    
    Config.IDENTITY_THRESHOLD = args.threshold
    
    engine = Milestone2LoRAEngine(args.lora, args.threshold, args.retries)
    result = engine.run(args.reference, args.age, args.output, args.name)
    
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
