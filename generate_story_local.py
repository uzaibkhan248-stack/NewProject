"""
Identity-Preserving Image Story Generator - LOCAL VERSION
============================================================
Uses locally cached Stable Diffusion model with IP-Adapter.
No internet required after initial setup, runs entirely on your machine.
"""

import os
import sys
import json
import warnings
from pathlib import Path
from datetime import datetime

warnings.filterwarnings('ignore')

# Check dependencies
def ensure_packages():
    packages = [
        ('torch', 'torch'),
        ('diffusers', 'diffusers'),
        ('transformers', 'transformers'),
        ('cv2', 'opencv-python'),
        ('PIL', 'Pillow'),
        ('numpy', 'numpy'),
    ]
    for module, pkg in packages:
        try:
            if module == 'cv2':
                import cv2
            elif module == 'PIL':
                from PIL import Image
            else:
                __import__(module)
        except ImportError:
            print(f"Installing {pkg}...")
            import subprocess
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

ensure_packages()

import torch
import numpy as np
import cv2
from PIL import Image


class LocalImageGenerator:
    """Generate images using locally cached Stable Diffusion model."""
    
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.pipe = None
        
        print(f"🖥️  Device: {self.device}")
        if self.device == "cpu":
            print("⚠️  Running on CPU - generation will be slow (5-15 min per image)")
    
    def extract_face(self, image_path):
        """Extract face region from reference image."""
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Cannot load: {image_path}")
        
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Detect face
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) == 0:
            print("⚠️  No face detected, using full image")
            return Image.fromarray(rgb), self._describe_image(rgb)
        
        # Get largest face
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        
        # Expand region
        ih, iw = img.shape[:2]
        pad = int(max(w, h) * 0.5)
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(iw, x + w + pad), min(ih, y + h + pad)
        
        face_region = rgb[y1:y2, x1:x2]
        print(f"✅ Face detected at ({x}, {y})")
        
        return Image.fromarray(face_region), self._describe_image(face_region)
    
    def _describe_image(self, img_array):
        """Generate text description of the child's appearance."""
        avg = np.mean(img_array, axis=(0, 1))
        
        # Skin tone
        if avg[0] > 180:
            skin = "fair skin"
        elif avg[0] > 140:
            skin = "light skin"
        else:
            skin = "medium skin tone"
        
        # Hair (top portion)
        hair_region = img_array[:img_array.shape[0]//4, :]
        hair_avg = np.mean(hair_region)
        
        if hair_avg < 60:
            hair = "dark hair"
        elif hair_avg < 120:
            hair = "brown hair"
        else:
            hair = "light brown hair"
        
        return f"young child with {hair} and {skin}"
    
    def setup_pipeline(self):
        """Load Stable Diffusion pipeline."""
        from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
        
        print("🚀 Loading Stable Diffusion model...")
        
        self.pipe = StableDiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            torch_dtype=self.dtype,
            safety_checker=None,
        )
        
        # Fast scheduler
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config
        )
        
        self.pipe = self.pipe.to(self.device)
        
        # Try to load IP-Adapter for identity preservation
        try:
            print("🎭 Loading IP-Adapter...")
            self.pipe.load_ip_adapter(
                "h94/IP-Adapter",
                subfolder="models",
                weight_name="ip-adapter-plus-face_sd15.bin"
            )
            self.pipe.set_ip_adapter_scale(0.6)
            self.has_ip_adapter = True
            print("✅ IP-Adapter loaded - identity will be preserved")
        except Exception as e:
            print(f"⚠️  IP-Adapter not available: {str(e)[:50]}")
            print("   Generating with text prompts only")
            self.has_ip_adapter = False
        
        print("✅ Pipeline ready")
    
    def get_scenes(self, child_desc):
        """Get scene prompts."""
        quality = "photorealistic, professional photo, natural lighting, 8k, detailed skin"
        negative = "cartoon, anime, drawing, painting, cgi, plastic, blurry, deformed, ugly"
        
        return [
            {
                "name": "Garden_Discovery",
                "prompt": f"professional photograph of a {child_desc}, kneeling in sunlit garden, observing a butterfly on flower, curious expression, soft morning light, bokeh background, {quality}",
                "negative": negative
            },
            {
                "name": "Beach_Adventure",
                "prompt": f"professional photograph of a {child_desc}, walking barefoot on sandy beach at sunset, holding seashell, golden light, gentle waves, {quality}",
                "negative": negative
            },
            {
                "name": "Cozy_Reading",
                "prompt": f"professional photograph of a {child_desc}, sitting by window reading a picture book, soft window light, cozy room, peaceful moment, {quality}",
                "negative": negative
            }
        ]
    
    def generate_image(self, face_image, prompt, negative_prompt, seed=None):
        """Generate a single image."""
        if seed is None:
            seed = np.random.randint(0, 2**31 - 1)  # Use int32 max for Windows compatibility
        
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        
        kwargs = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "num_inference_steps": 25 if self.device == "cpu" else 40,
            "guidance_scale": 7.5,
            "generator": generator,
            "width": 512,
            "height": 512,
        }
        
        if self.has_ip_adapter:
            kwargs["ip_adapter_image"] = face_image
        
        result = self.pipe(**kwargs)
        return result.images[0], seed
    
    def generate_story(self, reference_path, output_dir):
        """Generate the 3-image story."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print("\n" + "="*60)
        print("🎬 LOCAL IMAGE STORY GENERATOR")
        print("="*60)
        
        # Extract face
        print(f"\n📸 Processing: {reference_path}")
        face_img, child_desc = self.extract_face(reference_path)
        print(f"📝 Description: {child_desc}")
        
        # Save reference
        face_img.save(output_path / "reference_face.png")
        
        # Setup pipeline
        self.setup_pipeline()
        
        # Get scenes
        scenes = self.get_scenes(child_desc)
        results = []
        
        for i, scene in enumerate(scenes, 1):
            print(f"\n{'='*50}")
            print(f"🖼️  Generating {i}/3: {scene['name']}")
            print('='*50)
            
            try:
                image, seed = self.generate_image(
                    face_img,
                    scene['prompt'],
                    scene['negative']
                )
                
                filename = f"story_{i:02d}_{scene['name']}.png"
                filepath = output_path / filename
                image.save(filepath)
                
                results.append({
                    'scene': scene['name'],
                    'file': str(filepath),
                    'seed': seed,
                    'success': True
                })
                
                print(f"✅ Saved: {filename}")
                
            except Exception as e:
                print(f"❌ Error: {e}")
                results.append({
                    'scene': scene['name'],
                    'success': False,
                    'error': str(e)
                })
        
        # Summary
        print("\n" + "="*60)
        print("📋 COMPLETE")
        print("="*60)
        
        success = sum(1 for r in results if r.get('success'))
        print(f"\n✅ Generated {success}/{len(scenes)} images")
        print(f"📁 Output: {output_path.absolute()}")
        
        # Save metadata
        with open(output_path / 'metadata.json', 'w') as f:
            json.dump({
                'reference': str(reference_path),
                'child_description': child_desc,
                'ip_adapter_used': self.has_ip_adapter,
                'device': self.device,
                'generated_at': datetime.now().isoformat(),
                'results': results
            }, f, indent=2)
        
        print("\n✨ Done!")
        return results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Local Image Story Generator")
    parser.add_argument("reference_image", help="Reference image path")
    parser.add_argument("--output", "-o", default="./output", help="Output directory")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.reference_image):
        print(f"❌ Image not found: {args.reference_image}")
        sys.exit(1)
    
    generator = LocalImageGenerator()
    generator.generate_story(args.reference_image, args.output)


if __name__ == "__main__":
    main()
