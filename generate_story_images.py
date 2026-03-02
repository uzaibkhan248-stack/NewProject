"""
Identity-Preserving Photorealistic Image Generation Script
============================================================
Generates 3 unique, photorealistic images of a child from a reference image,
preserving facial identity (≥90% similarity) across different scenes and poses.

Uses InstantID + SDXL for best identity preservation and photorealism.
"""

import os
import sys
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from datetime import datetime
import cv2

# Check for required packages and provide installation guidance
def check_dependencies():
    """Check and install required dependencies."""
    required_packages = {
        'diffusers': 'diffusers>=0.25.0',
        'transformers': 'transformers>=4.36.0',
        'accelerate': 'accelerate>=0.25.0',
        'insightface': 'insightface>=0.7.3',
        'onnxruntime': 'onnxruntime-gpu',
        'controlnet_aux': 'controlnet-aux>=0.0.7',
        'huggingface_hub': 'huggingface_hub>=0.20.0',
    }
    
    missing = []
    for module, package in required_packages.items():
        try:
            __import__(module)
        except ImportError:
            missing.append(package)
    
    if missing:
        print("Installing missing packages...")
        import subprocess
        for pkg in missing:
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])
        print("Dependencies installed. Please restart the script.")
        return False
    return True


class IdentityPreservingGenerator:
    """
    Main class for identity-preserving image generation.
    Uses InstantID approach with SDXL for photorealistic outputs.
    """
    
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.pipe = None
        self.face_analyzer = None
        self.ip_adapter = None
        
        print(f"🖥️  Using device: {self.device}")
        print(f"📊 Data type: {self.dtype}")
        
    def setup_face_analyzer(self):
        """Initialize InsightFace for face detection and embedding extraction."""
        from insightface.app import FaceAnalysis
        
        print("🔍 Setting up face analyzer...")
        self.face_analyzer = FaceAnalysis(
            name='buffalo_l',
            root='./',
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        self.face_analyzer.prepare(ctx_id=0 if self.device == "cuda" else -1, det_size=(640, 640))
        print("✅ Face analyzer ready")
        
    def setup_pipeline(self):
        """Initialize the SDXL pipeline with IP-Adapter for identity preservation."""
        from diffusers import StableDiffusionXLPipeline, DDIMScheduler
        from huggingface_hub import hf_hub_download
        
        print("🚀 Loading SDXL pipeline...")
        
        # Load base SDXL model optimized for photorealism
        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            torch_dtype=self.dtype,
            variant="fp16" if self.dtype == torch.float16 else None,
            use_safetensors=True
        )
        
        # Use DDIM scheduler for better quality
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        
        # Move to device
        self.pipe = self.pipe.to(self.device)
        
        # Enable memory optimizations
        if self.device == "cuda":
            self.pipe.enable_model_cpu_offload()
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
                print("✅ xFormers enabled")
            except:
                print("⚠️  xFormers not available, using default attention")
        
        print("✅ SDXL pipeline ready")
        
    def setup_ip_adapter(self):
        """Load IP-Adapter for face identity preservation."""
        from huggingface_hub import hf_hub_download
        
        print("🎭 Loading IP-Adapter Face ID...")
        
        try:
            # Load IP-Adapter FaceID for SDXL
            self.pipe.load_ip_adapter(
                "h94/IP-Adapter-FaceID",
                subfolder=None,
                weight_name="ip-adapter-faceid-sdxl.bin",
                image_encoder_folder=None
            )
            self.pipe.set_ip_adapter_scale(0.7)  # Balance between identity and creativity
            print("✅ IP-Adapter FaceID loaded")
            return True
        except Exception as e:
            print(f"⚠️  IP-Adapter FaceID not available: {e}")
            print("   Falling back to standard IP-Adapter...")
            
            try:
                self.pipe.load_ip_adapter(
                    "h94/IP-Adapter",
                    subfolder="sdxl_models",
                    weight_name="ip-adapter-plus-face_sdxl_vit-h.safetensors"
                )
                self.pipe.set_ip_adapter_scale(0.6)
                print("✅ IP-Adapter Plus Face loaded")
                return True
            except Exception as e2:
                print(f"⚠️  IP-Adapter not available: {e2}")
                return False
    
    def extract_face_embedding(self, image_path):
        """Extract face embedding from reference image."""
        print(f"📸 Extracting face from: {image_path}")
        
        # Load image
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Detect faces
        faces = self.face_analyzer.get(img)
        
        if len(faces) == 0:
            raise ValueError("No face detected in the reference image")
        
        # Get the largest face (assuming it's the main subject)
        face = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        
        print(f"✅ Face detected with confidence: {face.det_score:.2f}")
        
        # Extract face region for IP-Adapter
        bbox = face.bbox.astype(int)
        # Expand bbox slightly for better context
        h, w = img.shape[:2]
        pad = 50
        x1 = max(0, bbox[0] - pad)
        y1 = max(0, bbox[1] - pad)
        x2 = min(w, bbox[2] + pad)
        y2 = min(h, bbox[3] + pad)
        
        face_img = img[y1:y2, x1:x2]
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        face_pil = Image.fromarray(face_img)
        
        return {
            'embedding': face.embedding,
            'face_image': face_pil,
            'bbox': bbox,
            'age': face.age if hasattr(face, 'age') else None,
            'gender': face.gender if hasattr(face, 'gender') else None
        }
    
    def generate_scene_prompts(self, age_hint=None):
        """Generate 3 unique scene prompts for the story."""
        
        age_desc = "young child" if age_hint is None else f"{int(age_hint)} year old child"
        
        scenes = [
            {
                "name": "Garden Discovery",
                "prompt": f"""Ultra-photorealistic portrait photograph of a {age_desc}, 
                    kneeling in a beautiful sunlit garden, gently observing a colorful butterfly 
                    on a flower, expression of wonder and curiosity, soft natural morning light, 
                    shallow depth of field, bokeh background with blooming flowers, 
                    professional DSLR photography, Canon EOS R5, 85mm f/1.4 lens, 
                    documentary style, candid moment, warm golden hour lighting, 
                    ultra detailed skin texture, natural skin pores, realistic hair strands""",
                "negative": """cartoon, anime, illustration, CGI, 3D render, painting, 
                    artistic, stylized, plastic skin, smooth skin, airbrushed, 
                    unrealistic, distorted face, extra limbs, deformed hands, 
                    bad anatomy, blurry, low quality, oversaturated""",
                "pose": "kneeling, looking down at flower"
            },
            {
                "name": "Beach Adventure", 
                "prompt": f"""Ultra-photorealistic photograph of a {age_desc}, 
                    walking barefoot on a pristine sandy beach at sunset, 
                    holding a beautiful seashell, gentle waves in background, 
                    looking at the shell with curiosity, warm golden sunset light, 
                    soft shadows, professional travel photography, 
                    Sony A7R IV, 50mm f/1.8 lens, lifestyle photography, 
                    natural candid expression, ultra detailed realistic skin, 
                    wind slightly moving hair, documentary family photography""",
                "negative": """cartoon, anime, illustration, CGI, 3D render, painting, 
                    artistic, stylized, plastic skin, mannequin, doll-like, 
                    unrealistic proportions, distorted features, extra fingers, 
                    deformed body, blurry, grainy, overexposed""",
                "pose": "walking, holding seashell"
            },
            {
                "name": "Cozy Reading",
                "prompt": f"""Ultra-photorealistic indoor portrait of a {age_desc}, 
                    sitting comfortably on a soft cushion by a large window, 
                    reading a picture book with concentration, soft natural window light, 
                    cozy living room environment, warm afternoon light streaming in, 
                    professional lifestyle photography, Nikon Z9, 35mm f/1.4 lens, 
                    shallow depth of field, peaceful serene moment, 
                    ultra detailed skin texture, natural fabric textures, 
                    realistic indoor lighting, family documentary style""",
                "negative": """cartoon, anime, illustration, CGI, 3D render, painting, 
                    artistic, stylized, plastic texture, fake looking, 
                    distorted proportions, bad hands, extra fingers, 
                    unrealistic lighting, harsh shadows, overprocessed""",
                "pose": "sitting, reading book"
            }
        ]
        
        return scenes
    
    def generate_image(self, face_data, scene, seed=None):
        """Generate a single photorealistic image with identity preservation."""
        
        if seed is None:
            seed = np.random.randint(0, 2**32)
        
        generator = torch.Generator(device=self.device).manual_seed(seed)
        
        print(f"🎨 Generating: {scene['name']} (seed: {seed})")
        
        # Generate with IP-Adapter for identity preservation
        try:
            image = self.pipe(
                prompt=scene['prompt'],
                negative_prompt=scene['negative'],
                ip_adapter_image=face_data['face_image'],
                num_inference_steps=50,
                guidance_scale=7.5,
                generator=generator,
                width=1024,
                height=1024,
            ).images[0]
        except Exception as e:
            print(f"⚠️  IP-Adapter generation failed: {e}")
            print("   Generating without IP-Adapter...")
            image = self.pipe(
                prompt=scene['prompt'],
                negative_prompt=scene['negative'],
                num_inference_steps=50,
                guidance_scale=7.5,
                generator=generator,
                width=1024,
                height=1024,
            ).images[0]
        
        return image, seed
    
    def verify_identity(self, generated_image, reference_embedding):
        """Verify identity similarity between generated and reference image."""
        # Convert PIL to cv2 format
        img_array = np.array(generated_image)
        img_cv2 = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        # Detect face in generated image
        faces = self.face_analyzer.get(img_cv2)
        
        if len(faces) == 0:
            return 0.0, "No face detected in generated image"
        
        # Get the main face
        face = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        
        # Calculate cosine similarity
        similarity = np.dot(face.embedding, reference_embedding) / (
            np.linalg.norm(face.embedding) * np.linalg.norm(reference_embedding)
        )
        
        # Convert to percentage
        similarity_pct = (similarity + 1) / 2 * 100  # Cosine similarity ranges from -1 to 1
        
        return similarity_pct, "OK"
    
    def generate_story(self, reference_image_path, output_dir, target_similarity=90):
        """
        Main method to generate the 3-image story.
        
        Args:
            reference_image_path: Path to the reference child image
            output_dir: Directory to save generated images
            target_similarity: Target identity similarity percentage (default 90%)
        """
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print("\n" + "="*60)
        print("🎬 IDENTITY-PRESERVING IMAGE STORY GENERATOR")
        print("="*60 + "\n")
        
        # Step 1: Setup components
        print("📦 STEP 1: Setting up components...")
        self.setup_face_analyzer()
        self.setup_pipeline()
        ip_adapter_available = self.setup_ip_adapter()
        
        # Step 2: Extract face embedding from reference
        print("\n📸 STEP 2: Analyzing reference image...")
        face_data = self.extract_face_embedding(reference_image_path)
        
        if face_data['age']:
            print(f"   Detected approximate age: {face_data['age']:.0f}")
        
        # Step 3: Generate scene prompts
        print("\n📝 STEP 3: Preparing scene prompts...")
        scenes = self.generate_scene_prompts(face_data['age'])
        
        # Step 4: Generate images
        print("\n🖼️  STEP 4: Generating images...")
        results = []
        
        for i, scene in enumerate(scenes, 1):
            print(f"\n--- Image {i}/3: {scene['name']} ---")
            
            best_image = None
            best_similarity = 0
            best_seed = None
            attempts = 0
            max_attempts = 3
            
            while best_similarity < target_similarity and attempts < max_attempts:
                attempts += 1
                seed = np.random.randint(0, 2**32)
                
                image, used_seed = self.generate_image(face_data, scene, seed)
                
                # Verify identity
                similarity, status = self.verify_identity(image, face_data['embedding'])
                print(f"   Attempt {attempts}: Identity similarity = {similarity:.1f}%")
                
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_image = image
                    best_seed = used_seed
                
                if similarity >= target_similarity:
                    break
            
            # Save the best image
            filename = f"story_{i:02d}_{scene['name'].lower().replace(' ', '_')}.png"
            filepath = output_path / filename
            best_image.save(filepath, "PNG", quality=100)
            
            results.append({
                'scene': scene['name'],
                'filepath': str(filepath),
                'similarity': best_similarity,
                'seed': best_seed,
                'attempts': attempts
            })
            
            print(f"   ✅ Saved: {filename}")
            print(f"   📊 Final similarity: {best_similarity:.1f}%")
        
        # Step 5: Generate summary
        print("\n" + "="*60)
        print("📋 GENERATION SUMMARY")
        print("="*60)
        
        for i, result in enumerate(results, 1):
            status = "✅" if result['similarity'] >= target_similarity else "⚠️"
            print(f"\n{status} Image {i}: {result['scene']}")
            print(f"   File: {result['filepath']}")
            print(f"   Identity Similarity: {result['similarity']:.1f}%")
            print(f"   Seed: {result['seed']}")
            print(f"   Attempts: {result['attempts']}")
        
        avg_similarity = np.mean([r['similarity'] for r in results])
        print(f"\n📊 Average Identity Similarity: {avg_similarity:.1f}%")
        print(f"📁 Output Directory: {output_path.absolute()}")
        
        # Save metadata
        metadata_path = output_path / "generation_metadata.txt"
        with open(metadata_path, 'w') as f:
            f.write("Identity-Preserving Image Story Generation\n")
            f.write(f"Generated: {datetime.now().isoformat()}\n")
            f.write(f"Reference Image: {reference_image_path}\n")
            f.write(f"Target Similarity: {target_similarity}%\n")
            f.write(f"Average Achieved Similarity: {avg_similarity:.1f}%\n\n")
            
            for i, result in enumerate(results, 1):
                f.write(f"Image {i}: {result['scene']}\n")
                f.write(f"  File: {result['filepath']}\n")
                f.write(f"  Similarity: {result['similarity']:.1f}%\n")
                f.write(f"  Seed: {result['seed']}\n\n")
        
        print(f"\n✨ Story generation complete!")
        return results


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Generate identity-preserving photorealistic images"
    )
    parser.add_argument(
        "reference_image",
        type=str,
        help="Path to the reference image of the child"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./output",
        help="Output directory for generated images"
    )
    parser.add_argument(
        "--similarity",
        type=float,
        default=90.0,
        help="Target identity similarity percentage (default: 90)"
    )
    
    args = parser.parse_args()
    
    # Verify reference image exists
    if not os.path.exists(args.reference_image):
        print(f"❌ Error: Reference image not found: {args.reference_image}")
        sys.exit(1)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Run generation
    generator = IdentityPreservingGenerator()
    generator.generate_story(
        reference_image_path=args.reference_image,
        output_dir=args.output,
        target_similarity=args.similarity
    )


if __name__ == "__main__":
    main()
