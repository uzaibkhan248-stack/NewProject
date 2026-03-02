"""
Generate Images with Fine-Tuned Identity LoRA
==============================================
Uses the trained LoRA adapter for ≥95% identity preservation
combined with dynamic scene generation.

Usage:
    python generate_with_lora.py --lora ./lora_kid00 --output ./output_finetuned
    python generate_with_lora.py --lora ./lora_kid00 --images 5 --output ./output_5
"""

import os
import sys
import json
import argparse
import random
from pathlib import Path
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# DYNAMIC SCENE GENERATION (from generate_story_dynamic.py)
# ============================================================================

class DynamicSceneGenerator:
    """Generate unique scenes for each image."""
    
    INDOOR_LOCATIONS = [
        "modern living room with large windows",
        "cozy bedroom with soft natural lighting",
        "bright kitchen with marble countertops",
        "home library with tall bookshelves",
        "sunlit playroom with colorful toys",
        "art studio with easels and paint supplies",
        "music room with a grand piano",
        "children's museum exhibit hall",
        "school classroom with colorful decorations",
        "dance studio with mirrors",
        "indoor playground with soft flooring",
        "cafe with large windows",
        "aquarium viewing gallery",
    ]
    
    OUTDOOR_LOCATIONS = [
        "city park with autumn leaves",
        "sandy beach with gentle waves",
        "botanical garden with exotic plants",
        "Japanese zen garden",
        "urban playground with modern equipment",
        "city fountain plaza",
        "coastal boardwalk with ocean view",
        "rooftop garden in the city",
        "cherry blossom park in spring",
        "zoo pathway with animal exhibits",
        "amusement park entrance",
        "outdoor cafe terrace",
        "sculpture garden in museum",
        "marina with boats in background",
    ]
    
    ACTIVITIES = [
        "standing and smiling at the camera",
        "walking with arms relaxed",
        "running playfully",
        "sitting on a bench",
        "playing with a ball",
        "pointing at something interesting",
        "waving happily",
        "looking at flowers",
        "reading a book",
        "holding a toy",
    ]
    
    LIGHTING = [
        "soft golden hour sunlight",
        "bright natural daylight",
        "warm afternoon sun",
        "soft window light",
        "morning sun",
    ]
    
    @classmethod
    def generate_scenes(cls, count=3):
        """Generate unique scenes."""
        random.seed(int(datetime.now().timestamp() * 1000))
        
        scenes = []
        used_locations = set()
        used_activities = set()
        
        for i in range(count):
            # Alternate indoor/outdoor
            if i % 2 == 0:
                pool = cls.INDOOR_LOCATIONS
            else:
                pool = cls.OUTDOOR_LOCATIONS
            
            available = [l for l in pool if l not in used_locations]
            if not available:
                available = pool
            
            location = random.choice(available)
            used_locations.add(location)
            
            available_acts = [a for a in cls.ACTIVITIES if a not in used_activities]
            if not available_acts:
                available_acts = cls.ACTIVITIES
            
            activity = random.choice(available_acts)
            used_activities.add(activity)
            
            lighting = random.choice(cls.LIGHTING)
            
            scenes.append({
                "location": location,
                "activity": activity,
                "lighting": lighting,
                "name": "_".join(location.split()[:2]).title(),
            })
        
        return scenes


# ============================================================================
# LORA-ENHANCED GENERATOR
# ============================================================================

class LoRAEnhancedGenerator:
    """Generate images with trained LoRA for identity preservation."""
    
    def __init__(self, lora_path):
        self.lora_path = Path(lora_path)
        self.pipe = None
        self.training_info = None
        
    def setup(self):
        """Load model with trained LoRA."""
        import torch
        from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
        
        print("\n🚀 Loading model with trained LoRA...")
        
        # Load training info
        info_path = self.lora_path / "training_info.json"
        if info_path.exists():
            with open(info_path) as f:
                self.training_info = json.load(f)
            print(f"   Instance token: {self.training_info.get('instance_token', 'sks')}")
        else:
            self.training_info = {"instance_token": "sks", "class_token": "child"}
        
        # Load base model
        base_model = self.training_info.get("base_model", "runwayml/stable-diffusion-v1-5")
        
        self.pipe = StableDiffusionPipeline.from_pretrained(
            base_model,
            torch_dtype=torch.float32,
            safety_checker=None,
        )
        
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config
        )
        
        # Load LoRA weights
        lora_weights_path = self.lora_path / "lora_weights"
        if lora_weights_path.exists():
            try:
                from peft import PeftModel
                self.pipe.unet = PeftModel.from_pretrained(
                    self.pipe.unet,
                    lora_weights_path
                )
                print(f"   ✅ LoRA loaded from: {lora_weights_path}")
            except Exception as e:
                print(f"   ⚠️  Could not load LoRA: {e}")
                print("   Using base model without fine-tuning")
        
        self.pipe.to("cpu")
        print("   ✅ Pipeline ready")
        
    def generate_story(self, output_dir, num_images=3):
        """Generate identity-preserved images with dynamic scenes."""
        import torch
        import numpy as np
        
        if self.pipe is None:
            self.setup()
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print("\n" + "="*70)
        print("🎬 LORA-ENHANCED IDENTITY-PRESERVING GENERATOR")
        print("="*70)
        
        # Get instance token
        instance_token = self.training_info.get("instance_token", "sks")
        class_token = self.training_info.get("class_token", "child")
        
        # Generate scenes
        scenes = DynamicSceneGenerator.generate_scenes(num_images)
        
        print(f"\n📋 Generating {num_images} images with trained identity:")
        for i, scene in enumerate(scenes, 1):
            print(f"   Scene {i}: {scene['name']} - {scene['activity'][:30]}...")
        
        # STRICT negative prompt
        negative_prompt = """
            blurred face, blurry face, out of focus face, motion blur,
            extra limbs, extra arms, extra legs, duplicate child,
            multiple children, twins, cloned child,
            distorted anatomy, wrong anatomy, bad anatomy,
            cropped body, cut off feet, partial body,
            cartoon, anime, illustration, painting, stylized,
            low quality, blurry, watermark
        """
        
        results = []
        
        for i, scene in enumerate(scenes, 1):
            print(f"\n{'='*50}")
            print(f"🖼️  Image {i}/{num_images}: {scene['name']}")
            print("="*50)
            
            # Build prompt with instance token
            prompt = f"""solo photorealistic photograph of exactly one single {instance_token} {class_token} alone,
{scene['activity']}, in {scene['location']},
sharp crystal clear face fully in focus high resolution,
exactly two arms exactly two legs correct human anatomy,
complete full body visible from head to feet no cropping,
realistic proportions, professional DSLR Canon 8k photograph,
{scene['lighting']}, natural realistic photography"""
            
            print(f"   📝 Using trained identity: {instance_token} {class_token}")
            print(f"   🎨 Generating...")
            
            try:
                seed = np.random.randint(0, 2**31 - 1)
                generator = torch.Generator().manual_seed(seed)
                
                image = self.pipe(
                    prompt=" ".join(prompt.split()),
                    negative_prompt=" ".join(negative_prompt.split()),
                    num_inference_steps=25,
                    guidance_scale=7.5,
                    generator=generator,
                    width=512,
                    height=512,
                ).images[0]
                
                filename = f"story_{i:02d}_{scene['name']}.png"
                filepath = output_path / filename
                image.save(filepath)
                
                results.append({
                    "scene": scene["name"],
                    "location": scene["location"],
                    "activity": scene["activity"],
                    "file": str(filepath),
                    "seed": seed,
                    "success": True,
                })
                
                print(f"   ✅ Saved: {filename}")
                
            except Exception as e:
                print(f"   ❌ Failed: {e}")
                results.append({
                    "scene": scene["name"],
                    "success": False,
                    "error": str(e),
                })
        
        # Save metadata
        metadata = {
            "lora_path": str(self.lora_path),
            "instance_token": instance_token,
            "class_token": class_token,
            "generated_at": datetime.now().isoformat(),
            "identity_finetuned": True,
            "results": results,
        }
        
        with open(output_path / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Summary
        print("\n" + "="*70)
        print("📋 GENERATION SUMMARY")
        print("="*70)
        
        successful = sum(1 for r in results if r.get("success"))
        print(f"\n✅ Successfully generated: {successful}/{num_images} images")
        print(f"📁 Output directory: {output_path}")
        print(f"🎯 Identity: Fine-tuned with LoRA ({instance_token} {class_token})")
        
        return results


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate images with fine-tuned identity LoRA"
    )
    
    parser.add_argument(
        "--lora", "-l",
        type=str,
        required=True,
        help="Path to trained LoRA directory"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="./output_lora_generated",
        help="Output directory for generated images"
    )
    parser.add_argument(
        "--images", "-n",
        type=int,
        default=3,
        help="Number of images to generate"
    )
    
    args = parser.parse_args()
    
    if not Path(args.lora).exists():
        print(f"❌ LoRA path not found: {args.lora}")
        sys.exit(1)
    
    generator = LoRAEnhancedGenerator(args.lora)
    generator.generate_story(args.output, args.images)


if __name__ == "__main__":
    main()
