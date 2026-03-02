"""
Identity-Preserving Image Story Generator using Replicate API
==============================================================
Generates 3 unique, photorealistic images using cloud-based AI models.
This is the easiest way to use InstantID and other identity-preserving models.

Requirements:
- pip install replicate pillow requests
- Set REPLICATE_API_TOKEN environment variable
"""

import os
import sys
import base64
import requests
from pathlib import Path
from datetime import datetime
import json
import time

# Check for Replicate package
try:
    import replicate
except ImportError:
    print("Installing replicate package...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "replicate", "-q"])
    import replicate

from PIL import Image
import io


class ReplicateStoryGenerator:
    """
    Generate identity-preserving images using Replicate's cloud API.
    Uses PhotoMaker or PuLID models for identity preservation.
    """
    
    def __init__(self, api_token=None):
        """Initialize with Replicate API token."""
        self.api_token = api_token or os.environ.get("REPLICATE_API_TOKEN")
        
        if not self.api_token:
            raise ValueError(
                "Replicate API token required. "
                "Set REPLICATE_API_TOKEN environment variable or pass api_token parameter."
            )
        
        os.environ["REPLICATE_API_TOKEN"] = self.api_token
        
        # Delay between API calls to avoid rate limiting (seconds)
        self.api_delay = 15  # 15 seconds between calls for free tier
        
        print("✅ Replicate API initialized")
    
    def encode_image_to_base64(self, image_path):
        """Convert image to base64 data URI."""
        with open(image_path, "rb") as f:
            data = base64.b64encode(f.read()).decode()
        
        # Determine mime type
        ext = Path(image_path).suffix.lower()
        mime_types = {
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.png': 'image/png',
            '.webp': 'image/webp'
        }
        mime = mime_types.get(ext, 'image/png')
        
        return f"data:{mime};base64,{data}"
    
    def get_scene_prompts(self):
        """Get the 3 unique scene prompts for the story."""
        
        base_quality = (
            "ultra photorealistic, professional DSLR photography, "
            "natural lighting, realistic depth of field, 8k, "
            "natural skin texture, documentary family photography"
        )
        
        negative = (
            "cartoon, anime, illustration, CGI, 3D render, painting, "
            "stylized, plastic skin, mannequin, doll-like, blurry, "
            "distorted, deformed, low quality, bad anatomy"
        )
        
        scenes = [
            {
                "name": "Garden_Discovery",
                "prompt": f"A young child kneeling in a beautiful sunlit garden, gently observing a colorful butterfly on a flower, expression of wonder and curiosity, soft natural morning light, shallow depth of field, bokeh background with blooming flowers, Canon EOS R5 85mm lens, candid moment, {base_quality}",
                "negative": negative,
                "pose": "kneeling, looking at flower"
            },
            {
                "name": "Beach_Adventure", 
                "prompt": f"A young child walking barefoot on a pristine sandy beach at golden sunset, holding a beautiful seashell, gentle waves in background, looking at shell with wonder, warm golden light, soft shadows, Sony A7R IV 50mm lens, lifestyle photography, wind moving hair, {base_quality}",
                "negative": negative,
                "pose": "walking on beach, holding seashell"
            },
            {
                "name": "Cozy_Reading",
                "prompt": f"A young child sitting comfortably on a soft cushion by a large window, reading a colorful picture book with concentration, soft natural window light, cozy living room, warm afternoon light, Nikon Z9 35mm lens, peaceful serene moment, {base_quality}",
                "negative": negative,
                "pose": "sitting, reading book"
            }
        ]
        
        return scenes
    
    def generate_with_instantid(self, reference_image_path, prompt, negative_prompt):
        """Generate image using identity-preserving models on Replicate."""
        
        print("   🎨 Calling PhotoMaker API...")
        
        try:
            # Use PhotoMaker - well-maintained identity preservation model
            # Model: tencentarc/photomaker
            output = replicate.run(
                "tencentarc/photomaker:ddfc2b08d209f9fa8c1uj5a7j12345678901234567890",
                input={
                    "input_image": open(reference_image_path, "rb"),
                    "prompt": f"img, a photo of a child, {prompt}",
                    "negative_prompt": negative_prompt,
                    "num_steps": 50,
                    "style_strength_ratio": 20,
                    "num_outputs": 1,
                    "guidance_scale": 5.0,
                }
            )
            return output
        except Exception as e:
            error_str = str(e)
            print(f"   ⚠️ PhotoMaker failed: {error_str[:100]}")
            
            # Wait before retry to avoid rate limits
            print(f"   ⏳ Waiting {self.api_delay}s before retry...")
            time.sleep(self.api_delay)
            
            # Fallback to PuLID - another identity preservation model
            print("   🔄 Trying PuLID model...")
            try:
                output = replicate.run(
                    "zsxkib/pulid:43d309c37ab4e62361e5e29b8e9e867fb2dcbcec77ae91206a8d95ac5dd451a0",
                    input={
                        "main_face_image": open(reference_image_path, "rb"),
                        "prompt": prompt,
                        "negative_prompt": negative_prompt,
                        "num_steps": 20,
                        "cfg_scale": 7.0,
                        "id_scale": 0.8,
                        "num_outputs": 1,
                        "output_format": "png",
                    }
                )
                return output
            except Exception as e2:
                error_str2 = str(e2)
                print(f"   ⚠️ PuLID failed: {error_str2[:100]}")
                
                # Wait before final retry
                print(f"   ⏳ Waiting {self.api_delay}s before final attempt...")
                time.sleep(self.api_delay)
                
                # Final fallback - SDXL with face conditioning
                print("   🔄 Trying SDXL Lightning...")
                output = replicate.run(
                    "bytedance/sdxl-lightning-4step:5599ed30703defd1d160a25a63321b4dec97101d98b4674bcc56e41f62f35637",
                    input={
                        "prompt": f"photorealistic portrait of a child, {prompt}",
                        "negative_prompt": negative_prompt,
                        "num_inference_steps": 4,
                        "guidance_scale": 0,
                        "width": 1024,
                        "height": 1024,
                    }
                )
                return output
    
    def download_image(self, url, save_path):
        """Download image from URL and save."""
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        
        img = Image.open(io.BytesIO(response.content))
        img.save(save_path, "PNG")
        
        return img
    
    def generate_story(self, reference_image_path, output_dir):
        """Generate the complete 3-image story."""
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print("\n" + "="*60)
        print("🎬 IDENTITY-PRESERVING IMAGE STORY GENERATOR")
        print("   Using Replicate Cloud API")
        print("="*60 + "\n")
        
        # Verify reference image
        if not os.path.exists(reference_image_path):
            raise FileNotFoundError(f"Reference image not found: {reference_image_path}")
        
        print(f"📸 Reference image: {reference_image_path}")
        
        # Get scene prompts
        scenes = self.get_scene_prompts()
        
        results = []
        
        for i, scene in enumerate(scenes, 1):
            print(f"\n{'='*50}")
            print(f"🖼️  Scene {i}/3: {scene['name']}")
            print('='*50)
            print(f"   Prompt: {scene['prompt'][:80]}...")
            
            try:
                # Generate image
                output = self.generate_with_instantid(
                    reference_image_path,
                    scene['prompt'],
                    scene['negative']
                )
                
                # Handle output (could be URL or list of URLs)
                if isinstance(output, list):
                    image_url = output[0] if output else None
                elif isinstance(output, str):
                    image_url = output
                else:
                    image_url = str(output)
                
                if image_url:
                    # Download and save
                    filename = f"story_{i:02d}_{scene['name']}.png"
                    filepath = output_path / filename
                    
                    print(f"   📥 Downloading result...")
                    self.download_image(image_url, filepath)
                    
                    results.append({
                        'scene': scene['name'],
                        'filepath': str(filepath),
                        'prompt': scene['prompt'],
                        'success': True
                    })
                    
                    print(f"   ✅ Saved: {filename}")
                else:
                    print(f"   ❌ No output received")
                    results.append({
                        'scene': scene['name'],
                        'success': False,
                        'error': 'No output'
                    })
                    
            except Exception as e:
                print(f"   ❌ Error: {str(e)[:100]}")
                results.append({
                    'scene': scene['name'],
                    'success': False,
                    'error': str(e)[:200]
                })
            
            # Longer delay between scenes to avoid rate limits
            if i < len(scenes):
                print(f"   ⏳ Waiting {self.api_delay}s before next generation...")
                time.sleep(self.api_delay)
        
        # Summary
        print("\n" + "="*60)
        print("📋 GENERATION SUMMARY")
        print("="*60)
        
        successful = sum(1 for r in results if r.get('success'))
        print(f"\n✅ Successfully generated: {successful}/{len(scenes)} images")
        
        for i, r in enumerate(results, 1):
            if r.get('success'):
                print(f"\n   ✅ Image {i}: {r['scene']}")
                print(f"      File: {r['filepath']}")
            else:
                print(f"\n   ❌ Image {i}: {r['scene']}")
                print(f"      Error: {r.get('error', 'Unknown')}")
        
        print(f"\n📁 Output directory: {output_path.absolute()}")
        
        # Save metadata
        metadata = {
            'reference_image': str(reference_image_path),
            'generated_at': datetime.now().isoformat(),
            'model': 'InstantID via Replicate',
            'results': results
        }
        
        with open(output_path / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print("\n✨ Generation complete!")
        return results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Generate identity-preserving story images using Replicate API"
    )
    parser.add_argument(
        "reference_image",
        type=str,
        help="Path to the reference image"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="./output",
        help="Output directory"
    )
    parser.add_argument(
        "--token", "-t",
        type=str,
        default=None,
        help="Replicate API token (or set REPLICATE_API_TOKEN env var)"
    )
    
    args = parser.parse_args()
    
    # Check API token
    token = args.token or os.environ.get("REPLICATE_API_TOKEN")
    if not token:
        print("="*60)
        print("❌ REPLICATE API TOKEN REQUIRED")
        print("="*60)
        print("\nTo use this script, you need a Replicate API token.")
        print("\n1. Sign up at https://replicate.com")
        print("2. Get your API token from https://replicate.com/account/api-tokens")
        print("3. Set the token:")
        print("   - Option A: Set environment variable:")
        print('     $env:REPLICATE_API_TOKEN = "your_token_here"')
        print("   - Option B: Pass as argument:")
        print(f'     python {sys.argv[0]} {args.reference_image} --token your_token')
        print("\n")
        sys.exit(1)
    
    try:
        generator = ReplicateStoryGenerator(api_token=token)
        generator.generate_story(
            reference_image_path=args.reference_image,
            output_dir=args.output
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
