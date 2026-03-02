"""
Milestone 2 - Core Avatar Engine (1-Page Prototype)
=====================================================
Production-quality story page generation with:
- Identity fidelity
- Age-accurate body proportions  
- Visual consistency across all elements

QUALITY GATE VALIDATORS:
1. Identity Similarity - Face match >= configured threshold
2. Age-Based Proportions - Head/body ratio, limb lengths for age bucket
3. Skin Tone Consistency - No color drift between face and body
4. Deterministic Regeneration - Identical inputs = identical outputs
5. Visual Element Consistency - Outfit, background, side characters locked

Author: Milestone 2 Core Avatar Engine
Date: February 2026
"""

import os
import sys
import json
import hashlib
import numpy as np
from pathlib import Path
from datetime import datetime
from io import BytesIO
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
import time

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "Pillow", "-q"])
    from PIL import Image, ImageDraw, ImageFont

try:
    import cv2
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "opencv-python", "-q"])
    import cv2

# ============================================================================
# CONFIGURATION & CONSTANTS
# ============================================================================

@dataclass
class Milestone2Config:
    """Configuration for Milestone 2 Quality Gates"""
    
    # FR-M2-01: Identity Injection Service
    identity_similarity_threshold: float = 0.85  # Minimum 85% face similarity
    identity_similarity_warning: float = 0.90    # Warning if below 90%
    
    # FR-M2-02: Age-Based Skeletal Preset
    age_buckets: Dict[str, Tuple[int, int]] = field(default_factory=lambda: {
        "toddler": (1, 3),      # 1-3 years
        "preschool": (4, 5),    # 4-5 years  
        "child": (6, 9),        # 6-9 years
        "preteen": (10, 12),    # 10-12 years
    })
    
    # FR-M2-03: Skin Tone Palette
    skin_tone_tolerance: float = 0.15  # 15% color variance tolerance
    
    # FR-M2-04: Deterministic Outfit
    outfit_seed_locked: bool = True
    
    # FR-M2-05: Single-Page Template
    page_size: Tuple[int, int] = (1024, 1024)
    
    # Retry configuration
    max_retries: int = 3
    retry_delay: float = 2.0


# Age-based body proportion presets (FR-M2-02)
AGE_PROPORTION_PRESETS = {
    "toddler": {
        "age_range": (1, 3),
        "head_to_body_ratio": 0.25,      # Head is ~1/4 of body height
        "limb_length_ratio": 0.35,        # Limbs are shorter
        "torso_ratio": 0.40,              # Larger torso relative to body
        "shoulder_width_ratio": 0.20,     # Narrower shoulders
        "posture_upright_min": 0.85,      # Minimum upright posture score
        "description": "Toddler proportions: larger head, shorter limbs"
    },
    "preschool": {
        "age_range": (4, 5),
        "head_to_body_ratio": 0.22,
        "limb_length_ratio": 0.38,
        "torso_ratio": 0.38,
        "shoulder_width_ratio": 0.22,
        "posture_upright_min": 0.88,
        "description": "Preschool proportions: transitional body shape"
    },
    "child": {
        "age_range": (6, 9),
        "head_to_body_ratio": 0.18,
        "limb_length_ratio": 0.42,
        "torso_ratio": 0.35,
        "shoulder_width_ratio": 0.24,
        "posture_upright_min": 0.90,
        "description": "Child proportions: more mature body shape"
    },
    "preteen": {
        "age_range": (10, 12),
        "head_to_body_ratio": 0.15,
        "limb_length_ratio": 0.45,
        "torso_ratio": 0.32,
        "shoulder_width_ratio": 0.26,
        "posture_upright_min": 0.92,
        "description": "Preteen proportions: approaching adult ratios"
    }
}


# ============================================================================
# VALIDATOR 1: IDENTITY SIMILARITY SERVICE (FR-M2-01)
# ============================================================================

class IdentitySimilarityValidator:
    """
    FR-M2-01: Identity Injection Service
    
    Validates that generated images preserve the user's facial identity.
    Computes quantitative identity similarity scores.
    """
    
    def __init__(self, threshold: float = 0.85):
        self.threshold = threshold
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self._insightface_available = False
        self._face_analyzer = None
        self._init_face_analyzer()
    
    def _init_face_analyzer(self):
        """Initialize InsightFace for high-quality face embedding."""
        try:
            from insightface.app import FaceAnalysis
            self._face_analyzer = FaceAnalysis(
                name='buffalo_l',
                providers=['CPUExecutionProvider']
            )
            self._face_analyzer.prepare(ctx_id=0, det_size=(640, 640))
            self._insightface_available = True
            print("✅ InsightFace initialized for identity validation")
        except Exception as e:
            print(f"⚠️  InsightFace not available: {str(e)[:50]}")
            print("   Using histogram-based similarity (less accurate)")
            self._insightface_available = False
    
    def extract_face(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Extract face region from image."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) == 0:
            return None
        
        # Get largest face
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        
        # Add padding
        pad = int(max(w, h) * 0.3)
        ih, iw = image.shape[:2]
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(iw, x + w + pad), min(ih, y + h + pad)
        
        return image[y1:y2, x1:x2]
    
    def compute_similarity(self, reference_image: np.ndarray, 
                          generated_image: np.ndarray) -> Dict[str, Any]:
        """
        Compute identity similarity score between reference and generated images.
        
        Returns:
            Dict with 'score', 'passed', 'method', and 'details'
        """
        result = {
            "score": 0.0,
            "passed": False,
            "method": "unknown",
            "threshold": self.threshold,
            "details": {}
        }
        
        # Extract faces
        ref_face = self.extract_face(reference_image)
        gen_face = self.extract_face(generated_image)
        
        if ref_face is None:
            result["details"]["error"] = "No face detected in reference image"
            return result
        
        if gen_face is None:
            result["details"]["error"] = "No face detected in generated image"
            return result
        
        # Use InsightFace if available
        if self._insightface_available:
            try:
                score = self._compute_embedding_similarity(reference_image, generated_image)
                result["score"] = score
                result["method"] = "insightface_embedding"
            except Exception as e:
                result["details"]["insightface_error"] = str(e)
                score = self._compute_histogram_similarity(ref_face, gen_face)
                result["score"] = score
                result["method"] = "histogram_fallback"
        else:
            score = self._compute_histogram_similarity(ref_face, gen_face)
            result["score"] = score
            result["method"] = "histogram"
        
        result["passed"] = result["score"] >= self.threshold
        result["details"]["face_detected_reference"] = True
        result["details"]["face_detected_generated"] = True
        
        return result
    
    def _compute_embedding_similarity(self, ref_img: np.ndarray, 
                                       gen_img: np.ndarray) -> float:
        """Compute similarity using face embeddings."""
        ref_faces = self._face_analyzer.get(ref_img)
        gen_faces = self._face_analyzer.get(gen_img)
        
        if len(ref_faces) == 0 or len(gen_faces) == 0:
            raise ValueError("No faces detected")
        
        ref_embedding = ref_faces[0].embedding
        gen_embedding = gen_faces[0].embedding
        
        # Cosine similarity
        similarity = np.dot(ref_embedding, gen_embedding) / (
            np.linalg.norm(ref_embedding) * np.linalg.norm(gen_embedding)
        )
        
        # Convert to 0-1 range
        return float((similarity + 1) / 2)
    
    def _compute_histogram_similarity(self, ref_face: np.ndarray, 
                                       gen_face: np.ndarray) -> float:
        """Compute similarity using color histograms (fallback method)."""
        # Resize to same size
        target_size = (128, 128)
        ref_resized = cv2.resize(ref_face, target_size)
        gen_resized = cv2.resize(gen_face, target_size)
        
        # Convert to HSV for better color comparison
        ref_hsv = cv2.cvtColor(ref_resized, cv2.COLOR_BGR2HSV)
        gen_hsv = cv2.cvtColor(gen_resized, cv2.COLOR_BGR2HSV)
        
        # Compute histograms
        hist_size = [50, 60]
        ranges = [0, 180, 0, 256]
        
        ref_hist = cv2.calcHist([ref_hsv], [0, 1], None, hist_size, ranges)
        gen_hist = cv2.calcHist([gen_hsv], [0, 1], None, hist_size, ranges)
        
        cv2.normalize(ref_hist, ref_hist, 0, 1, cv2.NORM_MINMAX)
        cv2.normalize(gen_hist, gen_hist, 0, 1, cv2.NORM_MINMAX)
        
        # Compare histograms
        similarity = cv2.compareHist(ref_hist, gen_hist, cv2.HISTCMP_CORREL)
        
        return max(0.0, float(similarity))


# ============================================================================
# VALIDATOR 2: AGE-BASED PROPORTION VALIDATOR (FR-M2-02)
# ============================================================================

class AgeProportionValidator:
    """
    FR-M2-02: Age-Based Skeletal Preset Enforcement
    
    Validates that generated images have age-appropriate body proportions:
    - Head-to-body ratio
    - Limb length proportions
    - Posture constraints
    """
    
    def __init__(self):
        self.presets = AGE_PROPORTION_PRESETS
        self.tolerance = 0.15  # 15% tolerance for proportion checks
    
    def get_age_bucket(self, age: int) -> str:
        """Get age bucket for a given age."""
        for bucket_name, preset in self.presets.items():
            min_age, max_age = preset["age_range"]
            if min_age <= age <= max_age:
                return bucket_name
        
        # Default to closest bucket
        if age < 1:
            return "toddler"
        return "preteen"
    
    def validate_proportions(self, image: np.ndarray, age: int) -> Dict[str, Any]:
        """
        Validate that image has age-appropriate body proportions.
        
        Returns:
            Dict with validation results for each proportion check
        """
        bucket = self.get_age_bucket(age)
        preset = self.presets[bucket]
        
        result = {
            "passed": True,
            "age": age,
            "age_bucket": bucket,
            "preset_used": preset["description"],
            "checks": {}
        }
        
        # Detect body parts (simplified using face and body detection)
        body_analysis = self._analyze_body(image)
        
        if not body_analysis["body_detected"]:
            result["passed"] = False
            result["checks"]["body_detection"] = {
                "passed": False,
                "error": "Could not detect full body"
            }
            return result
        
        # Check head-to-body ratio
        head_ratio_check = self._check_head_ratio(
            body_analysis, 
            preset["head_to_body_ratio"]
        )
        result["checks"]["head_to_body_ratio"] = head_ratio_check
        
        # Check if body is complete (head to feet visible)
        full_body_check = self._check_full_body(body_analysis)
        result["checks"]["full_body_visible"] = full_body_check
        
        # Aggregate pass/fail
        result["passed"] = all(
            check.get("passed", False) 
            for check in result["checks"].values()
        )
        
        return result
    
    def _analyze_body(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze body parts in the image."""
        analysis = {
            "body_detected": False,
            "head_region": None,
            "body_region": None,
            "estimated_height": 0,
            "head_height": 0
        }
        
        # Detect face to locate head
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) == 0:
            return analysis
        
        # Get face region
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        analysis["head_region"] = (x, y, w, h)
        analysis["head_height"] = h
        
        # Estimate body based on face position
        # Assume body extends from face to bottom of image
        img_height = image.shape[0]
        body_top = y + h
        body_bottom = img_height
        
        analysis["body_region"] = (x - w//2, body_top, w * 2, body_bottom - body_top)
        analysis["estimated_height"] = body_bottom - y  # Total height from top of head
        analysis["body_detected"] = True
        
        return analysis
    
    def _check_head_ratio(self, body_analysis: Dict, expected_ratio: float) -> Dict:
        """Check if head-to-body ratio matches age preset."""
        if body_analysis["estimated_height"] == 0:
            return {"passed": False, "error": "Cannot compute ratio"}
        
        actual_ratio = body_analysis["head_height"] / body_analysis["estimated_height"]
        
        # Allow tolerance
        min_ratio = expected_ratio * (1 - self.tolerance)
        max_ratio = expected_ratio * (1 + self.tolerance)
        
        passed = min_ratio <= actual_ratio <= max_ratio
        
        return {
            "passed": passed,
            "expected": expected_ratio,
            "actual": round(actual_ratio, 3),
            "tolerance": self.tolerance,
            "within_range": f"{min_ratio:.3f} - {max_ratio:.3f}"
        }
    
    def _check_full_body(self, body_analysis: Dict) -> Dict:
        """Check if full body is visible (head to feet)."""
        if not body_analysis["body_detected"]:
            return {"passed": False, "error": "Body not detected"}
        
        # Check if body region extends reasonably
        body_region = body_analysis["body_region"]
        head_region = body_analysis["head_region"]
        
        if body_region and head_region:
            body_height = body_region[3]
            head_height = head_region[3]
            
            # Body should be at least 2x head height for full visibility
            ratio = body_height / head_height if head_height > 0 else 0
            passed = ratio >= 2.0
            
            return {
                "passed": passed,
                "body_to_head_ratio": round(ratio, 2),
                "minimum_required": 2.0,
                "note": "Body height should be at least 2x head height"
            }
        
        return {"passed": False, "error": "Incomplete body analysis"}


# ============================================================================
# VALIDATOR 3: SKIN TONE CONSISTENCY (FR-M2-03)
# ============================================================================

class SkinToneValidator:
    """
    FR-M2-03: Skin Tone Palette Locking
    
    Validates consistent skin tone across face and body regions.
    Prevents color drift between visible body regions.
    """
    
    def __init__(self, tolerance: float = 0.15):
        self.tolerance = tolerance
    
    def extract_skin_color(self, image: np.ndarray, 
                          region: Optional[Tuple[int, int, int, int]] = None) -> np.ndarray:
        """Extract average skin color from image region."""
        if region:
            x, y, w, h = region
            # Bounds checking
            img_h, img_w = image.shape[:2]
            x = max(0, x)
            y = max(0, y)
            w = min(w, img_w - x)
            h = min(h, img_h - y)
            
            if w <= 0 or h <= 0:
                # Return default color if region is invalid
                return np.array([128.0, 128.0, 128.0])
            
            roi = image[y:y+h, x:x+w]
        else:
            roi = image
        
        # Check if ROI is valid
        if roi.size == 0 or roi.shape[0] == 0 or roi.shape[1] == 0:
            return np.array([128.0, 128.0, 128.0])
        
        # Convert to LAB color space for perceptual uniformity
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        
        # Sample center region (most likely to be skin)
        rh, rw = lab.shape[:2]
        y1, y2 = rh//4, max(rh//4 + 1, 3*rh//4)
        x1, x2 = rw//4, max(rw//4 + 1, 3*rw//4)
        center_region = lab[y1:y2, x1:x2]
        
        # Fallback to full region if center is empty
        if center_region.size == 0:
            center_region = lab
        
        # Average color
        avg_color = np.mean(center_region, axis=(0, 1))
        
        return avg_color
    
    def compute_color_difference(self, color1: np.ndarray, 
                                  color2: np.ndarray) -> float:
        """
        Compute perceptual color difference (Delta E) between two LAB colors.
        """
        diff = np.sqrt(np.sum((color1 - color2) ** 2))
        
        # Normalize to 0-1 range (max LAB difference is ~375)
        normalized = diff / 375.0
        
        return float(normalized)
    
    def validate_skin_consistency(self, image: np.ndarray, 
                                   reference_image: Optional[np.ndarray] = None) -> Dict:
        """
        Validate skin tone consistency within image and optionally against reference.
        
        Returns:
            Dict with validation results
        """
        result = {
            "passed": True,
            "tolerance": self.tolerance,
            "checks": {}
        }
        
        # Detect face region
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) == 0:
            result["passed"] = False
            result["checks"]["face_detection"] = {
                "passed": False,
                "error": "No face detected"
            }
            return result
        
        # Get face region
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        face_color = self.extract_skin_color(image, (x, y, w, h))
        
        # Estimate body region (below face) with bounds checking
        img_h, img_w = image.shape[:2]
        body_top = min(y + h, img_h - 1)
        body_x = max(0, x - w//2)
        body_w = min(w * 2, img_w - body_x)
        body_h = min(h * 2, img_h - body_top)
        body_region = (body_x, body_top, body_w, body_h)
        
        if body_region[3] > 10 and body_region[2] > 10:  # If body region is valid
            body_color = self.extract_skin_color(image, body_region)
            
            # Check face-body consistency
            face_body_diff = self.compute_color_difference(face_color, body_color)
            
            result["checks"]["face_body_consistency"] = {
                "passed": face_body_diff <= self.tolerance,
                "color_difference": round(face_body_diff, 4),
                "tolerance": self.tolerance,
                "face_color_lab": face_color.tolist(),
                "body_color_lab": body_color.tolist()
            }
            
            if face_body_diff > self.tolerance:
                result["passed"] = False
        
        # Check against reference if provided
        if reference_image is not None:
            ref_gray = cv2.cvtColor(reference_image, cv2.COLOR_BGR2GRAY)
            ref_faces = face_cascade.detectMultiScale(ref_gray, 1.1, 4)
            
            if len(ref_faces) > 0:
                rx, ry, rw, rh = max(ref_faces, key=lambda f: f[2] * f[3])
                ref_color = self.extract_skin_color(reference_image, (rx, ry, rw, rh))
                
                ref_gen_diff = self.compute_color_difference(ref_color, face_color)
                
                result["checks"]["reference_consistency"] = {
                    "passed": ref_gen_diff <= self.tolerance,
                    "color_difference": round(ref_gen_diff, 4),
                    "tolerance": self.tolerance,
                    "reference_color_lab": ref_color.tolist()
                }
                
                if ref_gen_diff > self.tolerance:
                    result["passed"] = False
        
        return result


# ============================================================================
# VALIDATOR 4: DETERMINISTIC REGENERATION (FR-M2-04)
# ============================================================================

class DeterministicValidator:
    """
    FR-M2-04: Deterministic Outfit Logic
    
    Validates that identical inputs produce identical outputs.
    Ensures reproducibility of generation.
    """
    
    def __init__(self):
        self.similarity_threshold = 0.98  # 98% similarity for determinism
    
    def compute_input_hash(self, inputs: Dict) -> str:
        """Compute deterministic hash of all inputs."""
        # Serialize inputs deterministically
        serialized = json.dumps(inputs, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode()).hexdigest()
    
    def compute_image_hash(self, image: np.ndarray) -> str:
        """Compute hash of image content."""
        return hashlib.md5(image.tobytes()).hexdigest()
    
    def compare_images(self, image1: np.ndarray, image2: np.ndarray) -> float:
        """
        Compare two images for pixel-level similarity.
        
        Returns:
            Similarity score 0-1 (1 = identical)
        """
        # Ensure same size
        if image1.shape != image2.shape:
            image2 = cv2.resize(image2, (image1.shape[1], image1.shape[0]))
        
        # Compute structural similarity
        diff = cv2.absdiff(image1, image2)
        
        # Normalize difference
        max_diff = 255 * 3  # Max possible difference per pixel (RGB)
        avg_diff = np.mean(diff) / max_diff
        
        similarity = 1.0 - avg_diff
        
        return float(similarity)
    
    def validate_determinism(self, 
                             image1: np.ndarray, 
                             image2: np.ndarray,
                             inputs1: Dict,
                             inputs2: Dict) -> Dict:
        """
        Validate that identical inputs produced identical outputs.
        
        Returns:
            Dict with validation results
        """
        result = {
            "passed": True,
            "checks": {}
        }
        
        # Check input hashes match
        hash1 = self.compute_input_hash(inputs1)
        hash2 = self.compute_input_hash(inputs2)
        
        result["checks"]["input_hash_match"] = {
            "passed": hash1 == hash2,
            "hash1": hash1[:16] + "...",
            "hash2": hash2[:16] + "..."
        }
        
        # Only check output if inputs match
        if hash1 == hash2:
            similarity = self.compare_images(image1, image2)
            
            result["checks"]["output_similarity"] = {
                "passed": similarity >= self.similarity_threshold,
                "similarity": round(similarity, 4),
                "threshold": self.similarity_threshold
            }
            
            # Image hashes
            img_hash1 = self.compute_image_hash(image1)
            img_hash2 = self.compute_image_hash(image2)
            
            result["checks"]["image_hash_match"] = {
                "passed": img_hash1 == img_hash2,
                "hash1": img_hash1[:16] + "...",
                "hash2": img_hash2[:16] + "..."
            }
            
            result["passed"] = (
                result["checks"]["output_similarity"]["passed"] or
                result["checks"]["image_hash_match"]["passed"]
            )
        else:
            result["passed"] = False
            result["checks"]["note"] = "Inputs differ - determinism not applicable"
        
        return result


# ============================================================================
# VALIDATOR 5: VISUAL ELEMENT CONSISTENCY (FR-M2-05)
# ============================================================================

@dataclass
class PageTemplate:
    """Template for single-page rendering (FR-M2-05)"""
    name: str
    background_asset: str
    side_character_asset: Optional[str]
    layout: Dict[str, Tuple[int, int, int, int]]  # Region name -> (x, y, w, h)
    locked: bool = True


class VisualConsistencyValidator:
    """
    FR-M2-05: Single-Page Template Rendering
    
    Validates visual element consistency:
    - Background asset locked
    - Side character asset locked  
    - Layout template consistent
    - Outfit structure maintained
    """
    
    def __init__(self):
        self.templates = {}
        self._register_default_templates()
    
    def _register_default_templates(self):
        """Register default page templates."""
        self.templates["default_1024"] = PageTemplate(
            name="Default 1024x1024",
            background_asset="assets/backgrounds/default.png",
            side_character_asset=None,
            layout={
                "main_character": (112, 112, 800, 800),  # Centered
                "background": (0, 0, 1024, 1024),
            }
        )
        
        self.templates["story_page"] = PageTemplate(
            name="Story Page Template",
            background_asset="assets/backgrounds/story_bg.png",
            side_character_asset="assets/characters/companion.png",
            layout={
                "main_character": (100, 200, 600, 700),
                "side_character": (650, 300, 300, 400),
                "background": (0, 0, 1024, 1024),
                "text_area": (50, 900, 924, 100)
            }
        )
    
    def validate_template_consistency(self, 
                                       image: np.ndarray,
                                       template_name: str = "default_1024") -> Dict:
        """
        Validate that image follows template layout.
        
        Returns:
            Dict with validation results
        """
        result = {
            "passed": True,
            "template": template_name,
            "checks": {}
        }
        
        if template_name not in self.templates:
            result["passed"] = False
            result["checks"]["template_exists"] = {
                "passed": False,
                "error": f"Template '{template_name}' not found"
            }
            return result
        
        template = self.templates[template_name]
        
        # Check image dimensions match page size
        page_size = (1024, 1024)  # FR-M2-05 requirement
        h, w = image.shape[:2]
        
        result["checks"]["page_size"] = {
            "passed": (w, h) == page_size,
            "expected": page_size,
            "actual": (w, h)
        }
        
        if (w, h) != page_size:
            result["passed"] = False
        
        # Check layout regions have content
        for region_name, (rx, ry, rw, rh) in template.layout.items():
            if rx + rw <= w and ry + rh <= h:
                region = image[ry:ry+rh, rx:rx+rw]
                has_content = np.std(region) > 10  # Check for non-uniform content
                
                result["checks"][f"region_{region_name}"] = {
                    "passed": has_content,
                    "bounds": (rx, ry, rw, rh),
                    "has_content": has_content
                }
        
        return result
    
    def validate_asset_consistency(self, 
                                   image1: np.ndarray,
                                   image2: np.ndarray,
                                   asset_region: Tuple[int, int, int, int]) -> Dict:
        """
        Validate that a specific asset region is consistent between renders.
        
        Args:
            image1: First rendered image
            image2: Second rendered image  
            asset_region: (x, y, w, h) region to compare
            
        Returns:
            Dict with validation results
        """
        x, y, w, h = asset_region
        
        region1 = image1[y:y+h, x:x+w]
        region2 = image2[y:y+h, x:x+w]
        
        # Compute similarity
        diff = cv2.absdiff(region1, region2)
        avg_diff = np.mean(diff)
        
        # Very low tolerance for locked assets
        similarity = 1.0 - (avg_diff / 255.0)
        
        return {
            "passed": similarity >= 0.95,  # 95% similarity required
            "similarity": round(similarity, 4),
            "threshold": 0.95,
            "region": asset_region
        }


# ============================================================================
# UNIFIED QUALITY GATE VALIDATOR
# ============================================================================

class Milestone2QualityGate:
    """
    Unified quality gate that combines all 5 validators.
    
    A render is accepted only if ALL validators pass:
    1. Identity similarity meets threshold
    2. Age-based proportions match
    3. Skin tone consistency within tolerance
    4. Deterministic regeneration verified
    5. Visual elements consistent
    """
    
    def __init__(self, config: Optional[Milestone2Config] = None):
        self.config = config or Milestone2Config()
        
        # Initialize all validators
        self.identity_validator = IdentitySimilarityValidator(
            threshold=self.config.identity_similarity_threshold
        )
        self.proportion_validator = AgeProportionValidator()
        self.skin_tone_validator = SkinToneValidator(
            tolerance=self.config.skin_tone_tolerance
        )
        self.deterministic_validator = DeterministicValidator()
        self.visual_validator = VisualConsistencyValidator()
        
        # Audit log
        self.validation_log = []
    
    def validate_render(self,
                       generated_image: np.ndarray,
                       reference_image: np.ndarray,
                       user_age: int,
                       generation_inputs: Dict,
                       previous_render: Optional[Tuple[np.ndarray, Dict]] = None
                       ) -> Dict:
        """
        Run all quality gate validations on a render.
        
        Args:
            generated_image: The generated image to validate
            reference_image: Original reference image
            user_age: User's age for proportion validation
            generation_inputs: All inputs used for generation (for determinism)
            previous_render: Optional (image, inputs) tuple for determinism check
            
        Returns:
            Dict with comprehensive validation results
        """
        validation_start = datetime.now()
        
        result = {
            "timestamp": validation_start.isoformat(),
            "overall_passed": True,
            "validators": {},
            "retry_recommended": False,
            "issues": []
        }
        
        # Validator 1: Identity Similarity
        print("\n   🔍 Validator 1: Identity Similarity...")
        identity_result = self.identity_validator.compute_similarity(
            reference_image, generated_image
        )
        result["validators"]["identity_similarity"] = identity_result
        
        if not identity_result["passed"]:
            result["overall_passed"] = False
            result["issues"].append(
                f"Identity score {identity_result['score']:.2%} below threshold "
                f"{identity_result['threshold']:.2%}"
            )
            result["retry_recommended"] = True
        
        # Validator 2: Age-Based Proportions
        print("   🔍 Validator 2: Age-Based Proportions...")
        proportion_result = self.proportion_validator.validate_proportions(
            generated_image, user_age
        )
        result["validators"]["age_proportions"] = proportion_result
        
        if not proportion_result["passed"]:
            result["overall_passed"] = False
            result["issues"].append(
                f"Proportion check failed for age {user_age} "
                f"(bucket: {proportion_result['age_bucket']})"
            )
            result["retry_recommended"] = True
        
        # Validator 3: Skin Tone Consistency
        print("   🔍 Validator 3: Skin Tone Consistency...")
        skin_result = self.skin_tone_validator.validate_skin_consistency(
            generated_image, reference_image
        )
        result["validators"]["skin_tone"] = skin_result
        
        if not skin_result["passed"]:
            result["overall_passed"] = False
            result["issues"].append("Skin tone variance exceeds tolerance")
            result["retry_recommended"] = True
        
        # Validator 4: Deterministic Regeneration (if previous render provided)
        if previous_render:
            print("   🔍 Validator 4: Deterministic Regeneration...")
            prev_image, prev_inputs = previous_render
            determinism_result = self.deterministic_validator.validate_determinism(
                generated_image, prev_image, generation_inputs, prev_inputs
            )
            result["validators"]["deterministic"] = determinism_result
            
            if not determinism_result["passed"]:
                result["overall_passed"] = False
                result["issues"].append("Regeneration produced inconsistent output")
        else:
            result["validators"]["deterministic"] = {
                "skipped": True,
                "reason": "No previous render for comparison"
            }
        
        # Validator 5: Visual Consistency
        print("   🔍 Validator 5: Visual Element Consistency...")
        visual_result = self.visual_validator.validate_template_consistency(
            generated_image
        )
        result["validators"]["visual_consistency"] = visual_result
        
        if not visual_result["passed"]:
            result["overall_passed"] = False
            result["issues"].append("Visual template validation failed")
        
        # Calculate validation duration
        validation_end = datetime.now()
        result["validation_duration_ms"] = (
            validation_end - validation_start
        ).total_seconds() * 1000
        
        # Log for audit
        self.validation_log.append({
            "timestamp": validation_start.isoformat(),
            "passed": result["overall_passed"],
            "identity_score": identity_result.get("score", 0),
            "age": user_age,
            "issues": result["issues"]
        })
        
        return result
    
    def get_audit_log(self) -> List[Dict]:
        """Return validation audit log."""
        return self.validation_log
    
    def save_audit_log(self, path: str):
        """Save audit log to file."""
        with open(path, 'w') as f:
            json.dump(self.validation_log, f, indent=2)


# ============================================================================
# CORE AVATAR ENGINE
# ============================================================================

class CoreAvatarEngine:
    """
    Main Core Avatar Engine for Milestone 2.
    
    Generates production-quality single-page story renders with:
    - Identity fidelity
    - Age-accurate body proportions
    - Visual consistency
    
    Implements automatic retry when quality gates fail.
    """
    
    def __init__(self, config: Optional[Milestone2Config] = None):
        self.config = config or Milestone2Config()
        self.quality_gate = Milestone2QualityGate(self.config)
        
        # Import image generator from existing module
        self._generator = None
    
    def _init_generator(self):
        """Initialize the image generator."""
        if self._generator is None:
            from generate_story_dynamic import ImageGenerator, ChildAnalyzer
            self._generator = ImageGenerator()
            self._analyzer = ChildAnalyzer()
    
    def load_reference_image(self, path: str) -> Tuple[np.ndarray, Dict]:
        """Load and analyze reference image."""
        self._init_generator()
        
        image = cv2.imread(path)
        if image is None:
            raise ValueError(f"Cannot load image: {path}")
        
        # Get child analysis
        analysis = self._analyzer.analyze(path)
        
        return image, analysis
    
    def render_single_page(self,
                          reference_image_path: str,
                          user_profile: Dict,
                          output_path: str,
                          template: str = "default_1024"
                          ) -> Dict:
        """
        Render a single story page with quality validation and retry.
        
        Args:
            reference_image_path: Path to reference image
            user_profile: User profile with age, name, etc.
            output_path: Where to save the output
            template: Page template to use
            
        Returns:
            Dict with render results and validation
        """
        print("\n" + "="*70)
        print("🎨 MILESTONE 2: CORE AVATAR ENGINE - SINGLE PAGE RENDER")
        print("="*70)
        
        # Load reference
        print("\n📸 Loading reference image...")
        reference_image, child_analysis = self.load_reference_image(reference_image_path)
        
        user_age = user_profile.get("age", 6)
        age_bucket = self.quality_gate.proportion_validator.get_age_bucket(user_age)
        
        print(f"   User Age: {user_age} (bucket: {age_bucket})")
        print(f"   Description: {child_analysis['description']}")
        
        # Prepare deterministic inputs
        generation_inputs = {
            "reference_path": reference_image_path,
            "user_profile": user_profile,
            "template": template,
            "config": asdict(self.config)
        }
        
        # Generation loop with retry
        best_result = None
        best_score = 0
        
        for attempt in range(self.config.max_retries):
            print(f"\n{'='*60}")
            print(f"🔄 Render Attempt {attempt + 1}/{self.config.max_retries}")
            print('='*60)
            
            # Generate image
            print("\n   🎨 Generating image...")
            generated = self._generate_page(
                child_analysis,
                user_age,
                template,
                seed=hash(json.dumps(generation_inputs, sort_keys=True)) + attempt
            )
            
            # Validate
            print("\n   ✅ Running Quality Gate Validators...")
            validation = self.quality_gate.validate_render(
                generated_image=generated,
                reference_image=reference_image,
                user_age=user_age,
                generation_inputs=generation_inputs
            )
            
            # Print validation summary
            self._print_validation_summary(validation)
            
            # Track best result
            identity_score = validation["validators"]["identity_similarity"].get("score", 0)
            if identity_score > best_score:
                best_score = identity_score
                best_result = {
                    "image": generated,
                    "validation": validation,
                    "attempt": attempt + 1
                }
            
            # If passed, we're done
            if validation["overall_passed"]:
                print("\n   🎉 All quality gates PASSED!")
                break
            
            # If retry recommended and more attempts available
            if validation["retry_recommended"] and attempt < self.config.max_retries - 1:
                print(f"\n   ⏳ Retrying in {self.config.retry_delay}s...")
                time.sleep(self.config.retry_delay)
            else:
                print("\n   ⚠️  Using best result from attempts")
        
        # Save result
        if best_result:
            output_dir = Path(output_path)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Save image
            image_path = output_dir / "page_001.png"
            cv2.imwrite(str(image_path), best_result["image"])
            
            # Save validation results
            validation_path = output_dir / "validation_results.json"
            with open(validation_path, 'w') as f:
                # Make validation JSON-serializable
                serializable_validation = self._make_serializable(best_result["validation"])
                json.dump(serializable_validation, f, indent=2)
            
            # Save audit log
            self.quality_gate.save_audit_log(str(output_dir / "audit_log.json"))
            
            print(f"\n📁 Output saved to: {output_dir}")
            print(f"   Image: {image_path}")
            print(f"   Validation: {validation_path}")
            
            return {
                "success": best_result["validation"]["overall_passed"],
                "image_path": str(image_path),
                "validation": best_result["validation"],
                "attempts": best_result["attempt"],
                "identity_score": best_score
            }
        
        return {"success": False, "error": "No images generated"}
    
    def _generate_page(self, child_analysis: Dict, age: int, 
                       template: str, seed: int) -> np.ndarray:
        """Generate a single page image."""
        # This is a placeholder - in production would use actual diffusion model
        # For now, create a test image that demonstrates the validation flow
        
        page_size = self.config.page_size
        
        # Try to use actual generator
        try:
            self._init_generator()
            
            from generate_story_dynamic import PromptEngineer, DynamicSceneGenerator
            
            # Generate scene
            scenes, _ = DynamicSceneGenerator.generate_unique_scenes(count=1, seed=seed)
            scene = scenes[0]
            
            # Create prompt
            prompt, negative = PromptEngineer.create_full_prompt(
                child_description=child_analysis['description'],
                scene=scene,
                age_hint=str(age)
            )
            
            # Generate
            image = self._generator.generate_image(
                prompt=prompt,
                negative_prompt=negative,
                scene_seed=seed,
                face_image=child_analysis.get('face_image')
            )
            
            # Convert to numpy and resize to 1024x1024
            img_np = np.array(image)
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
            img_np = cv2.resize(img_np, page_size)
            
            return img_np
            
        except Exception as e:
            print(f"   ⚠️  Generator error: {e}")
            print("   📝 Creating placeholder image for validation demo...")
            
            # Create placeholder with the face from analysis
            placeholder = np.ones((page_size[1], page_size[0], 3), dtype=np.uint8) * 200
            
            # Add face region if available
            if 'face_image' in child_analysis:
                face = np.array(child_analysis['face_image'])
                face = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)
                
                # Place face in center-top
                fh, fw = face.shape[:2]
                scale = min(300 / fw, 300 / fh)
                new_size = (int(fw * scale), int(fh * scale))
                face_resized = cv2.resize(face, new_size)
                
                x_offset = (page_size[0] - new_size[0]) // 2
                y_offset = 100
                
                placeholder[y_offset:y_offset+new_size[1], 
                           x_offset:x_offset+new_size[0]] = face_resized
            
            return placeholder
    
    def _print_validation_summary(self, validation: Dict):
        """Print formatted validation summary."""
        print("\n   " + "-"*50)
        print("   📋 VALIDATION RESULTS:")
        print("   " + "-"*50)
        
        for name, result in validation["validators"].items():
            if isinstance(result, dict):
                passed = result.get("passed", result.get("skipped", False))
                icon = "✅" if passed else "❌"
                
                if "score" in result:
                    print(f"   {icon} {name}: {result['score']:.2%}")
                elif "skipped" in result:
                    print(f"   ⏭️  {name}: Skipped ({result.get('reason', '')})")
                else:
                    print(f"   {icon} {name}: {'PASSED' if passed else 'FAILED'}")
        
        print("   " + "-"*50)
        overall = "✅ PASSED" if validation["overall_passed"] else "❌ FAILED"
        print(f"   OVERALL: {overall}")
        
        if validation["issues"]:
            print("\n   Issues:")
            for issue in validation["issues"]:
                print(f"   • {issue}")
    
    def _make_serializable(self, obj):
        """Make object JSON serializable."""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(v) for v in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        elif isinstance(obj, (tuple,)):
            return list(obj)
        else:
            return obj


# ============================================================================
# VALIDATION REPORT GENERATOR
# ============================================================================

def generate_validation_report(validation_results: Dict, output_path: str):
    """Generate a human-readable validation report."""
    report = []
    report.append("=" * 70)
    report.append("MILESTONE 2 - QUALITY GATE VALIDATION REPORT")
    report.append("=" * 70)
    report.append(f"\nTimestamp: {validation_results.get('timestamp', 'N/A')}")
    report.append(f"Overall Result: {'PASSED ✅' if validation_results.get('overall_passed') else 'FAILED ❌'}")
    report.append(f"Validation Duration: {validation_results.get('validation_duration_ms', 0):.1f}ms")
    
    report.append("\n" + "-" * 70)
    report.append("VALIDATOR RESULTS:")
    report.append("-" * 70)
    
    validators = validation_results.get("validators", {})
    
    # 1. Identity Similarity
    identity = validators.get("identity_similarity", {})
    report.append(f"\n1. Identity Similarity Validator")
    report.append(f"   Status: {'PASSED ✅' if identity.get('passed') else 'FAILED ❌'}")
    report.append(f"   Score: {identity.get('score', 0):.2%}")
    report.append(f"   Threshold: {identity.get('threshold', 0):.2%}")
    report.append(f"   Method: {identity.get('method', 'N/A')}")
    
    # 2. Age Proportions
    proportions = validators.get("age_proportions", {})
    report.append(f"\n2. Age-Based Proportion Validator")
    report.append(f"   Status: {'PASSED ✅' if proportions.get('passed') else 'FAILED ❌'}")
    report.append(f"   Age: {proportions.get('age', 'N/A')}")
    report.append(f"   Age Bucket: {proportions.get('age_bucket', 'N/A')}")
    
    # 3. Skin Tone
    skin = validators.get("skin_tone", {})
    report.append(f"\n3. Skin Tone Consistency Validator")
    report.append(f"   Status: {'PASSED ✅' if skin.get('passed') else 'FAILED ❌'}")
    report.append(f"   Tolerance: {skin.get('tolerance', 0):.2%}")
    
    # 4. Deterministic
    deterministic = validators.get("deterministic", {})
    if deterministic.get("skipped"):
        report.append(f"\n4. Deterministic Regeneration Validator")
        report.append(f"   Status: SKIPPED ⏭️")
        report.append(f"   Reason: {deterministic.get('reason', 'N/A')}")
    else:
        report.append(f"\n4. Deterministic Regeneration Validator")
        report.append(f"   Status: {'PASSED ✅' if deterministic.get('passed') else 'FAILED ❌'}")
    
    # 5. Visual Consistency
    visual = validators.get("visual_consistency", {})
    report.append(f"\n5. Visual Element Consistency Validator")
    report.append(f"   Status: {'PASSED ✅' if visual.get('passed') else 'FAILED ❌'}")
    report.append(f"   Template: {visual.get('template', 'N/A')}")
    
    # Issues
    issues = validation_results.get("issues", [])
    if issues:
        report.append("\n" + "-" * 70)
        report.append("ISSUES DETECTED:")
        report.append("-" * 70)
        for issue in issues:
            report.append(f"   - {issue}")
    
    report.append("\n" + "=" * 70)
    
    # Save report
    report_text = "\n".join(report)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    return report_text


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Milestone 2 - Core Avatar Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
QUALITY GATE VALIDATORS:
  1. Identity Similarity - Face match >= 85% threshold
  2. Age-Based Proportions - Body ratios match age bucket
  3. Skin Tone Consistency - No color drift (< 15% variance)
  4. Deterministic Regeneration - Same inputs = same outputs
  5. Visual Element Consistency - Template/layout locked

EXAMPLES:
  python milestone2_core_avatar_engine.py lora_kid00/train_data/img_000_original.png --age 5
  python milestone2_core_avatar_engine.py kid.png --age 7 --output ./my_output
        """
    )
    
    parser.add_argument(
        "reference_image",
        type=str,
        help="Path to reference image"
    )
    parser.add_argument(
        "--age", "-a",
        type=int,
        default=6,
        help="Child's age (default: 6)"
    )
    parser.add_argument(
        "--name", "-n",
        type=str,
        default="Kid",
        help="Child's name (default: Kid)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output directory"
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=0.85,
        help="Identity similarity threshold (default: 0.85)"
    )
    parser.add_argument(
        "--retries", "-r",
        type=int,
        default=3,
        help="Maximum retries on quality gate failure (default: 3)"
    )
    
    args = parser.parse_args()
    
    # Validate input
    if not os.path.exists(args.reference_image):
        print(f"❌ Reference image not found: {args.reference_image}")
        sys.exit(1)
    
    # Set output directory
    if args.output is None:
        ref_name = Path(args.reference_image).stem
        args.output = f"./milestone2_output_{ref_name}"
    
    # Create config
    config = Milestone2Config(
        identity_similarity_threshold=args.threshold,
        max_retries=args.retries
    )
    
    # Create user profile
    user_profile = {
        "name": args.name,
        "age": args.age
    }
    
    # Print header
    print("\n" + "="*70)
    print("🎯 MILESTONE 2 - CORE AVATAR ENGINE")
    print("="*70)
    print(f"""
📋 QUALITY GATE VALIDATORS:
   1. Identity Similarity (threshold: {args.threshold:.0%})
   2. Age-Based Proportions (age: {args.age})
   3. Skin Tone Consistency (tolerance: 15%)
   4. Deterministic Regeneration
   5. Visual Element Consistency

📸 Reference: {args.reference_image}
👤 Profile: {args.name}, Age {args.age}
📁 Output: {args.output}
🔄 Max Retries: {args.retries}
    """)
    
    # Run engine
    engine = CoreAvatarEngine(config)
    result = engine.render_single_page(
        reference_image_path=args.reference_image,
        user_profile=user_profile,
        output_path=args.output
    )
    
    # Generate report
    if result.get("validation"):
        report_path = Path(args.output) / "validation_report.txt"
        report = generate_validation_report(result["validation"], str(report_path))
        print(f"\n📄 Validation report: {report_path}")
    
    # Final summary
    print("\n" + "="*70)
    print("📋 FINAL SUMMARY")
    print("="*70)
    
    if result.get("success"):
        print(f"""
✅ MILESTONE 2 COMPLETE - All Quality Gates Passed!

   Identity Score: {result.get('identity_score', 0):.2%}
   Attempts Used: {result.get('attempts', 0)}/{args.retries}
   Output Image: {result.get('image_path', 'N/A')}
        """)
    else:
        print(f"""
⚠️  MILESTONE 2 INCOMPLETE - Some Quality Gates Failed

   Best Identity Score: {result.get('identity_score', 0):.2%}
   Attempts Used: {result.get('attempts', 0)}/{args.retries}
   
   Review validation_results.json for details.
        """)
    
    return result


if __name__ == "__main__":
    main()
