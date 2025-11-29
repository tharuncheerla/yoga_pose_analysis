import os
import tempfile
import io
import base64
import threading
from typing import Dict, List, Tuple, Optional
import urllib.parse
import json
import hashlib
import time
import math

import cv2
import requests
import mediapipe as mp
import numpy as np
import joblib
from PIL import Image, ImageDraw, ImageFont
from flask import Flask, request

try:
    pose_classifier_model = joblib.load("yoga_pose_classifier.pkl")
    print("[yoga pose analysis] ✅ Custom AI Pose Classifier model loaded successfully!")
except FileNotFoundError:
    pose_classifier_model = None
    print("[yoga pose analysis] ⚠️ 'yoga_pose_classifier.pkl' not found in current folder.")
except Exception as e:
    pose_classifier_model = None
    print(f"[yoga pose analysis] ⚠️ Error loading AI model: {e}")


mp_pose = mp.solutions.pose
pose_detector = mp_pose.Pose(
    static_image_mode=True,
    model_complexity=2,
    min_detection_confidence=0.5
)


def calculate_angle(point1, point2, point3):
    """Calculate angle between three points (point2 is the vertex)"""
    try:
       
        a = np.array(point1)
        b = np.array(point2)  # vertex
        c = np.array(point3)
       
        ba = a - b
        bc = c - b
        
       
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
        
       
        cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
        
        
        angle = np.degrees(np.arccos(cosine_angle))
        
        return round(angle, 1)
    except:
        return 0.0

def get_key_angles(pose_landmarks, img_width, img_height):
    """Calculate key anatomical angles from pose landmarks"""
    landmarks = pose_landmarks.landmark
    
   
    def get_coords(idx):
        lm = landmarks[idx]
        return [int(lm.x * img_width), int(lm.y * img_height)]
    
    angles = {}
    
    try:
      
        LEFT_SHOULDER = 11
        RIGHT_SHOULDER = 12
        LEFT_ELBOW = 13
        RIGHT_ELBOW = 14
        LEFT_WRIST = 15
        RIGHT_WRIST = 16
        LEFT_HIP = 23
        RIGHT_HIP = 24
        LEFT_KNEE = 25
        RIGHT_KNEE = 26
        LEFT_ANKLE = 27
        RIGHT_ANKLE = 28
        NOSE = 0
        
       
        if all(landmarks[i].visibility > 0.5 for i in [LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST]):
            angles['Left Elbow'] = {
                'angle': calculate_angle(get_coords(LEFT_SHOULDER), get_coords(LEFT_ELBOW), get_coords(LEFT_WRIST)),
                'position': get_coords(LEFT_ELBOW)
            }
        
       
        if all(landmarks[i].visibility > 0.5 for i in [RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST]):
            angles['Right Elbow'] = {
                'angle': calculate_angle(get_coords(RIGHT_SHOULDER), get_coords(RIGHT_ELBOW), get_coords(RIGHT_WRIST)),
                'position': get_coords(RIGHT_ELBOW)
            }
        
        
        if all(landmarks[i].visibility > 0.5 for i in [LEFT_HIP, LEFT_KNEE, LEFT_ANKLE]):
            angles['Left Knee'] = {
                'angle': calculate_angle(get_coords(LEFT_HIP), get_coords(LEFT_KNEE), get_coords(LEFT_ANKLE)),
                'position': get_coords(LEFT_KNEE)
            }
        
       
        if all(landmarks[i].visibility > 0.5 for i in [RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE]):
            angles['Right Knee'] = {
                'angle': calculate_angle(get_coords(RIGHT_HIP), get_coords(RIGHT_KNEE), get_coords(RIGHT_ANKLE)),
                'position': get_coords(RIGHT_KNEE)
            }
        
        
        if all(landmarks[i].visibility > 0.5 for i in [LEFT_ELBOW, LEFT_SHOULDER, LEFT_HIP]):
            angles['Left Shoulder'] = {
                'angle': calculate_angle(get_coords(LEFT_ELBOW), get_coords(LEFT_SHOULDER), get_coords(LEFT_HIP)),
                'position': get_coords(LEFT_SHOULDER)
            }
       
        if all(landmarks[i].visibility > 0.5 for i in [RIGHT_ELBOW, RIGHT_SHOULDER, RIGHT_HIP]):
            angles['Right Shoulder'] = {
                'angle': calculate_angle(get_coords(RIGHT_ELBOW), get_coords(RIGHT_SHOULDER), get_coords(RIGHT_HIP)),
                'position': get_coords(RIGHT_SHOULDER)
            }
        
       
        if all(landmarks[i].visibility > 0.5 for i in [LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE]):
            angles['Left Hip'] = {
                'angle': calculate_angle(get_coords(LEFT_SHOULDER), get_coords(LEFT_HIP), get_coords(LEFT_KNEE)),
                'position': get_coords(LEFT_HIP)
            }
        
        if all(landmarks[i].visibility > 0.5 for i in [RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE]):
            angles['Right Hip'] = {
                'angle': calculate_angle(get_coords(RIGHT_SHOULDER), get_coords(RIGHT_HIP), get_coords(RIGHT_KNEE)),
                'position': get_coords(RIGHT_HIP)
            }
        
       
        if all(landmarks[i].visibility > 0.5 for i in [NOSE, LEFT_SHOULDER, RIGHT_SHOULDER]):
            mid_shoulder = [(get_coords(LEFT_SHOULDER)[0] + get_coords(RIGHT_SHOULDER)[0]) // 2,
                           (get_coords(LEFT_SHOULDER)[1] + get_coords(RIGHT_SHOULDER)[1]) // 2]
            angles['Neck'] = {
                'angle': calculate_angle(get_coords(NOSE), mid_shoulder, get_coords(LEFT_SHOULDER)),
                'position': mid_shoulder
            }
        
    except Exception as e:
        print(f"[yoga pose analysis] ⚠️ Angle calculation error: {e}")
    
    print(f"[yoga pose analysis] 📐 Calculated {len(angles)} key angles")
    return angles


def get_ideal_angles_for_pose(pose_name: str) -> Dict[str, Dict[str, float]]:
    """Get ideal angle ranges for different yoga poses"""
    
    
    ideal_ranges = {
       
        "baddha konasana": {
            "Left Knee": {"min": 30, "max": 90, "ideal": 60},
            "Right Knee": {"min": 30, "max": 90, "ideal": 60},
            "Left Hip": {"min": 80, "max": 120, "ideal": 100},
            "Right Hip": {"min": 80, "max": 120, "ideal": 100},
            "Left Shoulder": {"min": 80, "max": 110, "ideal": 95},
            "Right Shoulder": {"min": 80, "max": 110, "ideal": 95}
        },
        
       
        "tadasana": {
            "Left Knee": {"min": 170, "max": 180, "ideal": 175},
            "Right Knee": {"min": 170, "max": 180, "ideal": 175},
            "Left Hip": {"min": 170, "max": 180, "ideal": 175},
            "Right Hip": {"min": 170, "max": 180, "ideal": 175},
            "Left Shoulder": {"min": 85, "max": 100, "ideal": 92},
            "Right Shoulder": {"min": 85, "max": 100, "ideal": 92},
            "Left Elbow": {"min": 170, "max": 180, "ideal": 175},
            "Right Elbow": {"min": 170, "max": 180, "ideal": 175}
        },
        
        
        "vrksasana": {
            "Left Knee": {"min": 45, "max": 90, "ideal": 70},
            "Right Knee": {"min": 170, "max": 180, "ideal": 175},
            "Left Hip": {"min": 45, "max": 90, "ideal": 70},
            "Right Hip": {"min": 170, "max": 180, "ideal": 175},
            "Left Shoulder": {"min": 85, "max": 100, "ideal": 92},
            "Right Shoulder": {"min": 85, "max": 100, "ideal": 92}
        },
        
        
        "balasana": {
            "Left Knee": {"min": 30, "max": 70, "ideal": 50},
            "Right Knee": {"min": 30, "max": 70, "ideal": 50},
            "Left Hip": {"min": 30, "max": 70, "ideal": 50},
            "Right Hip": {"min": 30, "max": 70, "ideal": 50},
            "Left Shoulder": {"min": 150, "max": 180, "ideal": 165},
            "Right Shoulder": {"min": 150, "max": 180, "ideal": 165}
        },
        
        
        "bhujangasana": {
            "Left Elbow": {"min": 120, "max": 160, "ideal": 140},
            "Right Elbow": {"min": 120, "max": 160, "ideal": 140},
            "Left Shoulder": {"min": 100, "max": 140, "ideal": 120},
            "Right Shoulder": {"min": 100, "max": 140, "ideal": 120},
            "Left Hip": {"min": 160, "max": 180, "ideal": 170},
            "Right Hip": {"min": 160, "max": 180, "ideal": 170}
        },
        
       
        "adho mukha svanasana": {
            "Left Elbow": {"min": 160, "max": 180, "ideal": 170},
            "Right Elbow": {"min": 160, "max": 180, "ideal": 170},
            "Left Shoulder": {"min": 60, "max": 90, "ideal": 75},
            "Right Shoulder": {"min": 60, "max": 90, "ideal": 75},
            "Left Hip": {"min": 100, "max": 140, "ideal": 120},
            "Right Hip": {"min": 100, "max": 140, "ideal": 120},
            "Left Knee": {"min": 160, "max": 180, "ideal": 170},
            "Right Knee": {"min": 160, "max": 180, "ideal": 170}
        }
    }
    
    
    default_ranges = {
        "Left Elbow": {"min": 90, "max": 180, "ideal": 135},
        "Right Elbow": {"min": 90, "max": 180, "ideal": 135},
        "Left Knee": {"min": 90, "max": 180, "ideal": 135},
        "Right Knee": {"min": 90, "max": 180, "ideal": 135},
        "Left Shoulder": {"min": 70, "max": 120, "ideal": 95},
        "Right Shoulder": {"min": 70, "max": 120, "ideal": 95},
        "Left Hip": {"min": 80, "max": 180, "ideal": 130},
        "Right Hip": {"min": 80, "max": 180, "ideal": 130},
        "Neck": {"min": 80, "max": 120, "ideal": 100}
    }
    
    return ideal_ranges.get(pose_name.lower(), default_ranges)


def load_font(size=12):
    font_paths = [
        "/System/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf"
    ]
    for path in font_paths:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


class GeminiPoseInfo:
    def __init__(self):
        self.gemini_api_key=os.getenv("GEMINI_API_KEY")
        self.model = "gemini-2.5-pro"  # Updated to Gemini 2.5 Pro
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "yoga pose analysis-Yoga-Bot/2.0"})
        self.cache: Dict[str, Dict[str, str]] = {}
        
    def detect_pose_with_gemini(self, image_b64: str) -> Tuple[str, float]:
        """Detect yoga pose using Gemini 2.5 Pro Vision"""
        cache_key = f"pose_detect_{hash(image_b64[:100])}"  # Hash partial b64 for cache
        if cache_key in self.cache:
            print(f"[yoga pose analysis] 💾 Using cached pose detection")
            return self.cache[cache_key]
        
        try:
            print(f"[yoga pose analysis] 🤖 Detecting pose with Gemini 2.5 Pro Vision...")
            
            prompt = """
            Analyze this image of a person in a yoga pose. Identify the specific yoga pose name (use English or Sanskrit names like Tadasana, Vrksasana, etc.).
            Respond ONLY with the pose name and a confidence score (0.0-1.0) in this exact JSON format:
            {"pose_name": "exact_pose_name", "confidence": 0.95}
            Be precise and use common yoga pose names.
            """
            
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.gemini_api_key}"
            
            headers = {"Content-Type": "application/json"}
            
            image_data = {
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": image_b64
                }
            }
            
            data = {
                "contents": [
                    {
                        "parts": [
                            {"text": prompt},
                            image_data
                        ]
                    }
                ],
                "generation_config": {
                    "temperature": 0.1,  # Low temperature for consistent detection
                    "max_output_tokens": 100
                }
            }
            
            response = self.session.post(url, json=data, headers=headers, timeout=30)
            
            if response.status_code == 200:
                result = response.json()
                candidates = result.get("candidates", [])
                
                if candidates and len(candidates) > 0:
                    content = candidates[0].get("content", {})
                    parts = content.get("parts", [])
                    
                    if parts and len(parts) > 0:
                        text_response = parts[0].get("text", "")
                        
                        json_start = text_response.find('{')
                        json_end = text_response.rfind('}') + 1
                        
                        if json_start != -1 and json_end > json_start:
                            json_str = text_response[json_start:json_end]
                            detection = json.loads(json_str)
                            
                            pose_name = detection.get("pose_name", "Unknown")
                            conf = detection.get("confidence", 0.0)
                            
                            print(f"[yoga pose analysis] ✅ GEMINI 2.5 PRO DETECTED: '{pose_name}' ({conf:.1%})")
                            result_tuple = (pose_name, conf)
                            self.cache[cache_key] = result_tuple
                            return result_tuple
            
            print(f"[yoga pose analysis] ⚠️ Gemini pose detection response not in expected format")
            
        except json.JSONDecodeError as e:
            print(f"[yoga pose analysis] ⚠️ Failed to parse Gemini detection JSON: {e}")
        except Exception as e:
            print(f"[yoga pose analysis] ⚠️ Gemini pose detection error: {e}")
        
        return "Unknown", 0.0
    
    def get_pose_info_with_mistakes(self, pose_name: str, measured_angles: Dict, ideal_angles: Dict, image_b64: Optional[str] = None) -> Dict[str, str]:
        """Get comprehensive pose information with mistake analysis using Gemini 2.5 Pro (with optional vision)"""
        
        
        cache_key = f"{pose_name.lower()}_{hash(str(measured_angles))}"
        if cache_key in self.cache:
            print(f"[yoga pose analysis] 💾 Using cached pose analysis for '{pose_name}'")
            return self.cache[cache_key]
        
        try:
            print(f"[yoga pose analysis] 🔍 Getting pose analysis with mistakes from Gemini 2.5 Pro for '{pose_name}'")
            
           
            angle_comparison = ""
            for joint, data in measured_angles.items():
                actual_angle = data['angle']
                if joint in ideal_angles:
                    ideal_range = ideal_angles[joint]
                    angle_comparison += f"- {joint}: Actual {actual_angle}° vs Ideal {ideal_range['ideal']}° (Range: {ideal_range['min']}-{ideal_range['max']}°)\n"
                else:
                    angle_comparison += f"- {joint}: Actual {actual_angle}° (No ideal reference available)\n"
            
            prompt = f"""
            Please analyze the yoga pose: "{pose_name}" with the following angle comparison:
            
            Angle Analysis:
            {angle_comparison}
            
            Provide detailed analysis in this exact JSON format:
            {{
                "sanskrit": "Sanskrit name of the pose",
                "english": "English name of the pose", 
                "benefits": "Main benefits (concise, 50-60 words)",
                "level": "Difficulty level (Beginner/Intermediate/Advanced)",
                "category": "Category (Standing/Sitting/Backbend/Forward Fold/Twist/Balance/Inversion/Hip Opening/Arm Balance/Restorative/Core)",
                "precautions": "Important precautions or who should avoid (concise)",
                "mistakes_detected": "Specific mistakes based on actual vs ideal angle comparison",
                "corrections": "Detailed correction suggestions to improve the pose alignment",
                "alignment_score": "Overall alignment score out of 10 based on angle analysis"
            }}
            
            Focus on comparing actual angles vs ideal ranges and provide specific corrections.
            Make sure the JSON is valid and properly formatted.
            """
            
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.gemini_api_key}"
            
            headers = {"Content-Type": "application/json"}
            
            contents = [{"parts": [{"text": prompt}]}]
            
            
            if image_b64:
                image_data = {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": image_b64
                    }
                }
                contents[0]["parts"].append(image_data)
                print(f"[yoga pose analysis] 👁️ Including image for enhanced Gemini 2.5 Pro vision analysis")
            
            data = {
                "contents": contents,
                "generation_config": {
                    "temperature": 0.3,
                    "max_output_tokens": 800
                }
            }
            
            response = self.session.post(url, json=data, headers=headers, timeout=30)
            
            if response.status_code == 200:
                result = response.json()
                candidates = result.get("candidates", [])
                
                if candidates and len(candidates) > 0:
                    content = candidates[0].get("content", {})
                    parts = content.get("parts", [])
                    
                    if parts and len(parts) > 0:
                        text_response = parts[0].get("text", "")
                        
                        
                        json_start = text_response.find('{')
                        json_end = text_response.rfind('}') + 1
                        
                        if json_start != -1 and json_end > json_start:
                            json_str = text_response[json_start:json_end]
                            pose_info = json.loads(json_str)
                            
                            
                            required_fields = ["sanskrit", "english", "benefits", "level", "category"]
                            if all(field in pose_info for field in required_fields):
                                
                                if "precautions" not in pose_info:
                                    pose_info["precautions"] = "Practice mindfully and listen to your body"
                                if "mistakes_detected" not in pose_info:
                                    pose_info["mistakes_detected"] = "Continue monitoring alignment with angle measurements"
                                if "corrections" not in pose_info:
                                    pose_info["corrections"] = "Focus on matching your angles closer to ideal ranges"
                                if "alignment_score" not in pose_info:
                                    pose_info["alignment_score"] = "7/10 - Continue practicing with awareness"
                                
                                print(f"[yoga pose analysis] ✅ Got comprehensive pose analysis with mistakes for '{pose_name}' using Gemini 2.5 Pro")
                                self.cache[cache_key] = pose_info
                                return pose_info
            
            print(f"[yoga pose analysis] ⚠️ Gemini 2.5 Pro API response was not in expected format")
            
        except json.JSONDecodeError as e:
            print(f"[yoga pose analysis] ⚠️ Failed to parse Gemini JSON response: {e}")
        except Exception as e:
            print(f"[yoga pose analysis] ⚠️ Gemini 2.5 Pro API error: {e}")
        
        
        return self._get_fallback_info_with_mistakes(pose_name, measured_angles, ideal_angles)
    
    def _get_fallback_info_with_mistakes(self, pose_name: str, measured_angles: Dict, ideal_angles: Dict) -> Dict[str, str]:
        """Fallback pose information with basic mistake detection"""
        
        
        mistakes = []
        corrections = []
        score = 10  
        
        for joint, data in measured_angles.items():
            actual_angle = data['angle']
            
            if joint in ideal_angles:
                ideal_range = ideal_angles[joint]
                ideal_value = ideal_range['ideal']
                min_range = ideal_range['min']
                max_range = ideal_range['max']
                
                if actual_angle < min_range:
                    deviation = min_range - actual_angle
                    mistakes.append(f"{joint} too small: {actual_angle}° (should be {min_range}-{max_range}°)")
                    corrections.append(f"Increase {joint.lower()} angle by {deviation:.1f}°")
                    score -= min(2, deviation / 10)
                    
                elif actual_angle > max_range:
                    deviation = actual_angle - max_range
                    mistakes.append(f"{joint} too large: {actual_angle}° (should be {min_range}-{max_range}°)")
                    corrections.append(f"Decrease {joint.lower()} angle by {deviation:.1f}°")
                    score -= min(2, deviation / 10)
        
        mistakes_text = "; ".join(mistakes) if mistakes else "Excellent alignment! All angles within ideal ranges"
        corrections_text = "; ".join(corrections) if corrections else "Maintain current form and continue breathing deeply"
        
        return {
            "sanskrit": pose_name.title(),
            "english": f"Yoga Pose: {pose_name.title()}",
            "benefits": "Enhances body awareness, improves flexibility, builds strength, and promotes mindfulness through yogic practice",
            "level": "Practice with proper guidance",
            "category": "Yoga Asana",
            "precautions": "Always practice mindfully, listen to your body, and avoid forcing any position",
            "mistakes_detected": mistakes_text,
            "corrections": corrections_text,
            "alignment_score": f"{max(1, int(score))}/10"
        }


class FixedYogaReference:
    def __init__(self, gemini_instance):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "yoga pose analysis-Yoga-Bot/2.0"})
        self.gemini = gemini_instance  # Use Gemini for better reference suggestions
        self.cache: Dict[str, str] = {}
        
        self.reference_images = {
            "agnistambhasana": "https://images.unsplash.com/photo-1506126613408-eca07ce68773?w=800&h=600&fit=crop&q=80",
            "camatkarasana": "https://images.unsplash.com/photo-1588286840104-8957b019727f?w=800&h=600&fit=crop&q=80",
            "anantasana": "https://images.unsplash.com/photo-1544367567-0f2fcb009e0b?w=800&h=600&fit=crop&q=80",
            "tadasana": "https://images.unsplash.com/photo-1571019613454-1cb2f99b2d8b?w=800&h=600&fit=crop&q=80",
            "vrksasana": "https://images.unsplash.com/photo-1552196563-55cd4e45efb3?w=800&h=600&fit=crop&q=80",
            "balasana": "https://images.unsplash.com/photo-1599447421416-3414500d18a5?w=800&h=600&fit=crop&q=80",
            "bhujangasana": "https://images.unsplash.com/photo-1593810450967-f9c42742e326?w=800&h=600&fit=crop&q=80",
            "adho mukha svanasana": "https://images.unsplash.com/photo-1506629905607-54d622cfefd3?w=800&h=600&fit=crop&q=80",
            "baddha konasana": "https://images.unsplash.com/photo-1544367567-0f2fcb009e0b?w=800&h=600&fit=crop&q=80",
        }

    def get_reference_image(self, pose_name: str, user_image_b64: Optional[str] = None) -> str:
        """Get a unique reference image for each pose, enhanced with Gemini suggestion if image provided"""
        
       
        timestamp = str(int(time.time()) // 300) 
        cache_key = f"{pose_name.lower()}_{timestamp}"
        
        if cache_key in self.cache:
            print(f"[yoga pose analysis] 💾 Using recent cache for '{pose_name}'")
            return self.cache[cache_key]
        
        print(f"[yoga pose analysis] 🔄 Creating UNIQUE reference for '{pose_name}'")
        
        
        if user_image_b64:
            ref_suggestion = self._get_gemini_ref_suggestion(pose_name, user_image_b64)
            print(f"[yoga pose analysis] 💡 Gemini suggested reference: {ref_suggestion}")
        
       
        pose_key = pose_name.lower()
        ref_url = self.reference_images.get(pose_key)
        
        if ref_url:
            b64 = self._download_to_base64(ref_url)
            if b64:
                print(f"[yoga pose analysis] ✅ Got specific reference for '{pose_name}'")
                self.cache[cache_key] = b64
                return b64
        
        
        print(f"[yoga pose analysis] 🎨 Creating UNIQUE fallback for '{pose_name}'")
        return self._create_unique_fallback(pose_name, cache_key)

    def _get_gemini_ref_suggestion(self, pose_name: str, image_b64: str) -> str:
        """Use Gemini 2.5 Pro to suggest a reference image description for better matching"""
        try:
            prompt = f"""
            Based on this image of '{pose_name}' yoga pose, suggest a descriptive keyword for finding a correct reference image (e.g., 'tree pose side view').
            Respond ONLY with the keyword phrase.
            """
            
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent?key={self.gemini.gemini_api_key}"
            
            image_data = {
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": image_b64
                }
            }
            
            data = {
                "contents": [
                    {
                        "parts": [
                            {"text": prompt},
                            image_data
                        ]
                    }
                ],
                "generation_config": {"temperature": 0.2, "max_output_tokens": 50}
            }
            
            response = self.session.post(url, json=data, timeout=20)
            if response.status_code == 200:
                result = response.json()
                text = result.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                return text.strip().lower()
        except:
            pass
        return pose_name.lower()

    def _download_to_base64(self, url: str) -> Optional[str]:
        try:
            r = self.session.get(url, timeout=20, stream=True)
            r.raise_for_status()
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            img.thumbnail((800, 600), Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            return base64.b64encode(buf.getvalue()).decode("utf-8")
        except Exception as e:
            print(f"[yoga pose analysis] ⚠️ Failed to download {url}: {e}")
            return None

    def _create_unique_fallback(self, pose_name: str, cache_key: str) -> str:
        """Create a COMPLETELY unique image for each pose"""
        
        pose_hash = hashlib.md5(pose_name.lower().encode()).hexdigest()
        
        bg_r = int(pose_hash[:2], 16) % 100 + 200  # 200-300 range
        bg_g = int(pose_hash[2:4], 16) % 100 + 200
        bg_b = int(pose_hash[4:6], 16) % 100 + 200
        
        accent_r = int(pose_hash[6:8], 16) % 150 + 50   # 50-200 range
        accent_g = int(pose_hash[8:10], 16) % 150 + 50
        accent_b = int(pose_hash[10:12], 16) % 150 + 50
        
        img = Image.new("RGB", (800, 600), color=(bg_r, bg_g, bg_b))
        draw = ImageDraw.Draw(img)
        
        header_height = 60 + (int(pose_hash[12:14], 16) % 40)  # 60-100
        draw.rectangle([0, 0, 800, header_height], fill=(accent_r, accent_g, accent_b))
        
        title_y = header_height // 2
        draw.text((400, title_y), f"Reference: {pose_name}", 
                 font=load_font(20), fill=(255, 255, 255), anchor="mm")
        
        pose_y = header_height + 80 + (int(pose_hash[14:16], 16) % 50)
        font_size = 24 + (int(pose_hash[16:18], 16) % 16)  # 24-40
        
        display_name = pose_name if len(pose_name) <= 20 else f"{pose_name[:17]}..."
        draw.text((400, pose_y), display_name, 
                 font=load_font(font_size), fill=(40, 40, 40), anchor="mm")
        
        emoji_list = ["🧘‍♀️", "🕉️", "✨", "🌙", "☀️", "💫", "🌸", "🦋"]
        main_emoji = emoji_list[int(pose_hash[18:20], 16) % len(emoji_list)]
        
        emoji_y = pose_y + 100
        draw.text((400, emoji_y), main_emoji, font=load_font(48), anchor="mm")
        
        messages = [
            "Practice with awareness",
            "Breathe deeply and hold",
            "Find your center",
            "Embrace the stillness", 
            "Connect body and mind",
            "Feel the energy flow",
            "Align and strengthen",
            "Be present in the pose"
        ]
        message = messages[int(pose_hash[20:22], 16) % len(messages)]
        
        message_y = emoji_y + 80
        draw.text((400, message_y), message, 
                 font=load_font(16), fill=(80, 80, 80), anchor="mm")
        
        corner_emoji = emoji_list[int(pose_hash[22:24], 16) % len(emoji_list)]
        corner_positions = [
            (60, 580), (740, 580), (60, header_height + 40), (740, header_height + 40)
        ]
        
        for pos in corner_positions:
            draw.text(pos, corner_emoji, font=load_font(16))
        
        border_thickness = 2 + (int(pose_hash[24:26], 16) % 4)  # 2-6
        draw.rectangle([10, 10, 790, 590], outline=(accent_r, accent_g, accent_b), width=border_thickness)
        
        timestamp_text = f"Generated: {time.strftime('%H:%M:%S')}"
        draw.text((400, 550), timestamp_text, 
                 font=load_font(12), fill=(120, 120, 120), anchor="mm")
        
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        self.cache[cache_key] = b64
        return b64

def detect_pose_with_gemini_priority(image_path: str) -> Tuple[str, float]:
    """Detect pose using Gemini 2.5 Pro Vision first, fallback to custom model"""
    try:
        with open(image_path, "rb") as f:
            image_data = f.read()
        image_b64 = base64.b64encode(image_data).decode("utf-8")
        
        detected_pose, confidence = gemini_pose_info.detect_pose_with_gemini(image_b64)
        
        if detected_pose != "Unknown" and confidence > 0.5:
            print(f"[yoga pose analysis] 🎯 PRIORITY: Gemini 2.5 Pro detected '{detected_pose}' ({confidence:.1%})")
            return detected_pose, confidence
        
        print("[yoga pose analysis] 🔄 Falling back to custom model for pose detection")
        image_pil = Image.open(image_path).convert("RGB")
        image_cv = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
        results = pose_detector.process(cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB))
        
        if results.pose_landmarks and pose_classifier_model:
            row = np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in results.pose_landmarks.landmark]).flatten().reshape(1, -1)
            label = pose_classifier_model.predict(row)[0]
            conf = float(np.max(pose_classifier_model.predict_proba(row)))
            print(f"[yoga pose analysis] ✅ FALLBACK CUSTOM AI DETECTED: '{label}' ({conf:.1%})")
            return label, conf
        
        return "Unknown", 0.0
        
    except Exception as e:
        print(f"[yoga pose analysis] ⚠️ Pose detection error: {e}")
        return "Unknown", 0.0

FACE_IDX = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}  # Face landmarks to exclude
BODY_CONNECTIONS = tuple(
    (a, b) for (a, b) in mp_pose.POSE_CONNECTIONS
    if a not in FACE_IDX and b not in FACE_IDX
)

def draw_sky_blue_skeleton_with_angles(img_bgr: np.ndarray, pose_landmarks, angles: Dict) -> np.ndarray:
    """
    Draw skeleton with sky blue lines, angles (with proper degree symbol), and cloud halos
    """
    
    print("[yoga pose analysis] 🎨 Drawing enhanced sky blue skeleton with angles and cloud halos...")
    
    h, w = img_bgr.shape[:2]
    overlay = img_bgr.copy()
    
    line_color = (255, 123, 0)      # #007BFF (sky blue) in BGR
    joint_color = (255, 123, 0)     # Same sky blue for joint fill
    halo_color = (255, 255, 255)    # White for halo/cloud effect
    angle_color = (0, 255, 255)     # Yellow for angle text
    angle_bg_color = (50, 50, 50)   # Dark background for angle text
    
    line_thickness = 3              # 2-4 pixels
    joint_radius = 5                # 4-6 pixels  
    halo_radius = joint_radius + 12 # 10-15 pixels larger
    
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in pose_landmarks.landmark]
    
    print(f"[yoga pose analysis] Using colors: line={line_color}, joint={joint_color}, halo={halo_color}")
    
    connections_drawn = 0
    for a, b in BODY_CONNECTIONS:
        if a < len(pts) and b < len(pts):
            pa, pb = pts[a], pts[b]
            if (0 <= pa[0] < w and 0 <= pa[1] < h and 
                0 <= pb[0] < w and 0 <= pb[1] < h and
                pose_landmarks.landmark[a].visibility > 0.3 and
                pose_landmarks.landmark[b].visibility > 0.3):
                
                cv2.line(overlay, pa, pb, line_color, line_thickness, lineType=cv2.LINE_AA)
                connections_drawn += 1
    
    print(f"[yoga pose analysis] Drew {connections_drawn} sky blue skeleton lines")
    
    halos_drawn = 0
    for i, (x, y) in enumerate(pts):
        if (i not in FACE_IDX and  # NO FACE LANDMARKS
            0 <= x < w and 0 <= y < h and  # Within bounds
            pose_landmarks.landmark[i].visibility > 0.3):  # Visible enough
            
            for radius_step in range(halo_radius, joint_radius, -2):
                opacity_factor = max(0, (halo_radius - radius_step) / (halo_radius - joint_radius))
                alpha_value = int(127 * opacity_factor)  # 127 = 50% of 255
                
                if alpha_value > 10:  # Only draw if opacity is meaningful
                    halo_overlay = overlay.copy()
                    cv2.circle(halo_overlay, (x, y), radius_step, halo_color, -1, lineType=cv2.LINE_AA)
                    
                    cv2.addWeighted(halo_overlay, alpha_value/255.0, overlay, 1-(alpha_value/255.0), 0, overlay)
            
            halos_drawn += 1
    
    print(f"[yoga pose analysis] Drew {halos_drawn} white cloud halos")
    
    joints_drawn = 0
    for i, (x, y) in enumerate(pts):
        if (i not in FACE_IDX and  # NO FACE LANDMARKS
            0 <= x < w and 0 <= y < h and  # Within bounds
            pose_landmarks.landmark[i].visibility > 0.3):  # Visible enough
            
            cv2.circle(overlay, (x, y), joint_radius, joint_color, -1, lineType=cv2.LINE_AA)
            joints_drawn += 1
    
    print(f"[yoga pose analysis] Drew {joints_drawn} solid blue joint circles")
    
    angles_drawn = 0
    for joint_name, angle_data in angles.items():
        angle_value = angle_data['angle']
        pos = angle_data['position']
        
        x, y = pos
        margin = 60
        if margin < x < w - margin and margin < y < h - margin:
            
            angle_text = f"{angle_value}°"  # Using proper degree symbol
            font_scale = 0.6
            thickness = 2
            
            (text_w, text_h), baseline = cv2.getTextSize(angle_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            
            bg_x1 = x - text_w // 2 - 5
            bg_y1 = y - text_h - 10
            bg_x2 = x + text_w // 2 + 5
            bg_y2 = y + 5
            
            cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), angle_bg_color, -1)
            cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), line_color, 1)
            
            text_x = x - text_w // 2
            text_y = y - 5
            cv2.putText(overlay, angle_text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 
                       font_scale, angle_color, thickness, cv2.LINE_AA)
            
            joint_text = joint_name
            small_font_scale = 0.4
            small_thickness = 1
            (small_w, small_h), _ = cv2.getTextSize(joint_text, cv2.FONT_HERSHEY_SIMPLEX, small_font_scale, small_thickness)
            
            small_text_x = x - small_w // 2
            small_text_y = y + 20
            
            cv2.rectangle(overlay, (small_text_x - 3, small_text_y - small_h - 2), 
                         (small_text_x + small_w + 3, small_text_y + 2), angle_bg_color, -1)
            
            cv2.putText(overlay, joint_text, (small_text_x, small_text_y), cv2.FONT_HERSHEY_SIMPLEX,
                       small_font_scale, (200, 200, 200), small_thickness, cv2.LINE_AA)
            
            angles_drawn += 1
    
    print(f"[yoga pose analysis] 📐 Drew {angles_drawn} angle measurements with proper degree symbols")
    
    alpha_blend = 0.75  # 75% opacity
    blended = cv2.addWeighted(overlay, alpha_blend, img_bgr, 1 - alpha_blend, 0)
    
    print(f"[yoga pose analysis] ✅ Enhanced sky blue skeleton with angles and cloud halos complete!")
    
    return blended

gemini_pose_info = GeminiPoseInfo()
ref_manager = FixedYogaReference(gemini_pose_info)

def analyze_yoga_pose(image_path: str) -> Dict:
    try:
        image_pil = Image.open(image_path).convert("RGB")
        image_cv = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
        h, w = image_cv.shape[:2]

        results = pose_detector.process(cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB))
        if not results.pose_landmarks:
            return {"error": "❌ No pose detected. Please use a clear, full-body image."}

        detected_pose, confidence = detect_pose_with_gemini_priority(image_path)
        if detected_pose == "Unknown":
            return {"error": "❌ Pose detection failed. The AI could not identify the pose."}

        print(f"\n[yoga pose analysis] 🎯 DETECTED POSE: '{detected_pose}' with {confidence:.1%} confidence")

        print("[yoga pose analysis] 📐 Calculating key anatomical angles...")
        measured_angles = get_key_angles(results.pose_landmarks, w, h)

        ideal_angles = get_ideal_angles_for_pose(detected_pose)

        print("[yoga pose analysis] 🎨 Creating enhanced sky blue skeleton with angles and cloud halos...")
        annotated = image_cv.copy()
        annotated = draw_sky_blue_skeleton_with_angles(annotated, results.pose_landmarks, measured_angles)

        annotated_pil = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        buf = io.BytesIO()
        annotated_pil.save(buf, format="JPEG", quality=90)
        annotated_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        buf_orig = io.BytesIO()
        image_pil.save(buf_orig, format="JPEG", quality=90)
        user_image_b64 = base64.b64encode(buf_orig.getvalue()).decode("utf-8")

        print(f"[yoga pose analysis] 🖼️ Getting UNIQUE reference for: '{detected_pose}'")
        ref_b64 = ref_manager.get_reference_image(detected_pose, user_image_b64)

        print(f"[yoga pose analysis] 🤖 Getting comprehensive analysis with mistakes for: '{detected_pose}' using Gemini 2.5 Pro")
        pose_info = gemini_pose_info.get_pose_info_with_mistakes(detected_pose, measured_angles, ideal_angles, user_image_b64)
        
        angle_display = ""
        for joint, data in measured_angles.items():
            actual_angle = data['angle']
            if joint in ideal_angles:
                ideal_range = ideal_angles[joint]
                ideal_value = ideal_range['ideal']
                min_val = ideal_range['min']
                max_val = ideal_range['max']
                
                status_color = "green" if min_val <= actual_angle <= max_val else "orange"
                
                angle_display += f'''
                <li>
                    <strong>{joint}:</strong> 
                    <span style="color: {status_color};">Your: {actual_angle}°</span> vs 
                    <span style="color: #2563eb;">Ideal: {ideal_value}° (Range: {min_val}°-{max_val}°)</span>
                </li>
                '''
            else:
                angle_display += f"<li><strong>{joint}:</strong> Your: {actual_angle}° <em>(No ideal reference)</em></li>"
        
        analysis_html = f"""
        <div class="analysis-section">
            <h2>🧘‍♀️ Enhanced Analysis with Angles & Mistakes (Gemini 2.5 Pro)</h2>
            
            <div class="detection-info">
                <h3>🎯 Detection Results</h3>
                <p><strong>Detected Pose:</strong> {detected_pose}</p>
                <p><strong>Confidence:</strong> {confidence:.0%}</p>
                <p><strong>Detection Method:</strong> Gemini 2.5 Pro Vision (Priority) + Custom AI Fallback</p>
                <p><strong>Visualization:</strong> Sky Blue Lines + Cloud Halos + Solid Joints + Angle Numbers (°)</p>
            </div>
            
            <div class="angle-measurements" style="margin-top: 1rem; padding: 1rem; background: rgba(255, 193, 7, 0.1); border-radius: 8px;">
                <h4>📐 Your Angles vs Ideal Angles</h4>
                <ul style="margin: 0.5rem 0; line-height: 1.6;">
                    {angle_display}
                </ul>
                <p style="font-size: 0.9em; margin-top: 1rem; color: #6b7280;">
                    <span style="color: green;">■</span> Green = Within ideal range | 
                    <span style="color: orange;">■</span> Orange = Needs adjustment
                </p>
            </div>
            
            <div class="pose-details" style="margin-top: 1rem; padding: 1rem; background: rgba(6, 182, 212, 0.1); border-radius: 8px;">
                <h4>📋 Pose Information (Gemini 2.5 Pro)</h4>
                <p><strong>Sanskrit Name:</strong> {pose_info['sanskrit']}</p>
                <p><strong>English Name:</strong> {pose_info['english']}</p>
                <p><strong>Benefits:</strong> {pose_info['benefits']}</p>
                <p><strong>Level:</strong> {pose_info['level']}</p>
                <p><strong>Category:</strong> {pose_info['category']}</p>
                <p><strong>Alignment Score:</strong> {pose_info.get('alignment_score', 'N/A')}</p>
                <p><strong>Precautions:</strong> {pose_info['precautions']}</p>
            </div>
            
            <div class="mistakes-section" style="margin-top: 1rem; padding: 1rem; background: rgba(220, 53, 69, 0.1); border-radius: 8px;">
                <h4>⚠️ Alignment Analysis</h4>
                <p><strong>Issues Found:</strong> {pose_info.get('mistakes_detected', 'No major issues detected')}</p>
            </div>
            
            <div class="corrections-section" style="margin-top: 1rem; padding: 1rem; background: rgba(32, 201, 151, 0.1); border-radius: 8px;">
                <h4>💡 Correction Suggestions</h4>
                <p><strong>How to Improve:</strong> {pose_info.get('corrections', 'Continue practicing with awareness')}</p>
            </div>
        </div>
        """

        return {
            "annotated_user_image_base64": annotated_b64,
            "reference_image_base64": ref_b64,
            "analysis_html": analysis_html,
        }
    except Exception as e:
        print(f"[yoga pose analysis] ❌ Analysis error: {e}")
        return {"error": f"❌ Analysis failed: {str(e)}"}

app = Flask(__name__)

@app.route("/", methods=["GET"])
def index():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="UTF-8" /><meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>yoga pose analysis - Gemini 2.5 Pro Edition</title>
      <style>
        :root { --primary: #4f46e5; --secondary: #06b6d4; --bg: #0f172a; --card: #1e293b; --text: #f8fafc; --radius: 16px; }
        body { font-family: 'Segoe UI', system-ui, sans-serif; background: linear-gradient(135deg, var(--bg) 0%, #1a202c 100%); color: var(--text); margin: 0; }
        .container { max-width: 1200px; margin: 0 auto; padding: 2rem; }
        .header { text-align: center; margin-bottom: 3rem; }
        .header h1 { font-size: 3.5rem; font-weight: 700; background: linear-gradient(135deg, var(--primary), var(--secondary)); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        .header .features { display: flex; justify-content: center; gap: 1rem; margin-top: 1rem; flex-wrap: wrap; }
        .feature { background: rgba(79, 70, 229, 0.1); padding: 0.5rem 1rem; border-radius: 20px; font-size: 0.8rem; }
        .card { background: rgba(30, 41, 59, 0.8); border: 1px solid rgba(148, 163, 184, 0.1); border-radius: var(--radius); overflow: hidden; }
        .card-header h2 { color: var(--primary); font-size: 1.5rem; padding: 1.5rem; margin: 0; background: rgba(79, 70, 229, 0.1); }
        .card-body { padding: 2rem; }
        .upload-zone { border: 3px dashed var(--primary); border-radius: 12px; padding: 3rem 2rem; text-align: center; cursor: pointer; background: rgba(79, 70, 229, 0.05); transition: all 0.3s; }
        .upload-zone:hover { border-color: var(--secondary); }
        .preview img { max-width: 100%; max-height: 300px; border-radius: 12px; }
        .btn { padding: 0.75rem 2rem; border: none; border-radius: 8px; font-weight: 600; cursor: pointer; background: linear-gradient(135deg, var(--primary), var(--secondary)); color: white; }
        .btn:disabled { opacity: 0.6; cursor: not-allowed; }
        .overlay { position: fixed; inset: 0; background: rgba(15, 23, 42, 0.8); backdrop-filter: blur(8px); display: none; align-items: center; justify-content: center; z-index: 9999; }
        .loading-card { background: var(--card); padding: 3rem; border-radius: var(--radius); text-align: center; }
        .spinner { width: 3rem; height: 3rem; border: 4px solid rgba(79, 70, 229, 0.3); border-top-color: var(--primary); border-radius: 50%; margin: 0 auto 1rem; animation: spin 1s linear infinite; }
        @keyframes spin { to { transform: rotate(360deg); } }
      </style>
    </head>
    <body>
      <div class="container">
        <header class="header">
          <h1>yoga pose analysis 2.5 Pro</h1>
          <div class="features">
            <span class="feature">🤖 Gemini 2.5 Pro Vision</span>
            <span class="feature">🔵 Sky Blue Skeleton</span>
            <span class="feature">☁️ Cloud Halos</span>
            <span class="feature">📐 Degrees Symbol (°)</span>
            <span class="feature">⚖️ Ideal vs Actual</span>
            <span class="feature">⚠️ Mistake Detection</span>
            <span class="feature">💡 Corrections</span>
            <span class="feature">🖼️ AI-Enhanced Refs</span>
          </div>
        </header>
        
        <div class="card">
          <div class="card-header"><h2>📸 Upload Yoga Pose - Gemini 2.5 Pro Edition</h2></div>
          <div class="card-body">
            <form id="uploadForm" action="/analyze" method="post" enctype="multipart/form-data">
              <div id="dropzone" class="upload-zone">
                <h3>🎯 Drop your image - Powered by Gemini 2.5 Pro</h3>
                <p>Advanced pose detection + vision-enhanced analysis & references!</p>
                <input id="fileInput" name="file" type="file" accept="image/*" style="display:none" />
                <div class="preview" id="preview"></div>
              </div>
              <div style="text-align:center; margin-top:1.5rem;">
                <button id="analyzeBtn" type="submit" class="btn" disabled>🤖 Analyze with Gemini 2.5 Pro</button>
              </div>
            </form>
          </div>
        </div>
      </div>
      
      <div class="overlay" id="overlay">
        <div class="loading-card">
          <div class="spinner"></div>
          <h3>🎯 Analyzing with Gemini 2.5 Pro...</h3>
          <p>Using advanced vision for pose detection and corrections</p>
        </div>
      </div>
      
      <script>
        const dz=document.getElementById('dropzone'),fi=document.getElementById('fileInput'),pr=document.getElementById('preview'),ab=document.getElementById('analyzeBtn'),fo=document.getElementById('uploadForm');
        dz.onclick=()=>fi.click();
        fi.onchange=e=>handle(e.target.files);
        dz.ondrop=e=>{e.preventDefault();handle(e.dataTransfer.files);};
        ['dragover','dragenter'].forEach(ev=>dz.addEventListener(ev,e=>{e.preventDefault();dz.style.borderColor='var(--secondary)';}));
        ['dragleave','drop'].forEach(ev=>dz.addEventListener(ev,e=>{e.preventDefault();dz.style.borderColor='var(--primary)';}));
        
        function handle(fs){
          if(fs.length){
            const f=fs[0];
            if(f.type.startsWith('image/')){
              pr.innerHTML=`<img src="${URL.createObjectURL(f)}" alt="Preview">`;
              ab.disabled=false;
            }
          }
        }
        
        fo.onsubmit=()=>document.getElementById('overlay').style.display='flex';
      </script>
    </body>
    </html>
    """

@app.route("/analyze", methods=["POST"])
def analyze_pose_route():
    file = request.files.get("file")
    if not file or not file.filename:
        return "No file selected", 400

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
        file.save(tmp_file.name)
        tmp_path = tmp_file.name

    try:
        analysis = analyze_yoga_pose(tmp_path)
        if "error" in analysis:
            return f'<html><body style="font-family: system-ui; padding: 2rem; background: #0f172a; color: white;"><h1>❌ Error</h1><p>{analysis["error"]}</p><a href="/" style="color: #06b6d4;">← Try Again</a></body></html>'

        html_template = """
        <!DOCTYPE html>
        <html lang="en">
        <head>
          <meta charset="UTF-8" /><title>yoga pose analysis Gemini 2.5 Pro Analysis</title>
          <style>
            :root { --primary: #4f46e5; --secondary: #06b6d4; --bg: #0f172a; --card: #1e293b; --text: #f8fafc; }
            body { font-family: 'Segoe UI', sans-serif; background: linear-gradient(135deg, var(--bg) 0%, #1a202c 100%); color: var(--text); margin: 0; line-height: 1.6; }
            .container { max-width: 1400px; margin: 0 auto; padding: 2rem; }
            .header { text-align: center; margin-bottom: 2rem; }
            .header h1 { background: linear-gradient(135deg, var(--primary), var(--secondary)); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
            .grid { display: grid; gap: 2rem; grid-template-columns: 1fr; } 
            @media(min-width: 1024px) { .grid { grid-template-columns: 1fr 1fr; } }
            .card { background: rgba(30, 41, 59, 0.8); border: 1px solid rgba(148, 163, 184, 0.1); border-radius: 16px; overflow: hidden; }
            .card h2 { padding: 1.5rem; margin: 0; background: rgba(79, 70, 229, 0.15); font-size: 1.25rem; }
            .card-body { padding: 1.5rem; } 
            .card-body img { width: 100%; border-radius: 12px; }
            .analysis-section { grid-column: 1 / -1; } 
            .detection-info { padding: 1.5rem; background: rgba(79, 70, 229, 0.05); border-radius: 12px; margin-bottom: 1rem; }
            .angle-measurements { padding: 1rem; background: rgba(255, 193, 7, 0.1); border-radius: 8px; margin-bottom: 1rem; }
            .pose-details { padding: 1rem; background: rgba(6, 182, 212, 0.1); border-radius: 8px; margin-bottom: 1rem; }
            .mistakes-section { padding: 1rem; background: rgba(220, 53, 69, 0.1); border-radius: 8px; margin-bottom: 1rem; }
            .corrections-section { padding: 1rem; background: rgba(32, 201, 151, 0.1); border-radius: 8px; }
            .back-btn { display: inline-block; padding: 0.75rem 2rem; background: linear-gradient(135deg, var(--primary), var(--secondary)); color: white; text-decoration: none; border-radius: 8px; }
            ul { padding-left: 1.5rem; }
            li { margin-bottom: 0.5rem; }
          </style>
        </head>
        <body>
          <div class="container">
            <header class="header">
              <h1>🎯 Gemini 2.5 Pro Analysis Complete!</h1>
              <p>Advanced vision-powered pose detection + enhanced references</p>
            </header>
            
            <div class="grid">
              <div class="card">
                <div class="card-header"><h2>📐 Sky Blue Skeleton + Fixed Degrees (°)</h2></div>
                <div class="card-body"><img src="data:image/jpeg;base64,{{annotated_user_image_base64}}" alt="Enhanced Skeleton with Fixed Angles" /></div>
              </div>
              
              <div class="card">
                <div class="card-header"><h2>🎯 AI-Enhanced Reference Image</h2></div>
                <div class="card-body"><img src="data:image/jpeg;base64,{{reference_image_base64}}" alt="AI-Enhanced Reference" /></div>
              </div>
              
              <div class="card analysis-section">
                {{analysis_html}}
              </div>
            </div>
            
            <div style="text-align:center; margin-top:2rem;">
              <a href="/" class="back-btn">🔄 Test Another Pose</a>
            </div>
          </div>
        </body>
        </html>
        """
        return (html_template
                .replace('{{annotated_user_image_base64}}', analysis["annotated_user_image_base64"])
                .replace('{{reference_image_base64}}', analysis["reference_image_base64"])
                .replace('{{analysis_html}}', analysis["analysis_html"]))
    finally:
        os.unlink(tmp_path)

if __name__ == "__main__":
    port = 8000

    
    if os.environ.get("WERKZEUG_RUN_MAIN") != "true":
        import webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    
    app.run(host="0.0.0.0", port=port, debug=False)