"""
VLM-based legend matching module
Matches converted_datapoints line-x with original image legend using Vision Language Model
"""
import os
import json
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import base64
import requests
from PIL import Image
import io


def encode_image_to_base64(image_path: str) -> str:
    """Encode image to base64 string"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def concatenate_images_horizontally(img1_path: str, img2_path: str, output_path: str, gap: int = 20) -> str:
    """
    Concatenate two images horizontally with a gap
    
    Args:
        img1_path: Path to first image (original chart)
        img2_path: Path to second image (converted datapoints visualization)
        output_path: Path to save concatenated image
        gap: Gap between images in pixels
        
    Returns:
        Path to concatenated image
    """
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    
    if img1 is None:
        raise ValueError(f"Cannot read image: {img1_path}")
    if img2 is None:
        raise ValueError(f"Cannot read image: {img2_path}")
    
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    
    # Resize to same height if needed
    if h1 != h2:
        scale = min(h1 / h2, h2 / h1)
        if h1 < h2:
            new_h, new_w = h1, int(w2 * scale)
            img2 = cv2.resize(img2, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            new_h, new_w = h2, int(w1 * scale)
            img1 = cv2.resize(img1, (new_w, new_h), interpolation=cv2.INTER_AREA)
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
    
    # Create concatenated image
    total_width = w1 + gap + w2
    concatenated = np.zeros((h1, total_width, 3), dtype=np.uint8)
    
    concatenated[:, :w1] = img1
    concatenated[:, w1 + gap:] = img2
    
    cv2.imwrite(output_path, concatenated)
    return output_path


def load_converted_data(data_json_path: str) -> Dict[str, List[Dict]]:
    """Load converted datapoints JSON file"""
    with open(data_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def call_vlm_api(image_path: str, prompt: str, api_key: Optional[str] = None, 
                 model: str = "qwen/qwen3-vl-8b-instruct", base_url: Optional[str] = None,
                 http_referer: Optional[str] = None, site_url: Optional[str] = None) -> str:
    """
    Call VLM API via OpenRouter to analyze image
    
    Args:
        image_path: Path to image
        prompt: Prompt for VLM
        api_key: API key (if None, uses default key)
        model: Model name (default: "qwen/qwen3-vl-8b-instruct")
        base_url: Custom API base URL (defaults to OpenRouter)
        http_referer: HTTP Referer header (for OpenRouter)
        site_url: Site URL header (for OpenRouter)
        
    Returns:
        Response text from VLM
    """
    if api_key is None:
        api_key = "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"
    
    base64_image = encode_image_to_base64(image_path)
    
    url = base_url or "https://openrouter.ai/api/v1/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": http_referer or "https://github.com/your-repo",  # OpenRouter requires this
        "X-Title": site_url or "Chart Legend Matcher"  # OpenRouter requires this
    }
    
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{base64_image}"
                        }
                    }
                ]
            }
        ],
        "max_tokens": 2000
    }
    
    response = requests.post(url, headers=headers, json=payload, timeout=60)
    response.raise_for_status()
    
    result = response.json()
    return result["choices"][0]["message"]["content"]


def parse_vlm_response(response_text: str, line_keys: List[str]) -> Dict:
    """
    Parse VLM response to extract legend matching, x_label and y_label
    
    Args:
        response_text: VLM response text (should be JSON format)
        line_keys: List of line keys from data.json (e.g., ["line_0", "line_1"])
        
    Returns:
        Dict with "legends" (mapping line_key to legend text), "x_label", and "y_label"
    """
    try:
        # Try to extract JSON from response
        response_text = response_text.strip()
        
        # Remove markdown code blocks if present
        if "```json" in response_text:
            start = response_text.find("```json") + 7
            end = response_text.find("```", start)
            response_text = response_text[start:end].strip()
        elif "```" in response_text:
            start = response_text.find("```") + 3
            end = response_text.find("```", start)
            response_text = response_text[start:end].strip()
        
        result = json.loads(response_text)
        
        # Validate structure
        if not isinstance(result, dict):
            raise ValueError("Response is not a dictionary")
        
        # Handle both old format (just legends) and new format (with x_label, y_label)
        parsed_result = {
            "legends": {},
            "x_label": result.get("x_label", ""),
            "y_label": result.get("y_label", "")
        }
        
        # Extract legends - check if they're at top level or in "legends" key
        if "legends" in result:
            parsed_result["legends"] = result["legends"]
        else:
            # Old format: legends are at top level
            for key in line_keys:
                if key in result:
                    parsed_result["legends"][key] = result[key]
        
        return parsed_result
        
    except json.JSONDecodeError as e:
        print(f"⚠️  Failed to parse JSON from VLM response: {e}")
        print(f"Response text: {response_text[:500]}")
        # Fallback: return empty dict
        return {"legends": {}, "x_label": "", "y_label": ""}


def match_legends_with_vlm(
    original_image_path: str,
    converted_plot_path: str,
    data_json_path: str,
    output_dir: str,
    api_key: Optional[str] = None,
    model: str = "qwen/qwen3-vl-8b-instruct",
    base_url: Optional[str] = None,
    http_referer: Optional[str] = None,
    site_url: Optional[str] = None
) -> Dict:
    """
    Match converted datapoints line-x with original image legend using VLM
    
    Args:
        original_image_path: Path to original chart image
        converted_plot_path: Path to converted datapoints visualization (plot.png)
        data_json_path: Path to converted datapoints data.json
        output_dir: Directory to save intermediate files
        api_key: API key for VLM
        model: VLM model name
        base_url: Custom API base URL
        
    Returns:
        Dict with "legends" (mapping line_key to legend text), "x_label", and "y_label"
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Step 1: Load converted data to get line keys
    converted_data = load_converted_data(data_json_path)
    line_keys = list(converted_data.keys())
    
    print(f"  📊 Found {len(line_keys)} lines in converted data: {line_keys}")
    
    # Step 2: Concatenate original image and converted plot
    concatenated_path = os.path.join(output_dir, "concatenated_for_vlm.png")
    concatenate_images_horizontally(
        original_image_path,
        converted_plot_path,
        concatenated_path,
        gap=20
    )
    print(f"  ✅ Concatenated images saved to: {concatenated_path}")
    
    # Step 3: Prepare prompt for VLM
    line_keys_str = ", ".join(line_keys)
    prompt = f"""You are analyzing a scientific chart. The image shows:
1. Left side: Original chart with multiple curves, legend, and axis labels
2. Right side: Extracted curves visualization with labels {line_keys_str}

IMPORTANT: Match curves based on their POSITION and SHAPE, NOT by reading legend text.

For each curve in the visualization (line_0, line_1, etc.), find its corresponding curve in the original chart by comparing:
- Curve position (where the curve is located in the plot area)
- Curve shape (the pattern and trajectory of the curve)
- Curve relative position to other curves
- Curve trend (increasing, decreasing, peaks, etc.)

Then, after identifying the matching curve in the original chart, extract:
1. The corresponding legend text for that curve from the original chart's legend
2. The X-axis label (what the X-axis represents)
3. The Y-axis label (what the Y-axis represents)

Output a JSON object with the following format:
{{
    "legends": {{
        "line_0": "legend text from original chart",
        "line_1": "legend text from original chart",
        ...
    }},
    "x_label": "X-axis label text from original chart",
    "y_label": "Y-axis label text from original chart"
}}

Match curves visually by their characteristics, then extract the legend text and axis labels. If you cannot match a curve, use "unknown" as the value. Extract axis labels from the axis titles in the original chart."""
    
    # Step 4: Call VLM API
    print(f"  🤖 Calling VLM API ({model})...")
    try:
        response_text = call_vlm_api(
            concatenated_path,
            prompt,
            api_key=api_key,
            model=model,
            base_url=base_url,
            http_referer=http_referer,
            site_url=site_url
        )
        
        # Step 5: Parse response
        parsed_result = parse_vlm_response(response_text, line_keys)
        legends = parsed_result.get("legends", {})
        x_label = parsed_result.get("x_label", "")
        y_label = parsed_result.get("y_label", "")
        
        print(f"  ✅ VLM matching completed")
        print(f"     Matched {len(legends)} lines")
        for line_key, legend in legends.items():
            print(f"       {line_key}: {legend}")
        print(f"     X-axis label: {x_label if x_label else '(not found)'}")
        print(f"     Y-axis label: {y_label if y_label else '(not found)'}")
        
        # Save result
        result_path = os.path.join(output_dir, "vlm_legend_matching.json")
        with open(result_path, 'w', encoding='utf-8') as f:
            json.dump(parsed_result, f, indent=2, ensure_ascii=False)
        print(f"  💾 Result saved to: {result_path}")
        
        return parsed_result
        
    except Exception as e:
        print(f"  ❌ VLM API call failed: {e}")
        import traceback
        traceback.print_exc()
        return {}


def update_data_json_with_legends(
    data_json_path: str,
    vlm_result: Dict,
    output_json_path: str
) -> None:
    """
    Update data.json with matched legend information and axis labels
    
    Args:
        data_json_path: Path to original data.json
        vlm_result: Dict with "legends", "x_label", "y_label"
        output_json_path: Path to save updated JSON
    """
    with open(data_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    legends = vlm_result.get("legends", {})
    x_label = vlm_result.get("x_label", "")
    y_label = vlm_result.get("y_label", "")
    
    # Create structured output
    output_data = {
        "x_label": x_label,
        "y_label": y_label,
        "lines": []
    }
    
    for line_key, points in data.items():
        legend_text = legends.get(line_key, "unknown")
        output_data["lines"].append({
            "line_id": line_key,
            "legend": legend_text,
            "data_points": points
        })
    
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"  ✅ Updated JSON saved to: {output_json_path}")


def process_single_chart_with_vlm(
    original_image_path: str,
    output_dir: str,
    api_key: Optional[str] = None,
    model: str = "qwen/qwen3-vl-8b-instruct",
    base_url: Optional[str] = None,
    http_referer: Optional[str] = None,
    site_url: Optional[str] = None
) -> Dict[str, str]:
    """
    Process a single chart with VLM legend matching
    
    Args:
        original_image_path: Path to original chart image
        output_dir: Output directory (should contain converted_datapoints/)
        api_key: OpenRouter API key (default: hardcoded key)
        model: VLM model name (default: "qwen/qwen3-vl-8b-instruct")
        base_url: Custom API base URL (defaults to OpenRouter)
        http_referer: HTTP Referer header for OpenRouter
        site_url: Site URL header for OpenRouter
        
    Returns:
        Dict with "legends", "x_label", and "y_label"
    """
    converted_dir = os.path.join(output_dir, "converted_datapoints")
    converted_plot_path = os.path.join(converted_dir, "plot.png")
    data_json_path = os.path.join(converted_dir, "data.json")
    
    # Check if required files exist
    if not os.path.exists(converted_plot_path):
        raise FileNotFoundError(f"Converted plot not found: {converted_plot_path}")
    if not os.path.exists(data_json_path):
        raise FileNotFoundError(f"Data JSON not found: {data_json_path}")
    
    # Create VLM output directory
    vlm_output_dir = os.path.join(output_dir, "vlm_matching")
    
    # Match legends
    vlm_result = match_legends_with_vlm(
        original_image_path=original_image_path,
        converted_plot_path=converted_plot_path,
        data_json_path=data_json_path,
        output_dir=vlm_output_dir,
        api_key=api_key,
        model=model,
        base_url=base_url,
        http_referer=http_referer,
        site_url=site_url
    )
    
    # Update data.json with legends and axis labels
    if vlm_result and vlm_result.get("legends"):
        updated_json_path = os.path.join(converted_dir, "data_with_legends.json")
        update_data_json_with_legends(
            data_json_path,
            vlm_result,
            updated_json_path
        )
    
    return vlm_result

