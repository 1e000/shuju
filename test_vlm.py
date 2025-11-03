#!/usr/bin/env python3
"""
Test script for VLM legend matcher
"""
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from plextract.vlm_legend_matcher import process_single_chart_with_vlm

# Test with an existing output directory
test_output_dir = "/root/autodl-tmp/extract-line-chart-data-main/output_results/run_AaAAAAAAAAAAA/10.1007-s11661-008-9649-4_Fig.6_(a)"

# Try to find the original image
# Check input_images directory first
input_dir = "/root/autodl-tmp/extract-line-chart-data-main/input_images"
possible_names = [
    "10.1007-s11661-008-9649-4_Fig.6_(a).png",
    "10.1007-s11661-008-9649-4_Fig.6_(a).jpg",
    "10.1007-s11661-008-9649-4_Fig.6_(a).PNG",
    "10.1007-s11661-008-9649-4_Fig.6_(a).JPG",
]

original_image_path = None
for name in possible_names:
    test_path = os.path.join(input_dir, name)
    if os.path.exists(test_path):
        original_image_path = test_path
        break

# If not found in input_images, check other possible locations
if not original_image_path:
    # Try to find any image with similar name
    import glob
    search_patterns = [
        "/root/autodl-tmp/extract-line-chart-data-main/input_images*/**/*9649-4*Fig.6*a*",
        "/root/autodl-tmp/extract-line-chart-data-main/**/*9649-4*Fig.6*a*.png",
        "/root/autodl-tmp/extract-line-chart-data-main/**/*9649-4*Fig.6*a*.jpg",
    ]
    
    for pattern in search_patterns:
        matches = glob.glob(pattern, recursive=True)
        if matches:
            original_image_path = matches[0]
            break

if not original_image_path:
    print("❌ Could not find original image file")
    print("   Please provide the path to the original image")
    print(f"   Looking in: {input_dir}")
    sys.exit(1)

print(f"📁 Original image: {original_image_path}")
print(f"📁 Output directory: {test_output_dir}")
print()

# Check required files
converted_dir = os.path.join(test_output_dir, "converted_datapoints")
plot_path = os.path.join(converted_dir, "plot.png")
data_json_path = os.path.join(converted_dir, "data.json")

if not os.path.exists(plot_path):
    print(f"❌ Converted plot not found: {plot_path}")
    sys.exit(1)

if not os.path.exists(data_json_path):
    print(f"❌ Data JSON not found: {data_json_path}")
    sys.exit(1)

print("✅ All required files found")
print()

# Run VLM matching
try:
    print("🚀 Starting VLM legend matching...")
    result = process_single_chart_with_vlm(
        original_image_path=original_image_path,
        output_dir=test_output_dir
    )
    
    print()
    print("=" * 60)
    print("✅ VLM Matching Result:")
    print("=" * 60)
    for line_key, legend in result.items():
        print(f"  {line_key}: {legend}")
    print()
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

