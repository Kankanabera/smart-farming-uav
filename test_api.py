"""
API Test Script — POST /predict
Tests the FastAPI plant disease endpoint by sending a real image.
"""

import requests
import json
import sys
import os

# ──────────────────────────────────────────────────────────────
# CONFIGURATION — Edit these before running
# ──────────────────────────────────────────────────────────────
API_URL    = "http://127.0.0.1:8000/predict"   # Change to your server IP if testing from mobile
IMAGE_PATH = r"C:\Desktop\minor project\dataset_binary\Diseased\Apple___Apple_scab_image (1).JPG"
LATITUDE   = 20.2961   # Optional GPS
LONGITUDE  = 85.8245   # Optional GPS


def test_api(image_path: str):
    """
    Sends an image to the /predict endpoint and prints the result.
    """
    # Check the image file exists
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        print("   Please update IMAGE_PATH in this script.")
        sys.exit(1)

    print(f"\n📤 Sending image: {os.path.basename(image_path)}")
    print(f"   Server URL   : {API_URL}\n")

    try:
        # Open image and send as multipart/form-data
        with open(image_path, "rb") as img_file:
            response = requests.post(
                url=API_URL,
                files={
                    "file": (os.path.basename(image_path), img_file, "image/jpeg")
                },
                data={
                    "latitude":  str(LATITUDE),
                    "longitude": str(LONGITUDE)
                },
                timeout=30  # Wait maximum 30 seconds
            )

        # Check HTTP status
        if response.status_code != 200:
            print(f"❌ Server returned HTTP {response.status_code}")
            print(response.text)
            return

        # Parse and display JSON response
        result = response.json()
        print_result(result)

    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to server.")
        print("   Make sure uvicorn is running:")
        print("   uvicorn main:app --host 0.0.0.0 --port 8000 --reload")
    except requests.exceptions.Timeout:
        print("❌ Request timed out. Server might still be loading the model.")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")


def print_result(result: dict):
    """
    Prints the API response in a clean, readable format.
    """
    print("=" * 45)
    print("        🌿 PREDICTION RESULT")
    print("=" * 45)

    status = result.get("status", "Unknown")

    # Choose icon based on status
    icon = "✅" if status == "Healthy" else ("⚠️" if status == "Diseased" else "❓")

    print(f"  {icon}  Status     : {status}")
    print(f"  🌱  Plant      : {result.get('plant',    'N/A')}")
    print(f"  🦠  Disease    : {result.get('disease',  'N/A')}")
    print(f"  📊  Confidence : {result.get('confidence', 0) * 100:.1f}%")
    print(f"  📋  Decision   : {result.get('decision',  'N/A')}")

    lat = result.get('latitude',  0)
    lng = result.get('longitude', 0)
    if lat or lng:
        print(f"  📍  Location   : {lat:.5f}°, {lng:.5f}°")

    # Print errors if any
    if "error" in result:
        print(f"\n  ❌ Error: {result['error']}")

    print("=" * 45)
    print("\n📦 Raw JSON response:")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    # Allow passing image path as command-line argument
    # Example: python test_api.py path/to/image.jpg
    if len(sys.argv) > 1:
        test_api(sys.argv[1])
    else:
        test_api(IMAGE_PATH)
