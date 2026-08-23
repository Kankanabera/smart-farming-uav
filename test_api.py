"""
API Test Script — POST /predict
Tests the FastAPI plant disease endpoint by sending a real image.
"""

import json
import os
import sys
import requests

# ──────────────────────────────────────────────────────────────
# CONFIGURATION — Edit these before running
# ──────────────────────────────────────────────────────────────
API_URL = "http://127.0.0.1:8000/predict"  # Change to your server IP if testing from mobile
IMAGE_PATH = r"C:\Desktop\minor project\minor project\dataset\test\Rose___Black Spot\Black Spot (99).jpg"
LATITUDE = 20.2961  # Optional GPS
LONGITUDE = 85.8245  # Optional GPS


def test_api(image_path: str):
    """
    Sends an image to the /predict endpoint and prints the result.
    """
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        print("   Please update IMAGE_PATH in this script.")
        sys.exit(1)

    print(f"\n📤 Sending image: {os.path.basename(image_path)}")
    print(f"   Server URL   : {API_URL}\n")

    try:
        with open(image_path, "rb") as img_file:
            response = requests.post(
                url=API_URL,
                files={"file": (os.path.basename(image_path), img_file, "image/jpeg")},
                data={
                    "latitude": str(LATITUDE),
                    "longitude": str(LONGITUDE),
                },
                timeout=30,  # Wait maximum 30 seconds
            )

        if response.status_code != 200:
            print(f"❌ Server returned HTTP status {response.status_code}")
            print(response.text)
            return

        result = response.json()
        print_result(result)

    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to server.")
        print("   Make sure uvicorn is running:")
        print("   uvicorn main:app --host 0.0.0.0 --port 8000 --reload")
    except requests.exceptions.Timeout:
        print("❌ Request timed out. Server might still be loading the model or processing the request.")
    except requests.exceptions.RequestException as e:
        print(f"❌ HTTP Request error: {e}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")


def print_result(result: dict):
    """
    Prints the API response in a clean, readable format.
    """
    print("=" * 60)
    print("        🌿 PREDICTION & AI ADVISORY RESULT")
    print("=" * 60)

    status = result.get("status", "Unknown")
    icon = "✅" if status == "Healthy" else ("⚠️" if status == "Diseased" else "❓")

    print(f"  {icon}  Status     : {status}")
    print(f"  🌱  Plant      : {result.get('plant', 'N/A')}")
    print(f"  🦠  Disease    : {result.get('disease', 'N/A')}")
    confidence = result.get("confidence", 0.0)
    print(f"  📊  Confidence : {confidence * 100:.1f}%")
    print(f"  📋  Decision   : {result.get('decision', 'N/A')}")

    # Display GPS coordinates ONLY if present in the response dictionary
    if "latitude" in result or "longitude" in result:
        lat = result.get("latitude")
        lng = result.get("longitude")
        lat_str = f"{lat:.5f}°" if lat is not None else "N/A"
        lng_str = f"{lng:.5f}°" if lng is not None else "N/A"
        print(f"  📍  Location   : {lat_str}, {lng_str}")

    # Parse and print structured treatment dictionary if present
    treatment = result.get("treatment")
    if isinstance(treatment, dict):
        print("\n" + "─" * 60)
        print("  💡 AI ADVISORY & TREATMENT RECOMMENDATIONS")
        print("─" * 60)
        print(f"  🚨 Immediate Action : {treatment.get('immediate_action', 'N/A')}")
        print(f"  🌿 Organic Remedy   : {treatment.get('organic_remedy', 'N/A')}")
        print(f"  🧪 Chemical Control : {treatment.get('chemical_control', 'N/A')}")
        print(f"  🛡️  Prevention       : {treatment.get('prevention', 'N/A')}")

    if "error" in result:
        print(f"\n  ❌ Error: {result['error']}")

    print("=" * 60)
    print("\n📦 Raw JSON response:")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        test_api(sys.argv[1])
    else:
        test_api(IMAGE_PATH)
