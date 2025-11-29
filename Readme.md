# yoga pose analysis


Simple yoga pose analysis web app (Gemini 2.5 Pro priority)

Purpose
- Analyze a yoga pose image, draw an enhanced skeleton with angles, and provide alignment suggestions.

Quick Start
1. (Optional) create a virtual environment and install requirements:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Sample image

- A sample input image is available at `./sample.jpeg` in the repository root. Use that file as a quick test input.

3. Run the app:

```bash
python yoga_analysis.py
```

Input
- `./sample.jpeg` (repo root) is provided as a sample input image — or use your own full-body yoga image.

Output (goal / sample output)
![Sample Yoga Pose](./sample.jpeg)

- The app returns a results page with three main items:
  - `annotated_user_image_base64`: base64 JPEG of the user image annotated with the sky-blue skeleton, joint halos, and angle labels.
  - `reference_image_base64`: base64 JPEG of a unique AI-enhanced reference image for the detected pose.
  - `analysis_html`: an HTML block with pose name, confidence, angle-by-angle comparison (Your vs Ideal), detected mistakes, and correction suggestions.
