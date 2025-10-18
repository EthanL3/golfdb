# Golf Swing Analysis Guide

## Quick Start

1. **Install dependencies and setup:**
```bash
pipx install uv
# Or if not using pipx: curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
source .venv/bin/activate
```

2. **Download Pre-trained Model**
   - Download from: https://drive.google.com/file/d/1MBIDwHSM8OKRbxS8YfyRLnUBAdt0nupW/view?usp=sharing
   - Create a `models/` directory: `mkdir models`
   - Place `swingnet_1800.pth.tar` in the `models/` folder
   - See [README.md](./README.md) for more info

3. **Prepare Your Video**
   - **Crop** your video to focus on the golfer (remove background)
   - **Trim** to show only one complete swing (address to finish)
   - Save as MP4 format
   - Tools to help:
     - Crop: https://ezgif.com/crop-video
     - Cut: https://online-video-cutter.com/

## Usage Options

### Option 1: Basic Analysis (Recommended)
Get detailed swing analysis with timing, tempo, and feedback:
```bash
python analyze_swing.py -p your_swing.mp4
```

### Option 2: Save Event Frame Images
Save images of each detected swing event for review:
```bash
python analyze_swing.py -p your_swing.mp4 --save-images
```

Images saved to `swing_analysis/` folder by default.

### Option 3: Interactive Display
View each event frame interactively (press any key to advance):
```bash
python analyze_swing.py -p your_swing.mp4 --show-frames
```

### Option 4: Full Analysis with Everything
```bash
python analyze_swing.py -p your_swing.mp4 --save-images --show-frames -o my_analysis
```

### Option 5: Original Simple Test
Use the original script for basic event detection:
```bash
python test_video.py -p your_swing.mp4
```

## Understanding the Results

### The 8 Golf Swing Events

The model detects these key positions in your swing:

1. **Address** - Setup position before starting the swing
2. **Toe-up** - Club shaft parallel to ground during takeaway
3. **Mid-backswing** - Arms parallel to ground going back
4. **Top** - Top of the backswing
5. **Mid-downswing** - Arms parallel coming down
6. **Impact** - Moment of ball contact
7. **Mid-follow-through** - Shaft parallel after impact
8. **Finish** - Final balanced position

### Confidence Scores

**What they mean:**
- **0.85 - 1.00**: Excellent - Very clear, well-defined position
- **0.70 - 0.84**: Good - Clear position
- **0.50 - 0.69**: Moderate - Position is present but could be clearer
- **Below 0.50**: Low - Position unclear or inconsistent

**High confidence = Better swing consistency**

### Tempo Ratio

The ratio of backswing frames to downswing frames:

- **3:1** - Professional standard (most pros)
- **2.5:1 - 3.5:1** - Excellent range
- **2:1 - 4:1** - Good range
- **Outside 2-4:1** - May indicate rushed or too slow tempo

### Swing Timing Benchmarks

**Total swing duration:**
- **Fast**: < 1.5 seconds
- **Average**: 1.5 - 2.5 seconds
- **Slow**: > 2.5 seconds

**Downswing:**
- **Fast**: < 0.2 seconds (may sacrifice control)
- **Average**: 0.25 - 0.35 seconds
- **Slow**: > 0.4 seconds (may decelerate)

## Interpreting Your Results

### Signs of a Good Swing

- High confidence scores (> 0.7) across all events
- Tempo ratio between 2.5:1 and 3.5:1
- Clear, distinct Impact position (confidence > 0.75)
- Total swing time 1.5-2.5 seconds
- Smooth event progression

### Common Issues & Fixes

**Low Impact Confidence (<0.6)**
- Problem: Inconsistent contact point
- Fix: Focus on hitting the same spot repeatedly, practice with impact tape

**Low Top Confidence (<0.6)**
- Problem: No clear pause at the top
- Fix: Practice pausing at the top of your backswing

**Low Finish Confidence (<0.6)**
- Problem: Losing balance or not holding finish
- Fix: Hold your finish position for 3+ seconds on each swing

**Poor Tempo Ratio (<2:1 or >4:1)**
- Problem: Backswing too fast/slow relative to downswing
- Fix: Use a metronome or count during your swing

**Very Fast Downswing (<0.2s)**
- Problem: Rushing transition, may lose control
- Fix: Practice smooth transition from top to impact


## Comparing Multiple Swings

To track your progress:

1. Analyze multiple swings and save the images:
   ```bash
   python analyze_swing.py -p swing1.mp4 --save-images -o analysis_jan
   python analyze_swing.py -p swing2.mp4 --save-images -o analysis_feb
   ```

2. Compare:
   - Average confidence scores
   - Tempo ratios
   - Event frame images side-by-side

3. Look for improvements in:
   - Increasing confidence scores
   - More consistent tempo
   - Clearer key positions

## Tips for Best Results

1. **Video Quality**
   - Record at 30 fps minimum (60 fps ideal)
   - Good lighting
   - Stable camera (use tripod)
   - Golfer fills most of the frame

2. **Camera Angle**
   - Face-on (front view) or down-the-line works best
   - Keep camera at waist height
   - Full body visible from address to finish

3. **Video Preparation**
   - Crop to remove excess background
   - Trim to exactly one swing (start at address, end at finish)
   - Keep video under 5 seconds for best results

4. **Multiple Swings**
   - Analyze 5-10 swings to see patterns
   - Compare driver vs. iron swings
   - Track progress over time

## Troubleshooting

**"Model weights not found"**
- Download the model from the link above
- Ensure it's named `swingnet_1800.pth.tar`
- Place in `models/` folder

**Low confidence on all events**
- Video may be too long or too short
- Swing may not be clearly visible
- Try re-cropping with golfer larger in frame

**Wrong events detected**
- Video may not be trimmed properly (contains multiple swings)
- Ensure video starts at address and ends at finish
- Re-cut video to show only one complete swing

**Script crashes on GPU**
- Model will automatically use CPU if CUDA unavailable
- This is normal and will work fine (just slower)

