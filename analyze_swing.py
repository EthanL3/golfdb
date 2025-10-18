"""
Enhanced swing analysis script that provides detailed feedback on your golf swing
"""
import argparse
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from eval import ToTensor, Normalize
from model import EventDetector
import numpy as np
import torch.nn.functional as F
import os

event_names = {
    0: 'Address',
    1: 'Toe-up',
    2: 'Mid-backswing (arm parallel)',
    3: 'Top',
    4: 'Mid-downswing (arm parallel)',
    5: 'Impact',
    6: 'Mid-follow-through (shaft parallel)',
    7: 'Finish'
}


class SampleVideo(Dataset):
    def __init__(self, path, input_size=160, transform=None):
        self.path = path
        self.input_size = input_size
        self.transform = transform

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        cap = cv2.VideoCapture(self.path)
        frame_size = [cap.get(cv2.CAP_PROP_FRAME_HEIGHT), cap.get(cv2.CAP_PROP_FRAME_WIDTH)]
        ratio = self.input_size / max(frame_size)
        new_size = tuple([int(x * ratio) for x in frame_size])
        delta_w = self.input_size - new_size[1]
        delta_h = self.input_size - new_size[0]
        top, bottom = delta_h // 2, delta_h - (delta_h // 2)
        left, right = delta_w // 2, delta_w - (delta_w // 2)

        # preprocess and return frames
        images = []
        for pos in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
            _, img = cap.read()
            resized = cv2.resize(img, (new_size[1], new_size[0]))
            b_img = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT,
                                       value=[0.406 * 255, 0.456 * 255, 0.485 * 255])  # ImageNet means (BGR)

            b_img_rgb = cv2.cvtColor(b_img, cv2.COLOR_BGR2RGB)
            images.append(b_img_rgb)
        cap.release()
        labels = np.zeros(len(images))  # only for compatibility with transforms
        sample = {'images': np.asarray(images), 'labels': np.asarray(labels)}
        if self.transform:
            sample = self.transform(sample)
        return sample


def analyze_swing_quality(events, confidence, fps):
    """
    Provides analysis and feedback on swing characteristics
    """
    print("\n" + "="*70)
    print("SWING ANALYSIS REPORT")
    print("="*70)
    
    # Calculate timing metrics
    backswing_frames = events[3] - events[0]  # Address to Top
    downswing_frames = events[5] - events[3]  # Top to Impact
    followthrough_frames = events[7] - events[5]  # Impact to Finish
    total_frames = events[7] - events[0]
    
    backswing_time = backswing_frames / fps
    downswing_time = downswing_frames / fps
    total_time = total_frames / fps
    tempo_ratio = backswing_frames / downswing_frames if downswing_frames > 0 else 0
    
    print(f"\nSWING TIMING:")
    print(f"   Total swing duration: {total_time:.2f} seconds ({total_frames} frames)")
    print(f"   Backswing: {backswing_time:.2f}s ({backswing_frames} frames)")
    print(f"   Downswing: {downswing_time:.2f}s ({downswing_frames} frames)")
    print(f"   Follow-through: {followthrough_frames / fps:.2f}s ({followthrough_frames} frames)")
    print(f"   Tempo ratio (back:down): {tempo_ratio:.2f}:1")
    
    # Tempo feedback
    print(f"\n  TEMPO ASSESSMENT:")
    if 2.5 <= tempo_ratio <= 3.5:
        print(f"   Excellent tempo ratio! Most pros use 3:1")
    elif 2.0 <= tempo_ratio < 2.5 or 3.5 < tempo_ratio <= 4.0:
        print(f"   Good tempo ratio")
    else:
        print(f"   Tempo is off - aim for 3:1 (backswing:downswing)")
    
    # Confidence analysis
    avg_confidence = np.mean(confidence)
    print(f"\nEVENT DETECTION CONFIDENCE:")
    print(f"   Average: {avg_confidence:.3f}")
    
    for i, (event, conf) in enumerate(zip(event_names.values(), confidence)):
        status = "✅" if conf >= 0.7 else "✓" if conf >= 0.5 else "⚠️"
        print(f"   {status} {event:30s}: {conf:.3f}")
    
    # Overall assessment
    print(f"\n📈 OVERALL ASSESSMENT:")
    if avg_confidence >= 0.75:
        print(f"   Excellent swing consistency! Clear, distinct positions.")
    elif avg_confidence >= 0.6:
        print(f"   Good swing. Minor improvements possible.")
    elif avg_confidence >= 0.5:
        print(f"   Moderate consistency. Work on holding key positions.")
    else:
        print(f"   Low consistency. Focus on fundamentals and tempo.")

    # Specific feedback
    print(f"\n💡 SPECIFIC FEEDBACK:")
    if confidence[5] < 0.6:  # Impact
        print(f"   • Impact position unclear - work on contact consistency")
    if confidence[3] < 0.6:  # Top
        print(f"   • Top position unclear - pause at the top of your backswing")
    if confidence[7] < 0.6:  # Finish
        print(f"   • Finish position unclear - hold your finish longer")
    if downswing_time < 0.2:
        print(f"   • Very fast downswing - may sacrifice control for speed")
    if total_time < 1.0:
        print(f"   • Quick overall tempo - consider slowing down")
    if total_time > 3.0:
        print(f"   • Slow tempo - may lead to deceleration")
    
    if all(c >= 0.6 for c in confidence):
        print(f"   All positions are clear - keep up the good work!")
    
    print("="*70 + "\n")


def save_event_images(video_path, events, confidence, output_dir='swing_analysis'):
    """
    Save images of each detected event for review
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    cap = cv2.VideoCapture(video_path)
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    
    print(f"\n💾 Saving event frames to '{output_dir}/'...")
    
    for i, (e, conf) in enumerate(zip(events, confidence)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, e)
        _, img = cap.read()
        
        # Add text annotations
        event_name = event_names[i]
        cv2.putText(img, f'{event_name}', (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(img, f'Frame: {e}', (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(img, f'Confidence: {conf:.3f}', (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if conf >= 0.7 else (0, 165, 255), 2)
        
        filename = f"{video_name}_{i}_{event_name.replace(' ', '_').replace('(', '').replace(')', '')}.jpg"
        filepath = os.path.join(output_dir, filename)
        cv2.imwrite(filepath, img)
    
    cap.release()
    print(f"   ✅ Saved {len(events)} event frames")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analyze your golf swing with detailed feedback')
    parser.add_argument('-p', '--path', help='Path to video that you want to test', default='test_video.mp4')
    parser.add_argument('-s', '--seq-length', type=int, help='Number of frames to use per forward pass', default=64)
    parser.add_argument('--save-images', action='store_true', help='Save event frame images')
    parser.add_argument('--show-frames', action='store_true', help='Display event frames interactively')
    parser.add_argument('-o', '--output-dir', help='Output directory for saved images', default='swing_analysis')
    args = parser.parse_args()
    
    seq_length = args.seq_length

    if not os.path.exists(args.path):
        print(f"Error: Video file not found: {args.path}")
        exit(1)

    print('='*70)
    print(f'Analyzing video: {args.path}')
    print('='*70)

    # Load video dataset
    ds = SampleVideo(args.path, transform=transforms.Compose([ToTensor(),
                                Normalize([0.485, 0.456, 0.406],
                                          [0.229, 0.224, 0.225])]))

    dl = DataLoader(ds, batch_size=1, shuffle=False, drop_last=False)

    # Load model
    model = EventDetector(pretrain=True,
                          width_mult=1.,
                          lstm_layers=1,
                          lstm_hidden=256,
                          bidirectional=True,
                          dropout=False)

    if not os.path.exists('models/swingnet_1800.pth.tar'):
        print("\nError: Model weights not found!")
        print("Download model weights from:")
        print("https://drive.google.com/file/d/1MBIDwHSM8OKRbxS8YfyRLnUBAdt0nupW/view?usp=sharing")
        print("Place 'swingnet_1800.pth.tar' in the 'models/' folder")
        exit(1)

    save_dict = torch.load('models/swingnet_1800.pth.tar', map_location='cpu')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    model.load_state_dict(save_dict['model_state_dict'])
    model.to(device)
    model.eval()
    print("Loaded model weights\n")

    print('Detecting swing events...')
    for sample in dl:
        images = sample['images']
        # Process sample in 'seq_length' batches
        batch = 0
        while batch * seq_length < images.shape[1]:
            if (batch + 1) * seq_length > images.shape[1]:
                image_batch = images[:, batch * seq_length:, :, :, :]
            else:
                image_batch = images[:, batch * seq_length:(batch + 1) * seq_length, :, :, :]
            logits = model(image_batch.to(device))
            if batch == 0:
                probs = F.softmax(logits.data, dim=1).cpu().numpy()
            else:
                probs = np.append(probs, F.softmax(logits.data, dim=1).cpu().numpy(), 0)
            batch += 1

    # Get event predictions
    events = np.argmax(probs, axis=0)[:-1]
    confidence = []
    for i, e in enumerate(events):
        confidence.append(probs[e, i])
    confidence = np.array(confidence)

    # Get video FPS
    cap = cv2.VideoCapture(args.path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    # Analyze and display results
    analyze_swing_quality(events, confidence, fps)
    
    # Save images if requested
    if args.save_images:
        save_event_images(args.path, events, confidence, args.output_dir)
    
    # Show frames interactively if requested
    if args.show_frames:
        print("\n Displaying event frames (press any key to advance)...")
        cap = cv2.VideoCapture(args.path)
        for i, (e, conf) in enumerate(zip(events, confidence)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, e)
            _, img = cap.read()
            cv2.putText(img, f'{event_names[i]}', (20, 40), 
                       cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2)
            cv2.putText(img, f'Confidence: {conf:.3f}', (20, 80), 
                       cv2.FONT_HERSHEY_DUPLEX, 0.75, (0, 255, 0) if conf >= 0.7 else (0, 165, 255), 2)
            cv2.imshow(event_names[i], img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        cap.release()
    
    print(f"\nAnalysis complete!")
    print(f"\nTip: Use --save-images to save event frames for later review")
    print(f"     Use --show-frames to display frames interactively")
