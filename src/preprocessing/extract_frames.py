import cv2
import os
import time
from pathlib import Path
from tqdm import tqdm
import json
import hashlib

class FrameExtractor:
    def __init__(self, input_dir: str, output_dir: str, frame_interval: int = 30):
        """
        Initialize the FrameExtractor.
        :param input_dir: Directory containing source videos.
        :param output_dir: Directory to save extracted frames.
        :param frame_interval: Extract 1 frame every `frame_interval` frames.
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.frame_interval = frame_interval
        
        # Ensure output directory exists
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def get_video_files(self):
        """Find all video files in the input directory."""
        valid_extensions = {'.mp4', '.avi', '.mkv', '.mov'}
        return [f for f in self.input_dir.rglob('*') if f.suffix.lower() in valid_extensions]
        
    def hash_file(self, filepath: Path) -> str:
        """Generate a short hash for the file to ensure deterministic unique naming."""
        hasher = hashlib.md5()
        with open(filepath, 'rb') as f:
            buf = f.read(65536)
            hasher.update(buf)
        return hasher.hexdigest()[:8]

    def extract_from_video(self, video_path: Path):
        """Extract frames from a single video."""
        print(f"Processing video: {video_path.name}")
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return None
            
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        if total_frames == 0:
            print(f"Error: Video {video_path} has 0 frames.")
            return None
            
        video_hash = self.hash_file(video_path)
        base_name = video_path.stem.replace(" ", "_")
        
        extracted_count = 0
        current_frame = 0
        
        pbar = tqdm(total=total_frames, desc="Extracting frames")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            if current_frame % self.frame_interval == 0:
                out_name = f"{base_name}_{video_hash}_f{current_frame:05d}.jpg"
                out_path = self.output_dir / out_name
                cv2.imwrite(str(out_path), frame)
                extracted_count += 1
                
            current_frame += 1
            pbar.update(1)
            
        pbar.close()
        cap.release()
        
        stats = {
            "video_name": video_path.name,
            "fps": fps,
            "resolution": f"{width}x{height}",
            "total_frames": total_frames,
            "extracted_frames": extracted_count
        }
        return stats

    def run(self):
        """Run the extraction process on all videos in the input directory."""
        videos = self.get_video_files()
        if not videos:
            print(f"No valid video files found in {self.input_dir}")
            return
            
        print(f"Found {len(videos)} video(s).")
        
        all_stats = []
        for v in videos:
            stats = self.extract_from_video(v)
            if stats:
                all_stats.append(stats)
                
        # Save statistics
        stats_file = self.output_dir / "extraction_stats.json"
        with open(stats_file, 'w') as f:
            json.dump(all_stats, f, indent=4)
            
        print(f"Extraction complete. Statistics saved to {stats_file}")
        
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Extract frames from videos for pantograph dataset.")
    parser.add_argument("--input", type=str, default="data/raw/videos", help="Input directory containing videos.")
    parser.add_argument("--output", type=str, default="data/raw/images", help="Output directory for extracted frames.")
    parser.add_argument("--interval", type=int, default=30, help="Extract 1 frame every N frames.")
    args = parser.parse_args()
    
    extractor = FrameExtractor(args.input, args.output, args.interval)
    extractor.run()
