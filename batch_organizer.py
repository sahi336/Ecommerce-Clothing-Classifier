"""
Batch Clothing Organizer - Core Processing Engine
==================================================

Processes multiple clothing images and organizes them into categories.

Usage:
    from batch_organizer import BatchOrganizer
    
    organizer = BatchOrganizer(model_path, threshold=0.5)
    results = organizer.process_folder(input_folder, output_folder)
"""

import os
import shutil
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from tensorflow import keras
import json

# ============================================================================
# CONFIGURATION
# ============================================================================

CATEGORIES = [
    'women_tops',
    'women_dresses',
    'women_sweatshirts',
    'women_jackets',
    'women_jumpsuits',
    'men_tshirts',
    'men_shirts'
]

IMG_SIZE = (224, 224)

# ============================================================================
# BATCH ORGANIZER CLASS
# ============================================================================

class BatchOrganizer:
    """Main class for batch processing clothing images"""
    
    def __init__(self, model_path, threshold=0.5):
        """
        Initialize batch organizer
        
        Args:
            model_path: Path to trained model file
            threshold: Confidence threshold for classification
        """
        self.threshold = threshold
        self.categories = CATEGORIES
        self.img_size = IMG_SIZE
        
        # Load model
        print(f"Loading model from {model_path}...")
        self.model = keras.models.load_model(model_path)
        print("✅ Model loaded successfully!")
        
        # Counters for sequential naming
        self.category_counters = {cat: 1 for cat in CATEGORIES}
        self.category_counters['unidentified'] = 1
        
        # Results storage
        self.results = []
        
    def preprocess_image(self, image_path):
        """Preprocess image for prediction"""
        try:
            img = Image.open(image_path).convert('RGB')
            img_resized = img.resize(self.img_size)
            img_array = np.array(img_resized) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            return img_array, True
        except Exception as e:
            print(f"❌ Error processing {image_path}: {e}")
            return None, False
    
    def classify_image(self, image_path):
        """
        Classify a single image
        
        Returns:
            dict with classification results
        """
        # Preprocess
        img_array, success = self.preprocess_image(image_path)
        
        if not success:
            return None
        
        # Predict
        predictions = self.model.predict(img_array, verbose=0)[0]
        
        # Get predictions above threshold
        predicted_indices = np.where(predictions > self.threshold)[0]
        
        # Determine primary category
        if len(predicted_indices) == 0:
            # No predictions above threshold - unidentified
            primary_category = 'unidentified'
            primary_confidence = predictions.max()
            top_category = self.categories[np.argmax(predictions)]
            multi_label = False
        else:
            # Has predictions
            primary_idx = predicted_indices[0]  # Highest confidence
            primary_category = self.categories[primary_idx]
            primary_confidence = predictions[primary_idx]
            top_category = primary_category
            multi_label = len(predicted_indices) > 1
        
        # Get top 3 predictions for metadata
        top_3_indices = np.argsort(predictions)[-3:][::-1]
        top_3_categories = [self.categories[i] for i in top_3_indices]
        top_3_confidences = [predictions[i] for i in top_3_indices]
        
        # Build result
        result = {
            'original_filename': os.path.basename(image_path),
            'original_path': image_path,
            'primary_category': primary_category,
            'primary_confidence': float(primary_confidence),
            'multi_label': multi_label,
            'predictions': predictions,
            'top_3_categories': top_3_categories,
            'top_3_confidences': [float(c) for c in top_3_confidences],
            'all_predictions': {cat: float(predictions[i]) for i, cat in enumerate(self.categories)}
        }
        
        return result
    
    def create_folder_structure(self, output_folder):
        """Create organized folder structure"""
        # Create main output folder
        os.makedirs(output_folder, exist_ok=True)
        
        # Create category folders
        for category in self.categories:
            category_path = os.path.join(output_folder, category)
            os.makedirs(category_path, exist_ok=True)
        
        # Create unidentified folder
        unidentified_path = os.path.join(output_folder, 'unidentified')
        os.makedirs(unidentified_path, exist_ok=True)
        
        print(f"✅ Created folder structure in {output_folder}")
    
    def get_new_filename(self, category, original_ext):
        """Generate sequential filename"""
        counter = self.category_counters[category]
        new_filename = f"{category}_{counter:04d}{original_ext}"
        self.category_counters[category] += 1
        return new_filename
    
    def organize_image(self, result, output_folder, copy_mode=False):
        """
        Move/copy image to appropriate folder with new name
        
        Args:
            result: Classification result dict
            output_folder: Base output folder
            copy_mode: If True, copy instead of move
        """
        category = result['primary_category']
        original_path = result['original_path']
        original_ext = os.path.splitext(original_path)[1]
        
        # Generate new filename
        new_filename = self.get_new_filename(category, original_ext)
        
        # Destination path
        dest_folder = os.path.join(output_folder, category)
        dest_path = os.path.join(dest_folder, new_filename)
        
        # Copy or move file
        try:
            if copy_mode:
                shutil.copy2(original_path, dest_path)
            else:
                shutil.move(original_path, dest_path)
            
            result['new_filename'] = new_filename
            result['destination_folder'] = category
            result['destination_path'] = dest_path
            result['success'] = True
            
        except Exception as e:
            print(f"❌ Error moving {original_path}: {e}")
            result['success'] = False
            result['error'] = str(e)
        
        return result
    
    def generate_tags_csv(self, output_folder):
        """Generate tags.csv with all results"""
        csv_path = os.path.join(output_folder, 'tags.csv')
        
        # Prepare data
        csv_data = []
        for result in self.results:
            if not result.get('success', False):
                continue
            
            row = {
                'original_filename': result['original_filename'],
                'new_filename': result['new_filename'],
                'folder': result['destination_folder'],
                'primary_category': result['primary_category'],
                'confidence': f"{result['primary_confidence']:.1%}",
                'multi_label': result['multi_label'],
                'second_category': result['top_3_categories'][1] if len(result['top_3_categories']) > 1 else '-',
                'second_confidence': f"{result['top_3_confidences'][1]:.1%}" if len(result['top_3_confidences']) > 1 else '-',
                'third_category': result['top_3_categories'][2] if len(result['top_3_categories']) > 2 else '-',
                'third_confidence': f"{result['top_3_confidences'][2]:.1%}" if len(result['top_3_confidences']) > 2 else '-',
            }
            csv_data.append(row)
        
        # Create DataFrame and save
        df = pd.DataFrame(csv_data)
        df.to_csv(csv_path, index=False)
        
        print(f"✅ Generated tags.csv: {csv_path}")
        return csv_path
    
    def generate_summary_report(self, output_folder, processing_time):
        """Generate summary report"""
        report_path = os.path.join(output_folder, 'summary_report.txt')
        
        # Calculate statistics
        total_images = len([r for r in self.results if r.get('success', False)])
        
        category_counts = {}
        for category in self.categories + ['unidentified']:
            count = len([r for r in self.results if r.get('destination_folder') == category])
            category_counts[category] = count
        
        multi_label_count = len([r for r in self.results if r.get('multi_label', False)])
        
        # Confidence breakdown
        high_conf = len([r for r in self.results if r.get('primary_confidence', 0) >= 0.7])
        medium_conf = len([r for r in self.results if 0.5 <= r.get('primary_confidence', 0) < 0.7])
        low_conf = len([r for r in self.results if r.get('primary_confidence', 0) < 0.5])
        
        # Generate report
        report = f"""{'='*70}
BATCH PROCESSING SUMMARY
{'='*70}

Processing Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Threshold: {self.threshold:.2f} ({self.threshold*100:.0f}%)

Total Images Processed: {total_images}
Processing Time: {processing_time}

RESULTS BY CATEGORY:
{'-'*70}
"""
        
        for category in self.categories:
            count = category_counts[category]
            pct = (count / total_images * 100) if total_images > 0 else 0
            report += f"✅ {category:<20s}: {count:>4d} images ({pct:>5.1f}%)\n"
        
        unid_count = category_counts['unidentified']
        unid_pct = (unid_count / total_images * 100) if total_images > 0 else 0
        report += f"⚠️  {'unidentified':<20s}: {unid_count:>4d} images ({unid_pct:>5.1f}%)\n"
        
        report += f"""
CONFIDENCE BREAKDOWN:
{'-'*70}
High (70%+):      {high_conf:>4d} images ({high_conf/total_images*100:>5.1f}%)
Medium (50-70%):  {medium_conf:>4d} images ({medium_conf/total_images*100:>5.1f}%)
Low (<50%):       {low_conf:>4d} images ({low_conf/total_images*100:>5.1f}%)

MULTI-LABEL DETECTIONS:
{'-'*70}
Images with multiple items: {multi_label_count} ({multi_label_count/total_images*100:.1f}%)

{'='*70}
"""
        
        # Save report with UTF-8 encoding to handle emojis
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"✅ Generated summary report: {report_path}")
        return report_path, report
    
    def process_folder(self, input_folder, output_folder, copy_mode=False, progress_callback=None):
        """
        Process entire folder of images
        
        Args:
            input_folder: Path to folder with images
            output_folder: Path to output folder
            copy_mode: If True, copy files instead of moving
            progress_callback: Function to call with progress updates
        
        Returns:
            dict with results and statistics
        """
        start_time = datetime.now()
        
        print(f"\n{'='*70}")
        print("BATCH PROCESSING STARTED")
        print(f"{'='*70}")
        print(f"Input:  {input_folder}")
        print(f"Output: {output_folder}")
        print(f"Threshold: {self.threshold:.2f}")
        print(f"Mode: {'Copy' if copy_mode else 'Move'}")
        print(f"{'='*70}\n")
        
        # Get list of images
        valid_extensions = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
        image_files = [
            os.path.join(input_folder, f)
            for f in os.listdir(input_folder)
            if os.path.splitext(f)[1] in valid_extensions
        ]
        
        total_images = len(image_files)
        print(f"Found {total_images} images to process\n")
        
        if total_images == 0:
            print("❌ No images found in input folder!")
            return None
        
        # Create folder structure
        self.create_folder_structure(output_folder)
        
        # Reset results and counters
        self.results = []
        self.category_counters = {cat: 1 for cat in CATEGORIES}
        self.category_counters['unidentified'] = 1
        
        # Process each image
        for idx, image_path in enumerate(image_files, 1):
            # Progress update
            if progress_callback:
                progress_callback(idx, total_images, os.path.basename(image_path))
            
            print(f"[{idx}/{total_images}] Processing: {os.path.basename(image_path)}")
            
            # Classify
            result = self.classify_image(image_path)
            
            if result is None:
                continue
            
            # Organize
            result = self.organize_image(result, output_folder, copy_mode)
            
            # Store result
            self.results.append(result)
            
            # Show result
            if result.get('success'):
                conf = result['primary_confidence']
                cat = result['primary_category']
                new_name = result['new_filename']
                multi = "🎉 MULTI" if result['multi_label'] else ""
                print(f"   → {cat} ({conf:.1%}) → {new_name} {multi}")
        
        # Generate outputs
        print(f"\n{'='*70}")
        print("GENERATING REPORTS")
        print(f"{'='*70}\n")
        
        # Calculate processing time
        end_time = datetime.now()
        processing_time = end_time - start_time
        time_str = f"{int(processing_time.total_seconds() // 60)}m {int(processing_time.total_seconds() % 60)}s"
        
        # Generate CSV
        csv_path = self.generate_tags_csv(output_folder)
        
        # Generate summary
        report_path, report_text = self.generate_summary_report(output_folder, time_str)
        
        # Print summary
        print(f"\n{report_text}")
        
        # Return results
        return {
            'success': True,
            'total_processed': len([r for r in self.results if r.get('success', False)]),
            'processing_time': time_str,
            'output_folder': output_folder,
            'csv_path': csv_path,
            'report_path': report_path,
            'results': self.results
        }

# ============================================================================
# STANDALONE USAGE
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Batch organize clothing images')
    parser.add_argument('--input', required=True, help='Input folder with images')
    parser.add_argument('--output', required=True, help='Output folder for organized images')
    parser.add_argument('--model', required=True, help='Path to model file')
    parser.add_argument('--threshold', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--copy', action='store_true', help='Copy files instead of moving')
    
    args = parser.parse_args()
    
    # Create organizer and process
    organizer = BatchOrganizer(args.model, threshold=args.threshold)
    results = organizer.process_folder(args.input, args.output, copy_mode=args.copy)
    
    if results:
        print("\n✅ BATCH PROCESSING COMPLETE!")
    else:
        print("\n❌ BATCH PROCESSING FAILED!")
