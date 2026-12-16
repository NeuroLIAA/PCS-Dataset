import os
import csv
from PIL import Image, ImageDraw

def create_mask(image_path, bbox, mask_folder):
    image = Image.open(image_path)
    width, height = image.size
    mask = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(mask)
    bbox_x, bbox_y, bbox_w, bbox_h = bbox
    draw.rectangle([bbox_x, bbox_y, bbox_x+bbox_w, bbox_y+bbox_h], fill=255)
    mask_name = os.path.basename(image_path).split('.')[0] + '_mask.png'
    mask_path = os.path.join(mask_folder, mask_name)
    mask.save(mask_path)
    print(f"Mask saved: {mask_path}")

def process_csv(folder_path, csv_file, mask_folder):
    with open(csv_file, 'r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            image_name = row['image_name']
            bbox = [int(row['bbox_x']), int(row['bbox_y']), int(row['bbox_w']), int(row['bbox_h'])]
            image_path = os.path.join(folder_path, image_name)
            create_mask(image_path, bbox, mask_folder)

def main():
    folder_name = "."
    folder_path = os.path.join(os.getcwd(), folder_name)
    csv_file = 'bounding_boxes.csv'
    mask_folder = os.path.join(folder_path, 'masks')
    
    if not os.path.exists(mask_folder):
        os.makedirs(mask_folder)
    
    process_csv(folder_path, csv_file, mask_folder)

if __name__ == "__main__":
    main()
