import sys
import os
import pandas as pd
from PyQt6.QtWidgets import QApplication, QMainWindow, QLabel
from PyQt6.QtGui import QPixmap, QPainter, QPen
from PyQt6.QtCore import Qt, QRect

class ImageLabel(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.start_point = None
        self.end_point = None
        self.current_rect = QRect()
        self.bounding_boxes = {}
        self.saved_bbox = None
    
    def process_images(self,image_folder=".", csv_file="bounding_boxes.csv"):
        self.bounding_boxes = {}
        self.image_folder = image_folder
        self.csv_file =  csv_file
        self.image_list = os.listdir(self.image_folder)
        #filtering out non-image files
        self.image_list = [image for image in self.image_list if image.endswith(".png") or image.endswith(".jpg")]
        self.current_index = 0
        self.load_csv_data()

        self.load_next_image()
        
    def load_csv_data(self):
        if os.path.exists(self.csv_file):
            self.df = pd.read_csv(self.csv_file)
        else:
            self.df = pd.DataFrame(columns=['image_name', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h'])

    def mousePressEvent(self, event):
        self.start_point = event.pos()
        self.end_point = event.pos()
        self.update()

    def mouseMoveEvent(self, event):
        self.end_point = event.pos()
        self.current_rect = QRect(self.start_point, self.end_point)
        self.update()

    def mouseReleaseEvent(self, event):
        if self.start_point and self.end_point and self.current_rect.isValid():
            # Update DataFrame and save to CSV
            if self.current_image_name in self.df['image_name'].values:
                self.df.loc[self.df['image_name'] == self.current_image_name, ['bbox_x', 'bbox_y', 'bbox_w', 'bbox_h']] = [
                    self.current_rect.x()*self.scale_factor, self.current_rect.y()*self.scale_factor, self.current_rect.width()*self.scale_factor, self.current_rect.height()*self.scale_factor
                ]
            else:
                self.df = pd.concat([self.df, pd.DataFrame({
                    'image_name': [self.current_image_name],
                    'bbox_x': [self.current_rect.x()*self.scale_factor],
                    'bbox_y': [self.current_rect.y()*self.scale_factor],
                    'bbox_w': [self.current_rect.width()*self.scale_factor],
                    'bbox_h': [self.current_rect.height()*self.scale_factor]
                })], ignore_index=True)
            # Set type of bbox columns to int
            self.df[['bbox_x', 'bbox_y', 'bbox_w', 'bbox_h']] = self.df[['bbox_x', 'bbox_y', 'bbox_w', 'bbox_h']].astype(int)
            self.df.to_csv(self.csv_file, index=False)  # Save DataFrame to CSV
            self.load_next_image()

        self.start_point = None
        self.end_point = None
        self.current_rect = QRect()
        self.update()



    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        
        # Draw bounding boxes from CSV file in green
        
        if not self.saved_bbox is None and self.saved_bbox.isValid():
            painter.setPen(QPen(Qt.GlobalColor.green, 2))
            painter.drawRect(self.saved_bbox)

        # Draw bounding box from mouse event in red
        if self.current_rect.isValid():
            painter.setPen(QPen(Qt.GlobalColor.red, 2))
            painter.drawRect(self.current_rect)

    def load_next_image(self):
        if self.current_index < len(self.image_list):
            image_name = self.image_list[self.current_index]
            image_path = os.path.join(self.image_folder, image_name)
            self.current_image = QPixmap(image_path)
            self.current_image_name = image_name
            self.scale_factor = self.current_image.width() / 1024
            self.current_image = self.current_image.scaled(1024, 768, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self.setPixmap(self.current_image)
            
            if not self.df.empty and image_name in self.df['image_name'].values:
                bbox_row = self.df[self.df['image_name'] == image_name].iloc[0]
                self.saved_bbox = QRect(int(bbox_row['bbox_x']/self.scale_factor), int(bbox_row['bbox_y']/self.scale_factor), int(bbox_row['bbox_w']/self.scale_factor), int(bbox_row['bbox_h']/self.scale_factor))
            self.update()
            self.current_index += 1
        else:
            print("All images processed.")
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.initUI()

    def initUI(self):
        self.setWindowTitle("Bounding Box Annotator")
        self.setGeometry(100, 100, 1024, 768)

        self.image_label = ImageLabel(self)
        self.setCentralWidget(self.image_label)
        self.image_label.process_images()

    def keyPressEvent(self, event):
        # If key is right arrow, load next image
        if event.key() == Qt.Key.Key_Right:
            self.image_label.load_next_image()
            self.image_label.start_point = None
            self.image_label.end_point = None
            self.image_label.current_rect = QRect()
            self.image_label.update()

def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
