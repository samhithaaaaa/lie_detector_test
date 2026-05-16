import kagglehub
import os

print("Fetching the massive FER-2013 dataset...")
# Downloading the new 7-emotion dataset
path = kagglehub.dataset_download("msambare/fer2013")

print("Dataset is located at:", path)
print("Opening the folder in Finder...")

# Force Finder to open the hidden path
os.system(f"open '{path}'")