import os

def find_unmatched_files(txt_folder, image_folder):
    # Get all the .txt filenames without extensions
    txt_files = {os.path.splitext(f)[0] for f in os.listdir(txt_folder) if f.endswith('.txt')}
    
    # Get all the image filenames without extensions (supporting multiple image formats)
    image_files = {os.path.splitext(f)[0] for f in os.listdir(image_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))}
    
    # Find unmatched files
    unmatched_txt = txt_files - image_files
    unmatched_images = image_files - txt_files
    
    # Print unmatched files
    if unmatched_txt:
        print("=============Unmatched .txt files:")
        for file in unmatched_txt:
            print(file + '.txt')
    
    if unmatched_images:
        print("\n===============Unmatched image files:")
        for file in unmatched_images:
            print(file + '.jpg')  # Change extension if needed

if __name__ == "__main__":
    # Specify the paths to the txt and image folders
    txt_folder = "C:\Shuva\ICS\Project\Project (Nine)\Class\Datasets\\valid\labels"  # Replace with actual folder path
    image_folder = "C:\Shuva\ICS\Project\Project (Nine)\Class\Datasets\\valid\images"  # Replace with actual folder path

    find_unmatched_files(txt_folder, image_folder)
