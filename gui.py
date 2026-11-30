
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
from PIL import Image, ImageTk

import testing_code


# Create main window
root = tk.Tk()

root.title("OpenCV Machine Vision Application")
root.geometry("1100x700")


# Store original image
original_image = None

# Keep image references so Tkinter can display them
original_photo = None
processed_photo = None


# Available preprocessing operations
preprocessors = [
    "Grayscale",
    "Gaussian Blur",
    "Median Blur",
    "Bilateral Filter",
    "Sharpening",
    "Binary Threshold",
    "Inverse Threshold",
    "Adaptive Threshold",
    "InRange",
    "Canny Edge",
    "Sobel Edge",
    "Erosion",
    "Dilation",
    "Opening",
    "Closing"
]


# Function to display image inside Tkinter
def display_image(image, label):

    # Convert BGR to RGB if image is color
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Convert NumPy array to PIL image
    pil_image = Image.fromarray(image)

    # Resize for display
    pil_image.thumbnail((480, 420))

    # Convert PIL image to Tkinter image
    photo = ImageTk.PhotoImage(pil_image)

    # Display image
    label.config(image=photo)
    label.image = photo

    return photo


# Browse and load image
def browse_image():

    global original_image, original_photo

    file_path = filedialog.askopenfilename(
        title="Select an Image",
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png *.bmp"),
            ("All Files", "*.*")
        ]
    )

    if not file_path:
        return

    original_image = cv2.imread(file_path)

    if original_image is None:
        messagebox.showerror(
            "Error", "Unable to load image"
        )
        return

    original_photo = display_image(
        original_image, original_label
    )

    processed_label.config(
        image="",
        text="Select a preprocessor and click Process Image"
    )


# Run selected preprocessing
def process_selected_image():

    global processed_photo

    if original_image is None:
        messagebox.showwarning(
            "Warning", "Please load an image first"
        )
        return

    selected_operation = combo.get()

    if not selected_operation:
        messagebox.showwarning(
            "Warning", "Please select a preprocessor"
        )
        return

    try:
        # Call function from testing_code.py
        result = testing_code.process_image(
            original_image, selected_operation
        )

        # Display processed image
        processed_photo = display_image(
            result, processed_label
        )

    except Exception as e:
        messagebox.showerror("Processing Error", str(e))


# Heading
heading = tk.Label(
    root,
    text="MACHINE VISION - IMAGE PREPROCESSING",
    font=("Arial", 20, "bold")
)

heading.pack(pady=15)


# Top controls
control_frame = tk.Frame(root)
control_frame.pack(pady=10)


# Browse button
browse_button = tk.Button(
    control_frame,
    text="Browse Image",
    font=("Arial", 12),
    command=browse_image
)

browse_button.grid(row=0, column=0, padx=10)


# ComboBox
combo = ttk.Combobox(
    control_frame,
    values=preprocessors,
    state="readonly",
    width=25,
    font=("Arial", 12)
)

combo.set("Select Preprocessor")
combo.grid(row=0, column=1, padx=10)


# Process button
process_button = tk.Button(
    control_frame,
    text="Process Image",
    font=("Arial", 12),
    command=process_selected_image
)

process_button.grid(row=0, column=2, padx=10)


# Image display area
image_frame = tk.Frame(root)
image_frame.pack(pady=20, fill="both", expand=True)


# Original image section
original_frame = tk.LabelFrame(
    image_frame,
    text="Original Image",
    font=("Arial", 14, "bold")
)

original_frame.pack(
    side="left", padx=20, fill="both", expand=True
)


original_label = tk.Label(
    original_frame,
    text="No Image Loaded"
)

original_label.pack(padx=10, pady=10, expand=True)


# Processed image section
processed_frame = tk.LabelFrame(
    image_frame,
    text="Processed Image",
    font=("Arial", 14, "bold")
)

processed_frame.pack(
    side="right", padx=20, fill="both", expand=True
)

processed_label = tk.Label(
    processed_frame,
    text="Processed Image Will Appear Here and Visible After Clicking the Process Image Button" 
)

processed_label.pack(padx=10, pady=10, expand=True)


# Run application
root.mainloop()
