import tkinter as tk
from tkinter import messagebox, filedialog
from PIL import Image, ImageTk
import numpy as np
import cv2
import threading
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet import preprocess_input

# Load the trained model (adjust the path if needed)
model = load_model("expression_classifier_mobilenet.h5")
# Define the class names as used during training
class_names = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# Create the main window
root = tk.Tk()
root.title("Live Face Expression Classification")
root.geometry("900x700")

# Global variables for camera feed and control state
cap = None
is_live = False
frame_counter = 0
skip_interval = 3  # Process one out of every 3 frames

# Label to display video frames
video_label = tk.Label(root)
video_label.pack(pady=10)

# Label to display the predicted expression
prediction_label = tk.Label(root, text="", font=("Helvetica", 16))
prediction_label.pack(pady=10)

def classify_frame(frame):
    """
    Preprocess the frame (resize and apply MobileNet preprocessing)
    and run the model to predict the facial expression.
    """
    try:
        resized_frame = cv2.resize(frame, (224, 224))
        processed = preprocess_input(np.array(resized_frame, dtype=np.float32))
        processed = np.expand_dims(processed, axis=0)
        prediction = model.predict(processed)
        predicted_index = np.argmax(prediction, axis=1)[0]
        return class_names[predicted_index]
    except Exception as e:
        print("Error during classification:", e)
        return "Error"

def classify_and_update(frame):
    """Run classification on a frame and update the UI using the main thread."""
    predicted_expression = classify_frame(frame)
    prediction_label.after(0, lambda: prediction_label.config(
        text=f"Predicted Expression: {predicted_expression}"
    ))

def update_camera():
    """Continuously capture frames, update the live feed, and schedule model inference."""
    global cap, is_live, frame_counter

    if cap is None or not is_live:
        return

    ret, frame = cap.read()
    if ret:
        frame = cv2.flip(frame, 1)
        frame_counter += 1

        # Process the frame every 'skip_interval' frames
        if frame_counter % skip_interval == 0:
            # Use frame.copy() to ensure thread safety during inference
            if threading.active_count() < 5:  # limit active threads to avoid overloading the system
                threading.Thread(target=classify_and_update, args=(frame.copy(),), daemon=True).start()

        # Prepare the frame for display: convert colors and resize
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        pil_image = pil_image.resize((600, 400), Image.Resampling.LANCZOS)
        tk_image = ImageTk.PhotoImage(image=pil_image)
        video_label.config(image=tk_image)
        video_label.image = tk_image

    # Schedule the next frame update (30 ms delay ~33 fps)
    video_label.after(30, update_camera)

def start_live_feed():
    """Start the live camera feed."""
    global cap, is_live, frame_counter
    if is_live:
        return
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        messagebox.showerror("Error", "Cannot access the camera.")
        return
    
    is_live = True
    frame_counter = 0
    update_camera()

def stop_live_feed():
    """Stop the live camera feed and release the camera."""
    global cap, is_live
    is_live = False
    if cap is not None:
        cap.release()
        cap = None
    video_label.config(image="")
    prediction_label.config(text="Live Feed Stopped.")

def load_static_image():
    """
    Allow the user to load an image from disk, display it,
    and classify its facial expression.
    """
    file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
    if file_path:
        try:
            # If a live feed is active, stop it before loading a static image
            if is_live:
                stop_live_feed()
            image = cv2.imread(file_path)
            if image is None:
                raise ValueError("Could not load image. Check the file format.")
            
            predicted_expression = classify_frame(image)
            prediction_label.config(text=f"Predicted Expression: {predicted_expression}")
            
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)
            pil_image = pil_image.resize((600, 400), Image.Resampling.LANCZOS)
            tk_image = ImageTk.PhotoImage(image=pil_image)
            video_label.config(image=tk_image)
            video_label.image = tk_image
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load image: {e}")

# Create a frame for the control buttons
button_frame = tk.Frame(root)
button_frame.pack(pady=20)

live_button = tk.Button(button_frame, text="Start Live Camera Feed", command=start_live_feed, width=25)
live_button.grid(row=0, column=0, padx=10)

stop_button = tk.Button(button_frame, text="Stop Live Feed", command=stop_live_feed, width=25)
stop_button.grid(row=0, column=1, padx=10)

upload_button = tk.Button(button_frame, text="Load Image", command=load_static_image, width=25)
upload_button.grid(row=0, column=2, padx=10)

root.mainloop()