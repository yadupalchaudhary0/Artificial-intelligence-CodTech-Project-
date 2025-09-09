import tensorflow as tf
import tensorflow_hub as hub
import numpy as np
import cv2

def load_image(img_path, image_size=(512, 512)):
    """Loads and preprocesses an image from a given path."""
    img = tf.io.read_file(img_path)
    img = tf.image.decode_image(img, channels=3)
    img = tf.image.convert_image_dtype(img, tf.float32)
    img = tf.image.resize(img, image_size)
    img = img[tf.newaxis, :] # Add a batch dimension
    return img

def save_image(image_tensor, file_name="styled_image.jpg"):
    """Saves a tensor as an image file."""
    if len(image_tensor.shape) > 3:
        image_tensor = tf.squeeze(image_tensor, axis=0)
    
    # Convert tensor to a NumPy array and scale to 0-255
    img_array = np.array(image_tensor * 255, dtype=np.uint8)
    
    # Convert RGB (used by TensorFlow) to BGR (used by OpenCV)
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    cv2.imwrite(file_name, img_bgr)
    print(f"Successfully saved the styled image as {file_name}")

# --- Main part of the script ---
if __name__ == "__main__":
    # Define paths for your images
    content_image_path = 'content.jpg'
    style_image_path = 'style.jpg'
    
    print("Loading content and style images...")
    content_image = load_image(content_image_path)
    style_image = load_image(style_image_path)
    
    print("Loading the Neural Style Transfer model from TensorFlow Hub...")
    # This might take a moment on the first run as it downloads the model
    hub_model = hub.load('https://tfhub.dev/google/magenta/arbitrary-image-stylization-v1-256/2')
    
    print("Applying the style... This may take a few seconds.")
    # The model takes the content and style images and returns the stylized image
    stylized_image_tensor = hub_model(tf.constant(content_image), tf.constant(style_image))[0]
    
    # Save the final image
    save_image(stylized_image_tensor)