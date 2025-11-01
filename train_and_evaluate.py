import pandas as pd
import numpy as np
import os
import argparse
from glob import glob
from PIL import Image
import warnings
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, BatchNormalization, Flatten, Dropout, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import joblib

# Suppress warnings for a cleaner output
warnings.filterwarnings('ignore')

def plot_training_history(history, output_dir):
    """Plots and saves the training and validation loss and accuracy."""
    
    # Define paths for saving the plots
    loss_plot_path = os.path.join(output_dir, 'training_history_loss.png')
    acc_plot_path = os.path.join(output_dir, 'training_history_accuracy.png')

    # Extract history
    tr_acc = history.history['accuracy']
    tr_loss = history.history['loss']
    val_acc = history.history['val_accuracy']
    val_loss = history.history['val_loss']
    epochs = range(1, len(tr_acc) + 1)

    # Plot and save Loss
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, tr_loss, 'r', label='Train Loss')
    plt.plot(epochs, val_loss, 'g', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    # Plot and save Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, tr_acc, 'r', label='Train Accuracy')
    plt.plot(epochs, val_acc, 'g', label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(acc_plot_path) # Save the accuracy/loss figure
    print(f"\n[INFO] Saved training history plots to '{output_dir}'.")
    plt.close()


def train(data_csv, image_dir, model_dir):
    """Main function to train the model."""
    print("[INFO] Starting the training process...")

    # --- 1. Setup Paths and Directories ---
    os.makedirs(model_dir, exist_ok=True)
    
    # --- 2. Load and Prepare Metadata ---
    print(f"[INFO] Loading metadata from '{data_csv}'...")
    try:
        skin_df = pd.read_csv(data_csv)
    except FileNotFoundError:
        print(f"[ERROR] The file '{data_csv}' was not found. Please ensure it is in the correct path.")
        return

    # --- 3. Encode Labels ---
    print("[INFO] Encoding labels...")
    label_encoder = LabelEncoder()
    skin_df['label'] = label_encoder.fit_transform(skin_df['dx'])
    
    # Save the label encoder for later use in the API
    encoder_path = os.path.join(model_dir, 'label_encoder.joblib')
    joblib.dump(label_encoder, encoder_path)
    print(f"[INFO] LabelEncoder saved to '{encoder_path}'.")

    # --- 4. Balance the Dataset ---
    print("[INFO] Resampling data to balance classes...")
    n_samples = 800
    dfs_by_label_resampled = [
        resample(skin_df[skin_df['label'] == label], n_samples=n_samples, replace=True, random_state=42)
        for label in range(7)
    ]
    balanced_df = pd.concat(dfs_by_label_resampled).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"[INFO] Dataset balanced. Total samples: {len(balanced_df)}")

    # --- 5. Load and Process Images ---
    print(f"[INFO] Loading images from '{image_dir}'...")
    img_size = (64, 64)
    try:
        # This looks for JPG files in any subdirectories of the given image_dir
        image_paths = {os.path.splitext(os.path.basename(x))[0]: x for x in glob(os.path.join(image_dir, '*', '*.jpg'))}
        if not image_paths:
            raise FileNotFoundError
    except FileNotFoundError:
        print(f"[ERROR] No JPG images found in the subdirectories of '{image_dir}'.")
        print("[ERROR] Please ensure your image folders (e.g., 'HAM10000_images_part_1') are inside the specified directory.")
        return

    balanced_df['image'] = balanced_df['image_id'].map(image_paths.get).map(
        lambda x: np.asarray(Image.open(x).resize(img_size)) / 255.0 if x else None
    )
    # Drop rows where images were not found
    balanced_df.dropna(inplace=True)
    print(f"[INFO] {len(balanced_df)} images loaded and processed successfully.")

    # --- 6. Prepare Data for Training ---
    x = np.asarray(balanced_df['image'].tolist())
    y = to_categorical(balanced_df['label'], num_classes=7)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    # --- 7. Define the CNN Model ---
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal', input_shape=(64, 64, 3)),
        MaxPooling2D(),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal'),
        MaxPooling2D(),
        BatchNormalization(),
        Conv2D(128, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal'),
        MaxPooling2D(),
        BatchNormalization(),
        Flatten(),
        Dropout(0.5),
        Dense(256, activation='relu', kernel_initializer='he_normal'),
        Dropout(0.5),
        Dense(128, activation='relu', kernel_initializer='he_normal'),
        Dropout(0.5),
        Dense(7, activation='softmax', kernel_initializer='glorot_uniform')
    ])

    # --- 8. Compile the Model ---
    model.compile(optimizer=Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()

    # --- 9. Train the Model ---
    print("\n[INFO] Starting model training...")
    callbacks = [
        EarlyStopping(patience=10, restore_best_weights=True, monitor='val_loss'),
        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=0.00001)
    ]
    history = model.fit(
        x_train, y_train,
        epochs=100,  # Reduced epochs for faster training, EarlyStopping will handle the rest
        batch_size=32,
        validation_data=(x_test, y_test),
        callbacks=callbacks
    )

    # --- 10. Evaluate and Save ---
    print("\n[INFO] Evaluating model...")
    test_loss, test_accuracy = model.evaluate(x_test, y_test)
    print(f'[RESULT] Test Accuracy: {test_accuracy:.4f}')
    print(f'[RESULT] Test Loss: {test_loss:.4f}')

    # Save the final model
    model_path = os.path.join(model_dir, 'skin_cancer_model.h5')
    model.save(model_path)
    print(f"[INFO] Final model saved to '{model_path}'.")

    # Plot and save training history
    plot_training_history(history, model_dir)

if __name__ == '__main__':
    # This allows running the script from the command line with arguments
    parser = argparse.ArgumentParser(description='Train a skin cancer classification model.')
    parser.add_argument('--data_csv', type=str, required=True, help='Path to the HAM10000_metadata.csv file.')
    parser.add_argument('--image_dir', type=str, required=True, help='Path to the directory containing image folders (e.g., HAM10000_images_part_1).')
    parser.add_argument('--model_dir', type=str, default='model', help='Directory to save the trained model and artifacts.')
    
    args = parser.parse_args()
    
    train(args.data_csv, args.image_dir, args.model_dir)
