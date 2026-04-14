# Neural Artist Studio

A premium, standalone desktop application built with **Python**, **PyTorch**, and **Flet** that transforms ordinary photos into stunning artworks using **Neural Style Transfer**.

Instead of relying on clunky terminal scripts, this project encapsulates a powerful deep learning pipeline by utilizing the VGG-19 vision model inside a sleek, modern, dark-mode Graphical User Interface. 

## Input Requirements

For the AI to process your art, you must place two images in the same directory as the script with these **exact** filenames:

1.  **`content.jpg`**: This is your base photo that provides the structure and shapes.
2.  **`style.jpg`**: This is the artistic reference that provides the colors and patterns.

*Note: The application supports `.jpg` format. Ensure your files are named correctly before clicking "Generate".*

## Key Features

* **Advanced Transfer Learning:** Leverages a pre-trained `VGG-19` convolutional neural network to separate the structural *content* of a photo from the artistic *style* of a painting.
* **Dynamic Parameter Tuning:** Features interactive sliders that allow users to fine-tune the "Style Strength" and "Content Strength" before generating the image, providing total creative control.
* **Modern Desktop GUI:** Built with the Flet framework, offering a beautiful "Slate" dark theme, responsive layout, dynamic value formatting, and visual progress tracking.
* **Smart File Management:** Automatically saves each generated masterpiece with a unique timestamped filename (`art_171...jpg`) to prevent overwriting and UI caching issues.

## Neural Architecture & Math

The engine underneath the UI utilizes a highly optimized computer vision pipeline:
* **Feature Extraction:** Pulls spatial features from `conv_4` for Content, and texture/color statistics from `conv_1` through `conv_5` for Style.
* **Loss Functions:** Uses Mean Squared Error (MSE) for Content Loss, and the **Gram Matrix** (the correlation of feature maps) to calculate the Style Loss.
* **Optimization:** Bypasses standard Adam/SGD optimizers in favor of the **L-BFGS** algorithm, directly optimizing the image pixels rather than the neural network weights.

## Tech Stack

* **Language:** Python 3.8+
* **Frontend UI:** Flet 
* **Machine Learning:** PyTorch (`torch`, `torch.nn`, `torch.optim`, `torchvision`)
* **Image Processing:** PIL 

## How to Run

1. **Install Requirements:**
   ```bash
   pip install torch torchvision flet pillow
