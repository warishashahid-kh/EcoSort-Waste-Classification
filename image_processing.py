
import cv2
import numpy as np

from skimage.feature import hog
from skimage.feature import local_binary_pattern

IMG_WIDTH = 128
IMG_HEIGHT = 128



def preprocess_image(image_path):

    # Step 1: Read image
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Unable to read image: {image_path}"
        )

    # Step 2: Convert BGR to RGB
    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # Step 3: Resize image
    image = cv2.resize(
        image,
        (IMG_WIDTH, IMG_HEIGHT),
        interpolation=cv2.INTER_AREA
    )

    # Step 4: Normalize pixel values
    image = image.astype(np.float32) / 255.0

    return image


def extract_color_features(image):

    # Convert normalized image to uint8
    image_uint8 = np.rint(
        np.clip(image, 0, 1) * 255
    ).astype(np.uint8)

    features = []

    # Extract histogram for each RGB channel
    for channel in range(3):

        histogram = cv2.calcHist(
            [image_uint8],
            [channel],
            None,
            [32],
            [0, 256]
        )

        # Normalize histogram
        histogram = histogram / (
            histogram.sum() + 1e-8
        )

        features.extend(
            histogram.flatten()
        )

    return np.array(
        features,
        dtype=np.float32
    )


def extract_hog_features(image):

    image_uint8 = np.rint(
        np.clip(image, 0, 1) * 255
    ).astype(np.uint8)

    gray_image = cv2.cvtColor(
        image_uint8,
        cv2.COLOR_RGB2GRAY
    )

    hog_features = hog(

        gray_image,

        orientations=9,

        pixels_per_cell=(16, 16),

        cells_per_block=(2, 2),

        block_norm="L2-Hys",

        visualize=False,

        feature_vector=True

    )

    return hog_features.astype(
        np.float32
    )


def extract_lbp_features(image):

    image_uint8 = np.rint(
        np.clip(image, 0, 1) * 255
    ).astype(np.uint8)

    gray_image = cv2.cvtColor(
        image_uint8,
        cv2.COLOR_RGB2GRAY
    )

    radius = 1
    points = 8

    lbp_image = local_binary_pattern(

        gray_image,

        P=points,

        R=radius,

        method="uniform"

    )

    histogram, _ = np.histogram(

        lbp_image.ravel(),

        bins=np.arange(0, points + 3),

        range=(0, points + 2)

    )

    histogram = histogram.astype(
        np.float32
    )

    histogram /= (
        histogram.sum() + 1e-8
    )

    return histogram


def extract_combined_features(image):

    color = extract_color_features(
        image
    )

    shape = extract_hog_features(
        image
    )

    texture = extract_lbp_features(
        image
    )

    combined = np.concatenate([

        color,

        shape,

        texture

    ])

    return combined.astype(
        np.float32
    )
