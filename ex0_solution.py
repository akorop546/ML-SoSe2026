import cv2
import os
import numpy as np
import matplotlib.pyplot as plt

# Do not alter this path!
IMAGE_PATH: str = "data/Image01.png"


class ImageProcessor:
    def __init__(self, image_path: str, colour_type: str = "BGR"):
        self._image_directory: str = os.path.dirname(image_path)
        if colour_type not in ["BGR", "RGB", "Gray"]:
            raise ValueError("The given colour is not supported!")

        # Load image
        self._colour_type: str = colour_type
        self._image: np.ndarray = cv2.imread(image_path)

        if self._image is None:
            raise ValueError("Image could not be loaded!")

        if colour_type == "RGB":
            self._image = self._image[:, :, ::-1]
        elif colour_type == "Gray":
            self._image = cv2.cvtColor(self._image, cv2.COLOR_BGR2GRAY)

    def get_image_data(self) -> tuple[np.ndarray, str]:
        return self._image, self._colour_type

    def show_image(self):
        if self._colour_type == "BGR":
            cv2.imshow("Image", self._image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else:
            plt.imshow(self._image, cmap='gray' if self._colour_type == "Gray" else None)
            plt.axis('off')
            plt.show()

    def save_image(self, image_title: str):
        total_image_path: str = os.path.join(self._image_directory, image_title)

        if self._colour_type == "RGB":
            cv2.imwrite(total_image_path, self._image[:, :, ::-1])
        else:
            cv2.imwrite(total_image_path, self._image)

    def convert_colour(self):
        if self._colour_type not in ["RGB", "BGR"]:
            raise ValueError("The function only works for colour images!")

        # Swap channels using slicing
        self._image = self._image[:, :, ::-1]

        # Update colour type
        self._colour_type = "RGB" if self._colour_type == "BGR" else "BGR"

    def clip_image(self, clip_min: int, clip_max: int):
        self._image[self._image < clip_min] = clip_min
        self._image[self._image > clip_max] = clip_max

    def convert_to_grayscale(self, method: str = "lightness"):
        if method not in ["lightness", "average", "luminosity"]:
            raise ValueError("The given method is not supported!")
        if self._colour_type not in ["BGR", "RGB"]:
            raise ValueError("The function only works for colour images!")

        img = self._image.astype(float)

        if method == "lightness":
            gray = (np.max(img, axis=2) + np.min(img, axis=2)) / 2

        if method == "average":
            gray = np.mean(img, axis=2)

        if method == "luminosity":
            if self._colour_type == "RGB":
                r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
            else:  # BGR
                b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
            gray = 0.21 * r + 0.72 * g + 0.07 * b

        self._image = gray.astype(np.uint8)

        # Update colour type
        self._colour_type = "Gray"

    def rotate_image(self, degrees: int = 0):
        k = (degrees // 90) % 4

        if k == 1:  # 90°
            self._image = np.transpose(self._image, (1, 0, 2))[:, ::-1]
        elif k == 2:  # 180°
            self._image = self._image[::-1, ::-1]
        elif k == 3:  # 270°
            self._image = np.transpose(self._image, (1, 0, 2))[::-1, :]

    def flip_image(self, flip_value: int):
        if flip_value == 0:  # horizontal
            self._image = self._image[:, ::-1]
        elif flip_value == 1:  # vertical
            self._image = self._image[::-1, :]
        elif flip_value == 2:  # both
            self._image = self._image[::-1, ::-1]

    def crop_center(self, new_height: int, new_width: int):
        h, w = self._image.shape[:2]

        if new_height > h or new_width > w:
            raise ValueError("Crop size must be smaller than the image size!")

        start_y = (h - new_height) // 2
        start_x = (w - new_width) // 2

        self._image = self._image[start_y:start_y + new_height,
                                 start_x:start_x + new_width]

    def resize_image(self, new_height: int, new_width: int):
        self._image = cv2.resize(self._image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)


if __name__ == '__main__':
    processor = ImageProcessor(image_path=IMAGE_PATH, colour_type="BGR")
    processor.show_image()