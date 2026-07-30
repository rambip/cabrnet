import numpy as np
from cv2 import COLORMAP_JET, applyColorMap
from PIL import Image, ImageDraw


def compute_bbox(array: np.ndarray, threshold: float) -> tuple[int, int, int, int]:
    r"""Returns the coordinates of the bounding box.

    It is the smallest bounding box such that all values outside the box are smaller or equal to threshold.

    Args:
        array (Numpy array): Target array.
        threshold (float): Threshold value.

    Returns:
        Coordinates of the bounding box (x_min, x_max, y_min, y_max) where x and y correspond to the first and second
        dimension of the array.
    """
    assert array.ndim == 2, f"Invalid number of dimensions in array. Expected 2 but got {array.ndim}."
    x_min, x_max, y_min, y_max = 0, 0, 0, 0
    for y_min in range(array.shape[0]):
        if np.max(array[y_min]) > threshold:
            break
    for y_max in reversed(range(array.shape[0])):
        if np.max(array[y_max]) > threshold:
            break
    for x_min in range(array.shape[1]):
        if np.max(array[:, x_min]) > threshold:
            break
    for x_max in reversed(range(array.shape[1])):
        if np.max(array[:, x_max]) > threshold:
            break
    return x_min, x_max + 1, y_min, y_max + 1


def _location_line_x(width: int, t: int, latent_width: int) -> int:
    r"""Rescales a latent time index to a pixel x-coordinate, clamped to the image width.

    Safe for a one-column latent grid (``latent_width <= 1``): every position then maps to
    the same single pixel column instead of dividing by zero.

    Args:
        width (int): Width, in pixels, of the image the line will be drawn on.
        t (int): Latent time index to mark.
        latent_width (int): Width of the latent time grid ``t`` is expressed in.

    Returns:
        Pixel x-coordinate, clamped to ``[0, width - 1]``.
    """
    x = round((t + 0.5) / max(latent_width, 1) * width)
    return min(max(x, 0), max(width - 1, 0))


def _draw_location_line(img: Image.Image, x: int) -> None:
    r"""Draws a vertical line at pixel column ``x``, in place.

    Args:
        img (Image): Image to draw on, modified in place.
        x (int): Pixel x-coordinate of the line.
    """
    ImageDraw.Draw(img).line([(x, 0), (x, img.height)], fill="cyan", width=2)


def crop_to_percentile(
    img: Image.Image,
    sim_map: np.ndarray,
    percentile: float,
    location: tuple[int, int] | None = None,
    latent_width: int | None = None,
    draw_location_line: bool = False,
    **kwargs,
) -> Image.Image:
    r"""Crops an image based on a bounding box computed on the similarity map with a given percentile.

    Args:
        img (Image): Original image.
        sim_map (Numpy array): Similarity map, normalized between 0.0 and 1.0.
        percentile (float): Crop percentile.
        location (tuple[int, int], optional): Resolved ``(h, w)`` prototype location; only its
            time component ``w`` is used. Default: None.
        latent_width (int, optional): Width of the latent time grid ``location``'s ``w`` is
            expressed in. Default: None.
        draw_location_line (bool, optional): If True (and ``location``/``latent_width`` are
            given), draws a vertical line marking the rescaled location. Silently skipped if
            the location falls outside the crop. Default: False.

    Returns:
        Cropped image.
    """
    assert 0 <= np.amin(sim_map) and np.amax(sim_map) <= 1.0, f"Expected normalized similarity map in {__name__}"
    x_min, x_max, y_min, y_max = compute_bbox(array=sim_map, threshold=1.0 - percentile)
    cropped = img.crop(box=(x_min, y_min, x_max, y_max))
    if draw_location_line and location is not None and latent_width is not None:
        x = _location_line_x(img.width, location[1], latent_width) - x_min
        if 0 <= x < cropped.width:
            _draw_location_line(cropped, x)
    return cropped


def bbox_to_percentile(
    img: Image.Image,
    sim_map: np.ndarray,
    percentile: float,
    thickness: int = 4,
    location: tuple[int, int] | None = None,
    latent_width: int | None = None,
    draw_location_line: bool = False,
    **kwargs,
) -> Image.Image:
    r"""Shows image with a bounding box computed on the similarity map with a given percentile.

    Args:
        img (Image): Original image.
        sim_map (Numpy array): Similarity map, normalized between 0.0 and 1.0.
        percentile (float): Crop percentile.
        thickness (int, optional): Rectangle thickness. Default: 4.
        location (tuple[int, int], optional): Resolved ``(h, w)`` prototype location; only its
            time component ``w`` is used. Default: None.
        latent_width (int, optional): Width of the latent time grid ``location``'s ``w`` is
            expressed in. Default: None.
        draw_location_line (bool, optional): If True (and ``location``/``latent_width`` are
            given), draws a vertical line marking the rescaled location. Default: False.

    Returns:
        Image with bounding box.
    """
    assert 0 <= np.amin(sim_map) and np.amax(sim_map) <= 1.0, f"Expected normalized similarity map in {__name__}"
    x_min, x_max, y_min, y_max = compute_bbox(array=sim_map, threshold=1.0 - percentile)
    # Copy image before drawing
    dst_img = img.copy()
    # Draw bounding box
    img_with_bbox = ImageDraw.Draw(im=dst_img)
    if x_max > x_min and y_max > y_min:
        # Handle the case when no bounding box is found
        img_with_bbox.rectangle(xy=((x_min, y_min), (x_max, y_max)), width=thickness, outline="yellow")
    if draw_location_line and location is not None and latent_width is not None:
        _draw_location_line(dst_img, _location_line_x(dst_img.width, location[1], latent_width))
    return dst_img


def heatmap(
    img: Image.Image,
    sim_map: np.ndarray,
    overlay: bool = False,
    percentile: float = 0,
    thickness: int = 4,
    location: tuple[int, int] | None = None,
    latent_width: int | None = None,
    draw_location_line: bool = False,
    **kwargs,
) -> Image.Image:
    r"""Converts a similarity map into a heatmap.

    Args:
        img (Image): Original image.
        sim_map (Numpy array): Similarity map, normalized between 0.0 and 1.0.
        overlay (bool, optional): If True, overlays the heatmap on top of original image. Default: False.
        percentile (float, optional): Selection percentile. Default: 0.0.
        thickness (int, optional): Rectangle thickness. Default: 4.
        location (tuple[int, int], optional): Resolved ``(h, w)`` prototype location; only its
            time component ``w`` is used. Default: None.
        latent_width (int, optional): Width of the latent time grid ``location``'s ``w`` is
            expressed in. Default: None.
        draw_location_line (bool, optional): If True (and ``location``/``latent_width`` are
            given), draws a vertical line marking the rescaled location. Default: False.

    Returns:
        Image with bounding box.
    """
    assert (img.height, img.width) == sim_map.shape, (
        f"Mismatching shapes between heatmap and original image: "
        f"expected ({img.height}, {img.width}) but found {sim_map.shape}"
    )
    assert 0 <= np.amin(sim_map) and np.amax(sim_map) <= 1.0, f"Expected normalized similarity map in {__name__}"
    sim_heatmap = applyColorMap((255 * sim_map).astype(np.uint8), COLORMAP_JET).astype(np.uint8)
    # Convert BGR format returned by OpenCV into RGB
    sim_heatmap = sim_heatmap[..., ::-1]

    if overlay:
        img_array = np.array(img)
        if img_array.ndim < 3:
            img_array = np.expand_dims(img_array, -1)
        sim_heatmap = (0.4 * sim_heatmap + 0.6 * img_array).astype(np.uint8)

    if percentile > 0.0:
        return bbox_to_percentile(
            Image.fromarray(sim_heatmap),
            sim_map,
            percentile=percentile,
            thickness=thickness,
            location=location,
            latent_width=latent_width,
            draw_location_line=draw_location_line,
        )
    result = Image.fromarray(sim_heatmap)
    if draw_location_line and location is not None and latent_width is not None:
        _draw_location_line(result, _location_line_x(result.width, location[1], latent_width))
    return result


SUPPORTED_VIEWING_FUNCTIONS = {
    "crop_to_percentile": crop_to_percentile,
    "bbox_to_percentile": bbox_to_percentile,
    "heatmap": heatmap,
}
