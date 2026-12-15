"""Image utility functions."""

import io
import os
import re
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy as np
from PIL import Image
import tifffile

from ..processing.speckles import remove_speckles


def long_path_safe(file_path):
    """
    Return a version of `file_path` that Windows can open even when it is longer than
    260 characters (the legacy MAX_PATH limit), which is easy to hit with deep
    instrument-export folders plus long slice filenames.

    Windows lifts that limit for paths written in the extended-length form `\\\\?\\C:\\...`
    (or `\\\\?\\UNC\\server\\share\\...` for network paths). That form requires an absolute
    path with backslashes only - `os.path.abspath` takes care of both. On other operating
    systems the path is returned unchanged.
    """
    if sys.platform != "win32":
        return file_path

    path = os.path.abspath(file_path)
    if path.startswith("\\\\?\\"):
        return path                             # already extended-length
    if path.startswith("\\\\"):
        return "\\\\?\\UNC\\" + path[2:]        # \\server\share\... -> \\?\UNC\server\share\...
    return "\\\\?\\" + path                     # X:\...            -> \\?\X:\...


# Threads used for file work that mostly WAITS - opening/reading files and listing folders.
# On a network share every file costs a fixed delay (seconds on a slow connection), during
# which the other threads keep their own requests going. Measured on a slow share: 32
# parallel slice reads were ~13x faster than one at a time, 8 were ~5x faster.
FILE_IO_THREADS = 32


def run_in_parallel(func, items, max_workers=FILE_IO_THREADS,
                    progress_callback=None, should_cancel=None):
    """
    Call func(item) for every item on a pool of threads, and return the results in the
    same order as `items` - or None if should_cancel() returned True.

    Only worth it for work that mostly waits for files (see FILE_IO_THREADS) - it doesn't
    speed up number crunching.

    progress_callback(done, total) and should_cancel() are called from the CALLING thread
    (never from the worker threads), at least every 0.1 s while waiting. So a GUI caller
    can update a progress dialog and keep its window responsive from them.

    An error raised by func is re-raised here.
    """
    items = list(items)
    total = len(items)
    results = [None] * total
    pool = ThreadPoolExecutor(max_workers=max(1, min(max_workers, total)))
    try:
        futures = {pool.submit(func, item): index for index, item in enumerate(items)}
        pending = set(futures)
        n_done = 0
        while pending:
            done, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
            for future in done:
                results[futures[future]] = future.result()  # re-raises an error from func
            n_done += len(done)
            if progress_callback is not None:
                progress_callback(n_done, total)
            if should_cancel is not None and should_cancel():
                return None
    finally:
        # After a cancel or an error: drop the calls that haven't started yet, and don't
        # wait for the running ones (on a slow share one call can take a minute) - they
        # finish in the background and their results are thrown away.
        pool.shutdown(wait=False, cancel_futures=True)
    return results


# Size of the pieces distinct_values() counts at a time: small enough that the int64 copy
# np.bincount makes of each piece stays ~128 MB, whatever the size of the image.
_DISTINCT_VALUES_CHUNK = 16 * 1024 * 1024


def distinct_values(image):
    """
    The sorted distinct values in `image` - the same result as np.unique(image).

    np.unique sorts a full copy of the image: ~12 s and 1 GB of extra memory per GB of
    volume. For 8- and 16-bit unsigned images (the usual type of segmented/label data)
    this counts how often each possible value occurs instead (np.bincount), one piece at
    a time - several times faster, without the full-size copy.
    """
    if image.dtype not in (np.uint8, np.uint16):
        return np.unique(image)
    flat = image.reshape(-1)  # a view (no copy) for a contiguous image
    counts = np.zeros(np.iinfo(image.dtype).max + 1, dtype=np.int64)
    for start in range(0, flat.size, _DISTINCT_VALUES_CHUNK):
        counts += np.bincount(flat[start:start + _DISTINCT_VALUES_CHUNK], minlength=counts.size)
    return np.flatnonzero(counts).astype(image.dtype)


def get_image_info(image_data):
    """
    Get basic information about an image.
    
    Args:
        image_data: numpy array
        
    Returns:
        dict with image info
    """
    return {
        'shape': image_data.shape,
        'dtype': str(image_data.dtype),
        'min': float(image_data.min()),
        'max': float(image_data.max()),
        'mean': float(image_data.mean())
    }

def load_multipage_tif(file_path):
    """
    Load one TIF file. Returns a 2D (Y, X) array if it's a single-page file, or a 3D
    (Z, Y, X) array if it's a multi-page file (e.g. an XCT volume saved as one stacked
    TIF).

    Standalone (no GUI dependency) so it can be called from a background QThread.
    Uses tifffile instead of PIL's Image.open()+.seek() loop - PIL re-scans the TIFF's
    page directory on every .seek() call, which is much slower for many-page volumes.
    """
    return tifffile.imread(long_path_safe(file_path))


def read_image_file(path):
    """
    Read one single-page image file (e.g. a 2D slice) into a numpy array.

    The whole file is fetched with ONE read and then decoded from memory. Image readers
    otherwise fetch a file in many small pieces, and on a network share every piece waits
    a full round trip to the server - 2-3x slower on a slow share.

    Decoded with PIL: unlike tifffile, PIL also reads LZW-compressed TIFFs without extra
    packages.
    """
    with open(long_path_safe(path), 'rb') as f:
        data = f.read()
    with Image.open(io.BytesIO(data)) as img:
        return np.array(img)


def _check_crop_fits(crop_box, shape_zyx, what):
    """Raise a clear error if crop_box (a CropBox) doesn't fit a volume of this (Z, Y, X) shape -
    numpy slicing would otherwise quietly return a smaller volume."""
    if not crop_box.fits_in(shape_zyx):
        raise ValueError(
            f"The crop (Z {crop_box.z_start}-{crop_box.z_stop - 1}, Y {crop_box.y_start}-{crop_box.y_stop - 1}, "
            f"X {crop_box.x_start}-{crop_box.x_stop - 1}) doesn't fit inside {what}, which is "
            f"{shape_zyx[2]} x {shape_zyx[1]} x {shape_zyx[0]} (X x Y x Z)."
        )


def load_slice_stack(slice_paths, crop_box=None, progress_callback=None, should_cancel=None):
    """
    Read a list of single-page 2D image files, already in Z order, into one 3D
    (Z, Y, X) volume.

    The slices are read on FILE_IO_THREADS threads at once (see run_in_parallel), each
    straight into its place in the output array. That array is allocated once, so peak
    memory is the volume plus one slice per thread - not twice the volume, which a list
    of slices followed by np.stack() would need.

    Standalone (no GUI dependency) so it can be called from a background QThread.

    Args:
        slice_paths: the slice files, in Z order.
        crop_box: optional CropBox (processing/cropping.py), in the coordinates of the
            full stack. Only the slice files inside its Z range are read at all, and each
            is cropped in X/Y straight after reading - so memory only ever holds the
            cropped volume.
        progress_callback, should_cancel: optional, see run_in_parallel - progress counts
            slices read.

    Returns:
        the (Z, Y, X) volume, or None if should_cancel() returned True.

    Raises:
        ValueError: if a file isn't a 2D image, not every slice has the same shape, or
            the crop doesn't fit.
    """
    n_slices_total = len(slice_paths)
    if crop_box is not None:
        # Z is checked before reading anything (X/Y once the first slice is read, below).
        if not 0 <= crop_box.z_start < crop_box.z_stop <= n_slices_total:
            raise ValueError(
                f"The crop's Z range ({crop_box.z_start}-{crop_box.z_stop - 1}) doesn't fit inside "
                f"the slice stack, which has {n_slices_total} slices."
            )
        slice_paths = slice_paths[crop_box.z_start:crop_box.z_stop]
        yx = crop_box.slices(2)
    else:
        yx = (slice(None), slice(None))

    first_full = read_image_file(slice_paths[0])
    if first_full.ndim != 2:
        raise ValueError(
            f"Expected 2D slice files, but {os.path.basename(slice_paths[0])} has shape {first_full.shape}"
        )
    full_shape = first_full.shape
    if crop_box is not None:
        _check_crop_fits(crop_box, (n_slices_total,) + full_shape, "the slice stack")
    first = first_full[yx]

    volume = np.empty((len(slice_paths),) + first.shape, dtype=first.dtype)
    volume[0] = first

    def read_into_volume(z):
        slice_2d = read_image_file(slice_paths[z])
        if slice_2d.shape != full_shape:
            raise ValueError(
                f"Not all slices have the same shape: {os.path.basename(slice_paths[z])} is "
                f"{slice_2d.shape}, but {os.path.basename(slice_paths[0])} is {full_shape}"
            )
        volume[z] = slice_2d[yx]  # every thread writes its own slice, so they never overlap

    def on_progress(done, total):
        progress_callback(done + 1, total + 1)  # + 1: the first slice, read above

    finished = run_in_parallel(
        read_into_volume, range(1, len(slice_paths)),
        progress_callback=on_progress if progress_callback is not None else None,
        should_cancel=should_cancel,
    )
    return None if finished is None else volume


def binarize(image, foreground_value):
    """
    Process > Binarize: pixels equal to `foreground_value` become 1, everything else 0,
    as uint8. Needs one byte per voxel of extra memory, no more (the 0/1 comparison result
    is reused as the output).
    """
    return (image == foreground_value).view(np.uint8)


def load_volume(source, crop_box=None, foreground_value=None, speckles=None,
                progress_callback=None, should_cancel=None, speckle_progress_callback=None):
    """
    Load the 3D volume of ONE time step of a 4D dataset.

    `source` says where the volume is stored:
        - a path (str) to one multi-page TIFF file, or
        - a list of 2D slice file paths, already in Z order (one subfolder of slices,
          see File > Import Time Series).

    Every place that loads a time step goes through this function, so it works the same
    for both storage layouts, and the series' crop, binarization and speckle removal are
    applied in the same order everywhere.

    Args:
        source: see above.
        crop_box: optional CropBox to cut out of the volume, in the coordinates of the
            full volume. For a list of slices only the slice files inside its Z range are
            read (see load_slice_stack); a multi-page TIFF is read whole, then cropped.
        foreground_value: optional - binarize after loading (see binarize()).
        speckles: optional SpeckleSettings - remove speckles after binarizing (see
            processing/speckles.py).
        progress_callback, should_cancel: see run_in_parallel. progress_callback is only
            used for a list of slices (a multi-page TIFF is read in one go);
            should_cancel is also checked while removing speckles.
        speckle_progress_callback: optional f(done, total) while removing speckles (see
            remove_speckles).

    Returns:
        the (Z, Y, X) volume, or None if should_cancel() returned True.
    """
    if isinstance(source, (str, os.PathLike)):
        volume = load_multipage_tif(source)
        if crop_box is not None:
            if volume.ndim != 3:
                raise ValueError(f"Can't crop {os.path.basename(source)} in Z - it is not a 3D volume.")
            _check_crop_fits(crop_box, volume.shape, os.path.basename(source))
            # .copy(): a slice would keep the whole uncropped volume alive in memory
            volume = volume[crop_box.slices(3)].copy()
    else:
        volume = load_slice_stack(source, crop_box=crop_box,
                                  progress_callback=progress_callback, should_cancel=should_cancel)
        if volume is None:
            return None

    if foreground_value is not None:
        volume = binarize(volume, foreground_value)
    if speckles is not None:
        if remove_speckles(volume, speckles, progress_callback=speckle_progress_callback,
                           should_cancel=should_cancel) is None:
            return None
    return volume


# ---------------------------------------------------------------------------------------
# Finding image files in folders, sorted by a number in their names (File > Import ...).
# ---------------------------------------------------------------------------------------

TIFF_EXTENSIONS = ('.tif', '.tiff')

# Passed as `position` to number_in_name() / sort_by_number_in_name(): use the LAST number
# in each name, whatever its index - robust when names contain different amounts of numbers.
LAST_NUMBER = -1


def list_tiff_files(folder):
    """Names (not full paths) of the TIFF files directly inside `folder`, in alphabetical order."""
    return sorted(
        name for name in os.listdir(long_path_safe(folder))
        if name.lower().endswith(TIFF_EXTENSIONS)
    )


def list_slice_folders(folder, progress_callback=None, should_cancel=None):
    """
    The subfolders of `folder` that directly contain at least one TIFF file, each with
    the names of those TIFF files (= the slices of that volume).

    Only lists files - no image is opened. The subfolders are listed on several threads
    at once (see run_in_parallel): on a slow network share listing one folder of a few
    thousand files can take about a minute.

    Args:
        folder: the parent folder.
        progress_callback, should_cancel: optional, see run_in_parallel - progress counts
            subfolders listed.

    Returns:
        list of (subfolder_name, tiff_file_names), in alphabetical order of the subfolder
        names - or None if should_cancel() returned True.
    """
    with os.scandir(long_path_safe(folder)) as entries:
        subfolders = sorted(entry.name for entry in entries if entry.is_dir())

    file_lists = run_in_parallel(
        lambda name: list_tiff_files(os.path.join(folder, name)), subfolders,
        progress_callback=progress_callback, should_cancel=should_cancel,
    )
    if file_lists is None:
        return None
    return [(name, files) for name, files in zip(subfolders, file_lists) if files]


def number_in_name(name, position):
    """
    The number at `position` among all the numbers in `name` (left to right, counting
    from 0), or the last one for position=LAST_NUMBER. None if `name` doesn't have one
    there.

    e.g. number_in_name("scan_2024_t05.tif", 1) -> 5 ("2024" is position 0)
    """
    numbers = re.findall(r'\d+', name)
    if position == LAST_NUMBER:
        return int(numbers[-1]) if numbers else None
    return int(numbers[position]) if position < len(numbers) else None


def sort_by_number_in_name(names, position):
    """
    Sort names by the number at `position` in each name (see number_in_name).

    Returns:
        (rows, missing): rows is a list of (name, number) in ascending number order;
        missing lists the names that have no number at that position (left out of rows).
    """
    rows = []
    missing = []
    for name in names:
        number = number_in_name(name, position)
        if number is None:
            missing.append(name)
        else:
            rows.append((name, number))
    rows.sort(key=lambda row: row[1])
    return rows, missing


# ---------------------------------------------------------------------------------------
# Saving (File > Save As). Like load_multipage_tif, these have no GUI dependency, so they
# can run in a background QThread and report progress through `progress_callback`.
# ---------------------------------------------------------------------------------------

# Plain TIFF files are limited to 4 GB. Above this size (with some room left for the
# page headers) the file has to be written as a BigTIFF instead.
_BIGTIFF_THRESHOLD_BYTES = 2**32 - 2**25


def default_slice_names(stem, n_slices):
    """
    File names for saving the slices of a volume that has no original slice files, e.g.
    one opened from a single multi-page TIFF: "stem_0000.tif", "stem_0001.tif", ...

    The numbers are zero-padded (at least 4 digits) so the files sort in the right order
    in any file browser, and the folder can be read back with File > Import Single 3D
    Volume (from Z-Slice Files), which sorts by the number in each name.

    Args:
        stem: start of every file name, usually the original file name without extension.
        n_slices: number of slices (Z).

    Returns:
        list of n_slices file names (names only, no folder).
    """
    digits = max(4, len(str(n_slices - 1)))
    return [f"{stem}_{z:0{digits}d}.tif" for z in range(n_slices)]


def _as_tiff_page(page):
    """
    Return a 2D slice in a form every TIFF reader handles.

    Boolean images would be written as 1-bit TIFFs, which can't be appended page by page
    (see save_tiff) and which some programs open differently - so they are written as
    0/1 uint8 instead, the same values a binarized image has in the viewer.
    """
    return page.view(np.uint8) if page.dtype == bool else page


# Deflate compression level used by save_tiff(compress=True): 1 (fastest) - 9 (smallest).
# Measured on cropped segmented XCT data (3 labels): level 6 gave files ~20x smaller than
# uncompressed, level 1 ~12x, both writing a 0.7 GB volume in about a second.
DEFLATE_LEVEL = 6


def save_tiff(file_path, image, progress_callback=None, compress=False):
    """
    Save a 2D (Y, X) image, or a 3D (Z, Y, X) volume, as ONE TIFF file.

    A volume becomes a multi-page TIFF with one page per Z slice - the format
    File > Import Single 2D/3D Image reads (and Fiji/ImageJ opens as a stack).

    The pages are written one at a time, rather than with a single tifffile.imwrite()
    call, only so the caller can show progress while a large volume is being written.

    Args:
        file_path: where to write the file (.tif / .tiff).
        image: 2D or 3D numpy array.
        progress_callback: optional f(pages_written, total_pages), called after each page.
        compress: True compresses every page with Deflate ("zlib") - lossless, so every
            value is kept exactly, and much smaller for segmented/label images. tifffile
            reads it without extra packages (unlike LZW, which needs `imagecodecs`), and so
            does Fiji/ImageJ.
    """
    if image.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D image or a 3D volume, got an array with shape {image.shape}")

    pages = image[np.newaxis] if image.ndim == 2 else image  # a 2D image is a 1-page "volume"
    n_pages = pages.shape[0]
    bigtiff = image.nbytes > _BIGTIFF_THRESHOLD_BYTES

    if compress:
        # Compressed pages can't be appended with contiguous=True (below), so the pages are
        # handed to tifffile as a generator instead - still one page at a time, and still
        # written as ONE (Z, Y, X) image rather than Z separate ones.
        def pages_to_write():
            for z in range(n_pages):
                if progress_callback is not None and z > 0:
                    progress_callback(z, n_pages)  # page z - 1 is written once page z is asked for
                yield _as_tiff_page(pages[z])

        with tifffile.TiffWriter(long_path_safe(file_path), bigtiff=bigtiff) as tif:
            tif.write(
                pages_to_write(), shape=image.shape,
                dtype=np.uint8 if image.dtype == bool else image.dtype,
                photometric='minisblack',  # see the uncompressed branch below
                compression='zlib', compressionargs={'level': DEFLATE_LEVEL},
            )
        if progress_callback is not None:
            progress_callback(n_pages, n_pages)
        return

    with tifffile.TiffWriter(long_path_safe(file_path), bigtiff=bigtiff) as tif:
        for z in range(n_pages):
            # contiguous=True appends each page to the SAME image series, so the file reads
            # back as one (Z, Y, X) array instead of Z separate 2D images.
            # photometric='minisblack' = grayscale; without it tifffile may store a slice
            # that happens to be 3 or 4 pixels wide as an RGB(A) colour image.
            tif.write(_as_tiff_page(pages[z]), photometric='minisblack', contiguous=True)
            if progress_callback is not None:
                progress_callback(z + 1, n_pages)


def save_tiff_sequence(folder, image, file_names, progress_callback=None, compress=False):
    """
    Save every slice of a 3D (Z, Y, X) array as its own single-page TIFF file in `folder`:
    slice z is written to file_names[z].

    Files that already exist with those names are overwritten - the caller is
    responsible for asking the user first.

    Args:
        folder: existing folder to write into.
        image: 3D numpy array, one slice per file along axis 0.
        file_names: one file name per slice (names only, no folder), e.g. from
            default_slice_names() or the original slice files' names.
        progress_callback: optional f(files_written, total_files), called after each file.
        compress: True compresses every file with Deflate - lossless, see save_tiff. The
            slice-folder imports (PIL) read these files too.
    """
    if image.ndim != 3:
        raise ValueError(f"Expected a 3D (Z, Y, X) array, got an array with shape {image.shape}")
    if len(file_names) != image.shape[0]:
        raise ValueError(f"Got {len(file_names)} file names for {image.shape[0]} slices")

    compression = {'compression': 'zlib', 'compressionargs': {'level': DEFLATE_LEVEL}} if compress else {}
    n_slices = image.shape[0]
    for z, name in enumerate(file_names):
        path = long_path_safe(os.path.join(folder, name))
        tifffile.imwrite(path, _as_tiff_page(image[z]), photometric='minisblack', **compression)
        if progress_callback is not None:
            progress_callback(z + 1, n_slices)