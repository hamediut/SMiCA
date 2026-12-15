# SMiCA: Statistical Microstructure Characterisation & Analysis

A GUI application for analyzing microstructure images using correlation functions, Minkowski functionals, and other statistical/morphological descriptors, specifically designed for materials science and microstructure characterization.

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.10-blue)
![Status](https://img.shields.io/badge/status-alpha-orange)

## Features

### Image Loading & Large-Dataset Support

- **Single 2D/3D images**: open a binary TIF/TIFF file directly (multi-page TIFF = 3D volume).
- **3D volume from Z-slice folder**: assemble one 3D volume from a folder of 2D slice files.
- **Time series / 4D datasets from a folder**: each time step can be a single 2D slice, a full 3D volume (one multi-page TIFF), or a subfolder of 2D slices (one subfolder per time step), sorted by a number extracted from the file or subfolder names (with a range/select picker). Folders are listed and slice files read in parallel, so large datasets on slow network drives open much faster.
- **Time series of 3D volumes, one volume at a time**: a 4D dataset (e.g. dozens of XCT volumes) is never loaded as a whole - only the file paths are kept, the first time step is shown as a preview, and the calculations load, process, and discard one volume at a time. Peak memory stays at "one volume's worth" regardless of how many time steps there are, so datasets far larger than the RAM can be analysed. A crop, binarization and speckle removal chosen on the preview are applied to every volume as it is loaded, and `Preview Time Step` shows any other time step with them applied.
- **Interactive viewer**: slice slider for 3D volumes, 2D time series and the time step shown of a 4D time series, real-time pixel value on hover, coordinate tracking.
- **Long file paths**: images in deeply nested folders (paths over Windows' 260-character limit) load normally.

### Image Processing & Saving

- **Binarize**: pick the pixel value of the phase of interest; it becomes the foreground (1) and everything else the background (0).
- **Crop Box**: choose the box to keep by hand - in X/Y a square centered in the image (only its side is chosen) or any box, typed in or drawn on the image with the mouse (drag inside it to move it, drag its edges and corners to resize it), and for volumes a range of Z slices, optionally a cube. The box is shown on the image while choosing (dashed on slices outside the Z range), and the dialog doesn't block the viewer, so you can scroll through the slices to check that the box stays inside the sample. Works on 2D images, 2D time series (X/Y only), 3D volumes and 4D time series (the box is cut from every time step).
- **Remove Speckles**: clean isolated specks (segmentation noise, or structure below the resolution) out of a binary image before any analysis, so that every calculation uses the same cleaned image: isolated objects of the foreground up to N pixels/voxels are removed, and isolated objects of the background up to N pixels/voxels, enclosed by the foreground, are filled (default: both on, N = 1). Each speck adds +1 to the Euler characteristic (as much as a whole connected pore network), a one-voxel chord to the chord lengths, and a component to Connected Components: on a 2980 x 855 x 855 sandstone volume, 68 220 single pore voxels and 7 226 single solid voxels turned the pore space's Euler characteristic from -44 696 into +29 870. Objects are made of voxels sharing a face (6 neighbours; pixels sharing an edge in 2D) by default, the way the Minkowski Euler characteristic counts them; 26 (8 in 2D) can be chosen. The background always uses the other rule, the way the Euler characteristic counts holes and cavities. Works on 2D images, 2D time series (each frame on its own), 3D volumes of any size (cleaned in blocks of slices, with the same result as the whole volume at once) and 4D time series (every time step is cleaned as it loads; crop and binarize first). The window title says what was cleaned.
- **Save As**: save the image currently in the viewer, e.g. after binarizing, cropping or removing speckles, as losslessly compressed (Deflate) TIFFs - every value is kept, and segmented images become many times smaller:
  - *Image Sequence*: one TIFF file per slice in a chosen folder. Slices keep their original file names (or `<name>_0000.tif`, ... for a volume opened from one multi-page TIFF), so each slice keeps its original slice number, also after cropping.
  - *Single Image*: one TIFF file - a multi-page TIFF for a 3D volume.
  - *Time Series*: for a 4D time series, one multi-page TIFF per time step, named after its subfolder or file, cropped (and binarized and cleaned of speckles, if it was) - only the slices inside the crop are read. Meant for large datasets: read them once, then work from compact local files (import the folder again with "a full 3D volume" per time step). An export can be cancelled and continued later; an `export_info.json` records how the files were made.

### Statistical Microstructure Descriptors (SMDs)

- Two-point correlation function (S2) and its scaled form (F2), in 2D and 3D.
- Two-point cluster function (C2), in 2D and 3D, scaled as C2(r)/C2(0) like the lineal-path function.
- Additional 2D polytope functions: P3H, P3V (triangles), P4 (square), P6 (hexagon).
- Lineal-path function (L), in 2D and 3D.
- S2 follows the standard periodic convention (Torquato 2002) everywhere it is used - SMDs, REV/RES and chord length - and works on non-square images.
- **Evolution across a stack**: compute any of the above independently on every slice/time-step of a 3D or 4D dataset, with Omega and Delta-Omega evolution metrics relative to a reference slice. For the Z-slices of a 3D volume, an optional **Average** tab shows every function averaged over all slices.
- JIT-compiled with Numba for performance.

### Chord Length

- Mean chord length via the S2 slope (r=0) and via direct run-length sampling, plus the chord-length distribution p(z), for a single 2D/3D image.
- Evolution across a 3D/4D stack, with an interactive slice picker for comparing chord-length distributions.
- Results in physical units: the pixel/voxel size and unit are set in the settings dialog (or "pixels/voxels"). The calculation itself works in pixels; lengths are multiplied by the pixel size, p(z) divided by it.
- p(z) is a probability density: the fraction of chords per unit of length (e.g. in µm⁻¹), normalized over all chords.
- The bin width and the longest chord length shown are set in the results window, and the plot updates right away. The bin width is a whole number of pixels/voxels - chord lengths are whole numbers of pixels, so this keeps the histogram free of binning artefacts. By default the plot covers 99% of the chords.
- `Export Data as CSV`: the distribution as drawn (bin edges, centers, p(z)), or the mean chord lengths on the Mean tab of the evolution window.

### Representative Elementary Volume/Size (REV/RES)

- REV (3D) / RES (2D) analysis using S2 and F2 across randomly sampled sub-volumes, following [Amiri et al., 2024](https://doi.org/10.1029/2024JH000178).
- A progress bar in the status bar shows how far the calculation is (in percent) and about how long is left.
- The curves of the whole image and of every sub-volume size (mean and standard deviation over the random samples) can be exported as CSV - S2 or F2, whichever tab is shown.

### Minkowski Functionals

- 2D: area, perimeter, Euler characteristic (plus area fraction - the phase fraction of the foreground - specific perimeter, specific Euler characteristic).
- 3D: volume, surface area, mean curvature, Euler characteristic (plus volume fraction - the phase fraction of the foreground, i.e. the porosity when the foreground is the pore space - specific surface area, specific mean curvature, specific Euler characteristic).
- Computed via [QuantImPy](https://github.com/boeleman/quantimpy), with the library's internal Mecke-normalization constants corrected back out so the reported values are the true physical/topological quantities (matching the classical integral-geometry definitions), not QuantImPy's raw normalized output. The area/volume is the count of foreground pixels/voxels (QuantImPy leaves out the last row and column), so the area and volume fractions equal the phase fraction.
- The 3D mean curvature (the integral of (k1 + k2)/2 over the surface) is computed by this app, with the same method as QuantImPy (Crofton's formula over 13 lattice directions; Ohser & Mücklich, 2000; Lang et al., 2001). QuantImPy's own value is wrong for concave surfaces: a negative count is stored in an unsigned integer and wraps around to a huge positive number. The mean curvature is positive for convex shapes (grains) and negative for concave ones (cavities, the pore space around grains); the background always has exactly minus the foreground's value. Accuracy is about 1% for structures without a preferred direction; structures lined up with the image axes come out lower (a cylinder along Z: 0.93 x its true value).
- 3D volumes of any size: QuantImPy crashes on volumes of more than 2^31 voxels (e.g. 2980 x 855 x 855), so a volume is passed to it in Z-chunks that share one slice. This gives the same result as the whole volume and needs much less memory.
- Segmentation noise: each isolated speck of either phase adds +1 to the Euler characteristic, so thousands of them can change its sign. Clean them first with `Process > Remove Speckles` (see above).
- Single-image results in a table with CSV export, or evolution across a 2D/3D time series or 4D dataset (4D: one volume loaded at a time, as above).

### Connected Components & Shape Measurements

- **Connected components** of the foreground phase in 2D (4- or 8-connectivity) and 3D (6-, 18- or 26-connectivity), shown in the viewer with one color per component (toggle with *Show Connected Components Colors*).
- **Measurements** per component, in physical units (pixel/voxel size and unit), with a minimum-size filter:
  - 2D: size, equivalent diameter, aspect ratio, perimeter, specific perimeter, circularity.
  - 3D: size, equivalent diameter, aspect ratio, surface area, specific surface area, sphericity, elongation, flatness, inclination and azimuth (orientation).
- **Results table**: sort by any column, plot a histogram of any column (maximum-value percentile, number of bins, optional log-scale y-axis), and delete selected components with a right-click. Clicking OK keeps the remaining components as the new working image, so the other analyses run on what's left. Export the table as CSV.


### Data Export & Visualization

- Matplotlib-based plotting for every result type, with tabs for multi-function/multi-tab results.
- Every saved figure has the same paper-ready style - the same fonts, line widths and size per panel, at 500 dpi - so figures from different analyses match in a publication.
- Save plots as PNG, JPEG, or PDF; export underlying data as CSV.


## Installation

### Option 0: Windows Installer (no Python required)

For Windows users who just want to run the application - no Python, no dependencies,
no command line - download the latest `SMiCA_Setup.exe` from the
[Releases page](https://github.com/hamediut/SMiCA/releases), run it, and follow the
wizard. It installs the app, a Start Menu shortcut, and an uninstaller like any normal
Windows program.

The rest of this section (Options 1/2) is for running from source instead - e.g. for
development, or on macOS/Linux, which the installer doesn't support.

### Prerequisites

- Python 3.10 (tested; 3.9 should also work). Newer versions don't work yet: the
  Minkowski dependency QuantImPy only ships prebuilt packages up to Python 3.10.
- Conda (Anaconda or Miniconda) recommended

`requirements.txt` lists what the app needs to run. For development (running the tests
and notebooks, or building the Windows installer), install `requirements-dev.txt`
instead - it includes `requirements.txt` plus pytest, ipykernel, joblib and PyInstaller.

### Option 1: Using Conda (Recommended)

```bash
# Clone the repository
git clone https://github.com/hamediut/SMiCA.git
cd SMiCA

# Create and activate conda environment
conda create -n gui_micro python=3.10
conda activate gui_micro

# Install dependencies (requirements-dev.txt instead for development)
pip install -r requirements.txt

# Install the package in development mode
pip install -e .
```

### Option 2: Using pip with virtual environment

```bash
# Clone the repository
git clone https://github.com/hamediut/SMiCA.git
cd SMiCA

# Create virtual environment (with Python 3.10 - see Prerequisites)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

> **Note on licensing**: this project is MIT-licensed, but the Minkowski functionals feature depends on [QuantImPy](https://github.com/boeleman/quantimpy), which is GPLv3+. It's used as an ordinary installed dependency (not vendored source), which keeps this project's own code MIT while still being able to use it - see `requirements.txt` for details and the citation to use if you publish results computed with it.

## Usage

### Running the Application

> If you used the Windows installer (Option 0 above), skip this - just launch SMiCA
> from the Start Menu. The two methods below are for running from a source install
> (Options 1/2) instead.

#### Method 1: Run as an installed package (for using the app)

```bash
micro-gui
```

This only works after `pip install -e .` has been run once (see Installation above) - that step registers `micro-gui` as a command in your environment (on Windows it creates `micro-gui.exe` in the environment's `Scripts` folder; on Linux/Mac a `micro-gui` script in `bin`). Once installed, as long as the environment is activated, typing `micro-gui` launches the app **from any directory** - you don't need to be inside the cloned repo, and you don't need to know anything about how the source code is organized. This is the way to run the app day-to-day once it's installed, e.g. for a user who just wants to use it rather than edit its code.

#### Method 2: Run the entry-point script directly (for development)

```bash
python ImageViewer.py
```

This is what you'd use while actively editing the source in an editor like VS Code - it does **not** require `pip install -e .` at all, only the dependencies from `requirements.txt`. It works because `ImageViewer.py` sits at the repo root and imports `src.micro_gui` directly, so it only needs to be run from the repo root with the dependencies installed. Any change you make to the source under `src/micro_gui/` takes effect the next time you run this command - nothing needs to be reinstalled.

### Basic Workflow

1. **Load data** (`File` menu):
   - `Import Single 2D/3D Image` (`Ctrl+O`) - one TIF/TIFF file (a multi-page TIFF is a 3D volume).
   - `Import Single 3D Volume (from Z-Slice Files)` - assemble one volume from a folder of 2D slices.
   - `Import Time Series/4D Dataset (2D or 3D per step)` - a folder of multiple time steps: 2D slice files, 3D volume files, or one subfolder of 2D slices per time step (picked automatically when the folder only holds subfolders). For 3D volumes only the first time step is loaded, as a preview; the calculations load the others one at a time.
   - For 3D data, use the slice slider to navigate; for a 4D time series, `Process > Cropping > Preview Time Step` shows another time step.

   <img src="docs/Screenshot_MainWindow.png" width="700" alt="Main window with an image loaded">

2. **Prepare the image** (`Process` menu):
   - `Binarize` - pick which pixel value is the foreground; everything else becomes background. Needed for multi-label (segmented) images before running the analyses.
   - `Cropping > Crop Box (X, Y and Z)...` - crop by hand: a centered square or any box (typed in, or drawn on the image with `Draw rectangle`), plus a range of Z slices for volumes.
   - `Cropping > Preview Time Step...` - for a time series of 3D volumes: show another time step with the crop, binarization and speckle removal applied, e.g. to check the crop still fits the sample there.
   - `Remove Speckles...` - after binarizing (and cropping): remove isolated foreground specks and fill isolated background specks, up to a chosen size (default 1 pixel/voxel each).

3. **Run an analysis**:
   - `SMDs > Calculate SMDs` (or `Calculate Slice Evolution` for a stack) - select which functions to compute.

     <img src="docs/SliceTimeEvolutionSetting.png" width="500" alt="Slice/time evolution settings dialog - selecting which SMDs to compute on an imported time series">

   - `SMDs > Calculate Chord Length` (or `Calculate Chord Length Evolution`) - set the pixel/voxel size and unit; the bin width and the longest chord length shown are chosen in the results window.
   - `REV/RES > Calculate REV/RES` (`Ctrl+R`).
   - `Image Analysis > Calculate Minkowski Functionals` - single image or evolution, automatically detected from what's loaded.

     <img src="docs/Screenshot_MinkowskiFunctionals.png" width="700" alt="Minkowski Functionals evolution results - Euler characteristic tab, raw and specific values across a 3D time series">

   - `Image Analysis > Calculate Connected Components...`, then `Image Analysis > Calculate Measurements...` - label the components of the foreground and measure their shape; the results table opens afterwards.

   Example evolution result (Omega/Delta-Omega across a time series):

   <img src="docs/TimeSeries-EvolutionResults.png" width="700" alt="Omega and Delta-Omega evolution plot across a time series">

4. **Export results**: every plot window has `File > Save Plot as Image` and `File > Export Data as CSV`; the Minkowski and connected-components results tables have their own `Save to CSV...` button.

5. **Save the processed image** (`File > Save As`, losslessly compressed TIFFs): `Image Sequence` (one TIFF per slice, keeping the original slice names), `Single Image` (one TIFF, multi-page for a 3D volume), or `Time Series` for a 4D time series (one TIFF per time step, with the crop, binarization and speckle removal applied).


## Project Structure

```
SMiCA/
├── src/
│   └── micro_gui/           # Main package
│       ├── main.py          # Entry point
│       ├── gui/             # Main window, menus, and one settings-dialog/plot-window pair per analysis
│       ├── analysis/        # Analysis algorithms, no Qt dependency (SMDs, chord length, REV/RES, Minkowski functionals, connected components)
│       ├── processing/      # Image processing, no Qt dependency (cropping, speckle removal)
│       └── utils/           # Image loading/saving utilities, and the 4D time series export
├── tests/                   # Unit tests
├── notebooks/               # Validation/comparison notebooks
├── cpp_poly/                # Reference C++ implementation used to validate the Python/Numba polytope functions
├── installer/                # Windows installer build (see "Building the Windows Installer" below)
│   ├── SMiCA.iss             # Inno Setup script
│   └── redist/                # VC++ Redistributable goes here (not committed - see its README)
├── ImageViewer.py           # Entry-point script
├── SMiCA.spec               # PyInstaller build config
├── requirements.txt         # Packages the app needs to run
├── requirements-dev.txt     # requirements.txt + tools for tests, notebooks and building the installer
├── setup.py
├── LICENSE                  # MIT License
└── README.md
```

## Building the Windows Installer

This packages the app into `SMiCA_Setup.exe` - a standalone Windows installer that
needs no Python or dependencies on the target machine (see "Option 0" under
Installation above for the end-user side of this).

1. From the `gui_micro` conda environment (or any environment with
   `requirements-dev.txt` installed, which includes PyInstaller) at the repo root:
   ```bash
   pyinstaller --noconfirm --clean SMiCA.spec
   ```
   This produces `dist/SMiCA/`, a folder containing `SMiCA.exe` and every dependency
   it needs.

2. Download the Microsoft VC++ Redistributable and save it as
   `installer/redist/vc_redist.x64.exe` - see `installer/redist/README.md` for the
   link. (One-time step; skip if it's already there from a previous build.)

3. Compile the installer with [Inno Setup](https://jrsoftware.org/isinfo.php)
   (`winget install JRSoftware.InnoSetup`):
   ```bash
   ISCC.exe installer/SMiCA.iss
   ```
   This produces `installer/output/SMiCA_Setup.exe` - the file to attach to a
   [GitHub Release](https://github.com/hamediut/SMiCA/releases).

Neither `dist/`, `build/`, nor `installer/output/` are committed to the repository -
they're regenerated by the steps above. Note that the app is deliberately built as a
console-subsystem executable with its console window detached at runtime (see the
comments in `SMiCA.spec` and `main.py`), rather than as a windowed-subsystem exe -
that combination was found to crash Qt6Core.dll on startup.


## Citation

If you use this software in your research, please cite:

```bibtex
@software{smica_2025,
  title = {SMiCA: Statistical Microstructure Characterisation & Analysis},
  author = {Hamed Amiri},
  year = {2025},
  url = {https://github.com/hamediut/SMiCA}
}
```

If you use the Minkowski functionals feature, please also cite QuantImPy:

```bibtex
@article{boelens2021quantimpy,
  title = {QuantImPy: Minkowski functionals and functions with Python},
  author = {Boelens, Arnout M.P. and Tchelepi, Hamdi A.},
  journal = {SoftwareX},
  volume = {16},
  pages = {100823},
  year = {2021},
  doi = {10.1016/j.softx.2021.100823}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details. Note that the optional Minkowski functionals feature depends on QuantImPy, which is GPLv3+ (see "Note on licensing" under Installation).

## Acknowledgments

- Built with [PySide6](https://wiki.qt.io/Qt_for_Python) for the GUI
- Uses [Numba](https://numba.pydata.org/) for performance optimization
- Minkowski functionals computed with [QuantImPy](https://github.com/boeleman/quantimpy)
- Visualization powered by [Matplotlib](https://matplotlib.org/)


## Version History

- **v0.5.1** (2026-12) - Fix REV/RES in the installed app, with a progress bar
  - Fix: REV (3D) and RES (2D) failed in the installed app with "[WinError 6] The handle is invalid" (they worked when run from source). The app hides its console window at startup, and REV/RES printed progress messages to that closed console. They no longer print anything, and anything else the app prints now goes nowhere instead of failing
  - REV/RES show their progress in the status bar: a progress bar in percent, with the estimated time left. The S2 of the whole image counts by its size, so the bar moves evenly also while that (usually longest) step runs
- **v0.5.0** (2026-12) - Remove Speckles: clean segmentation noise once, before any analysis
  - `Process > Remove Speckles`: remove isolated specks of the foreground and fill isolated specks of the background, up to a chosen size (default 1 pixel/voxel each, face connectivity), before any analysis - so segmentation noise no longer swamps the Euler characteristic, and every analysis uses the same cleaned image. For 2D images, 2D time series, 3D volumes of any size and 4D time series (applied to every time step as it loads, and recorded in `export_info.json` by `Save As > Time Series`)
- **v0.4.1** (2026-12) - Minkowski functionals: no crash on large 3D volumes, correct mean curvature for concave structures
  - Fix: 3D Minkowski functionals no longer crash the program on volumes of more than 2^31 voxels (e.g. a 4D time step of 2980 x 855 x 855); they are computed in Z-chunks, with the same result and less memory
  - Fix: 3D mean curvature is now right for concave structures (cavities, pore space). QuantImPy returned a huge positive number whenever a count that should be negative wrapped around in an unsigned integer; the app now computes the mean curvature itself with signed counts. Convex structures inside the image give the same values as before; for structures cut by the image border the values change very slightly (0.004% on a 2980 x 855 x 855 sandstone volume)
- **v0.4.0** (2026-12) - Large 4D datasets, manual cropping, compressed saving, chord length in physical units
  - Import time series where each time step is a subfolder of 2D slices; folders listed and slices read in parallel (much faster on network drives), with progress and Cancel while loading
  - `Process > Cropping > Crop Box`: centered square or any box in X/Y (typed or drawn on the image), Z range or cube for volumes - for 2D images, 2D/4D time series and 3D volumes. It replaces `Crop Center`, which has been removed
  - Crop Box and Binarize for 4D time series - applied to every volume as it loads; `Preview Time Step` to check another time step
  - Time series of 3D volumes are always loaded one volume at a time (the "Low-memory mode" checkbox and the time slider are gone); opening a single TIFF with more than 3 dimensions is refused with a hint to import it as a time series
  - `File > Save As > Time Series`: one TIFF per time step with the crop applied, can be cancelled and continued
  - Every `Save As` writes losslessly compressed (Deflate) TIFFs
  - REV/RES results: `Export Data as CSV` for the tab shown, S2 or F2 (whole image, mean and standard deviation per size)
  - Scaled C2 is now C2(r)/C2(0) (was C2(r)/S2(r)), consistent with the other scaled curves
  - Faster check of whether an image is binary
  - Minkowski functionals: area/volume now count every foreground pixel/voxel (the last row, column and slice were left out), so the area and volume fractions equal the phase fraction; both are labelled "(phase fraction)" in the table, plot and CSV, and the 3D "porosity" is now called "volume fraction"
  - Chord length: results in physical units (pixel/voxel size and unit in the settings dialog, instead of the number of bins). The bin width (in whole pixels, which removes the zigzag the old bins gave) and the longest chord length shown (default: 99% of the chords) are set in the results window. p(z) is normalized over all chords and labelled as a probability density. The single-image window gets `Export Data as CSV`, and the evolution export now saves what is drawn (it saved the histogram made during the calculation)
- **v0.3.0** (2026-11) - Connected components, cropping and saving images
  - Connected components analysis (2D/3D) with shape measurements, a color view, and a results table that can be sorted, plotted as histograms, and used to delete components
  - `Process > Cropping > Crop Center`: largest box that lies inside a cylindrical sample
  - `File > Save As`: save the current image as an image sequence or as a single (multi-page) TIFF
  - SMDs: periodic S2 convention everywhere (SMDs, REV/RES, chord length), support for non-square images, and an Average tab in the slice evolution of a 3D volume
  - Paper-ready plot style shared by every saved figure
  - Fixes: Minkowski `Save to CSV` button, long file paths on Windows, reading 2D images, connected components bugs
  - No more "Success" pop-ups after saving plots or exporting CSV files
  - `requirements-dev.txt` for development setups; Python 3.10 documented as the supported version
- **v0.2.0** (2026-07) - Major feature expansion
  - Minkowski functionals (2D/3D, single image and evolution across a stack/4D dataset)
  - Chord length calculation (single image and evolution)
  - Low-memory streaming mode for large 4D datasets (many large 3D volumes)
  - Progress bars with time estimates for evolution-style calculations
  - Reorganized menus (`Image Analysis` menu added)
  - Standalone Windows installer (`SMiCA_Setup.exe`) - no Python or dependencies needed
- **v0.1.0** (2025-01-17) - Initial alpha release
  - Basic 2D/3D image loading
  - SMDs calculation
  - REV/RES analysis
  - Plot visualization and export

---

**Note**: This is an alpha version under active development. APIs and features may change.
