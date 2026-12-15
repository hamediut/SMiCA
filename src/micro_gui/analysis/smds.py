"""
SMDS (Second-order Moment Density Statistics) calculation module.

This module provides functions for calculating two-point correlation functions
and SMDS values for binary microstructure images in 2D and 3D.
"""
import os
import math
import shutil
import warnings
import subprocess
from glob import glob
import numpy as np
from numba import jit
from typing import Tuple
from tqdm import tqdm

import pandas as pd
from typing import List, Dict, Optional

# import GooseEYE # for 2-point cluster function


@jit(nopython=True)
def two_point_correlation(im: np.ndarray, dim: int, var: int = 1) -> np.ndarray:
    """
    Compute the two-point correlation (second-order moment) for a 2D binary image.

    This function calculates the probability that two points separated by a distance r
    in a specified direction both belong to the same phase (defined by var).

    Args:
        im: 2D binary image array (values should be 0 and 1)
        dim: Direction for correlation calculation
            - 0: x-direction
            - 1: y-direction
        var: Pixel value of the phase of interest (default: 1)

    Returns:
        2D array containing correlation values for each direction and distance

    Note:
        Uses Numba JIT compilation for performance optimization.
    """
    if dim == 0:  # x-direction
        dim_1 = im.shape[1]  # y-axis
        dim_2 = im.shape[0]  # x-axis
    elif dim == 1:  # y-direction
        dim_1 = im.shape[0]  # x-axis
        dim_2 = im.shape[1]  # z-axis

    two_point = np.zeros((dim_1, dim_2))
    for n1 in range(dim_1):
        for r in range(dim_2):
            lmax = dim_2 - r
            for a in range(lmax):
                if dim == 0:
                    pixel1 = im[a, n1]
                    pixel2 = im[a + r, n1]
                elif dim == 1:
                    pixel1 = im[n1, a]
                    pixel2 = im[n1, a + r]

                if pixel1 == var and pixel2 == var:
                    two_point[n1, r] += 1
            two_point[n1, r] = two_point[n1, r] / float(lmax)
    return two_point


@jit(nopython=True)
def two_point_correlation3D(im: np.ndarray, dim: int, var: int = 1) -> np.ndarray:
    """
    Compute the two-point correlation (second-order moment) for a 3D binary image.

    This function calculates the probability that two points separated by a distance r
    in a specified direction both belong to the same phase (defined by var).

    Args:
        im: 3D binary image array (values should be 0 and 1)
        dim: Direction for correlation calculation
            - 0: x-direction
            - 1: y-direction
            - 2: z-direction
        var: Pixel value of the phase of interest (default: 1)

    Returns:
        3D array containing correlation values for each direction and distance

    Note:
        Uses Numba JIT compilation for performance optimization.
    """
    if dim == 0:  # x-direction
        dim_1 = im.shape[2]  # y-axis
        dim_2 = im.shape[1]  # z-axis
        dim_3 = im.shape[0]  # x-axis
    elif dim == 1:  # y-direction
        dim_1 = im.shape[0]  # x-axis
        dim_2 = im.shape[1]  # z-axis
        dim_3 = im.shape[2]  # y-axis
    elif dim == 2:  # z-direction
        dim_1 = im.shape[0]  # x-axis
        dim_2 = im.shape[2]  # y-axis
        dim_3 = im.shape[1]  # z-axis

    two_point = np.zeros((dim_1, dim_2, dim_3))
    for n1 in range(dim_1):
        for n2 in range(dim_2):
            for r in range(dim_3):
                lmax = dim_3 - r
                for a in range(lmax):
                    if dim == 0:
                        pixel1 = im[a, n2, n1]
                        pixel2 = im[a + r, n2, n1]
                    elif dim == 1:
                        pixel1 = im[n1, n2, a]
                        pixel2 = im[n1, n2, a + r]
                    elif dim == 2:
                        pixel1 = im[n1, a, n2]
                        pixel2 = im[n1, a + r, n2]

                    if pixel1 == var and pixel2 == var:
                        two_point[n1, n2, r] += 1
                two_point[n1, n2, r] = two_point[n1, n2, r] / float(lmax)
    return two_point


def calculate_s2(image_data: np.ndarray) -> np.ndarray:
    """
    Calculate S2 (SMDS) values from 2D image data.

    This function computes the two-point correlation in multiple directions
    and returns the averaged S2 values as a function of distance.

    Non-periodic: each row/column only uses the pairs that fit inside the image, divided
    by their number (N - r). NOT used by the GUI - the app uses the periodic
    calculate_s2_periodic() everywhere (polytope plots, REV/RES, Chord Length; Torquato
    2002, Sec. 12.5.1). Kept as a non-periodic reference estimator (tests, notebooks);
    the two differ slightly at large r.

    Args:
        image_data: 2D binary image array (values should be 0 and 1)

    Returns:
        1D array of averaged S2 values

    Example:
        >>> import numpy as np
        >>> img = np.random.randint(0, 2, size=(100, 100))
        >>> s2 = calculate_s2(img)
        >>> print(s2.shape)  # Will be approximately (50,)
    """
    # Take average of directions; use half of the image size in the smallest dimension
    Nr = min(image_data.shape) // 2

    # S2 in x-direction
    two_pt_dim0 = two_point_correlation(image_data, dim=0, var=1)
    # S2 in y-direction
    two_pt_dim1 = two_point_correlation(image_data, dim=1, var=1)

    

    S2_x = np.average(two_pt_dim1, axis=0)[:Nr]
    S2_y = np.average(two_pt_dim0, axis=0)[:Nr]
    S2_average = ((S2_x + S2_y) / 2)[:Nr]

    return S2_average


def calculate_s2_3d(images: np.ndarray, directional: bool = False) -> np.ndarray:
    """
    Calculate average two-point correlation in 3D.

    This function calculates S2 values for 3D image volumes by computing
    correlations in all three principal directions and averaging them.

    Non-periodic, like calculate_s2(). NOT used by the GUI - the app uses the periodic
    calculate_s2_periodic_3d() everywhere. Kept as a non-periodic reference estimator
    (tests, notebooks).

    Args:
        images: 3D binary image array (values should be 0 and 1)
            Shape: (depth, height, width)
        directional: If True, return directional correlations separately
            (currently not implemented, reserved for future use)

    Returns:
        1D array of averaged S2 values across all three directions

    Note:
        The correlation function is calculated from r=0 to half of the
        smallest dimension in the image. For instance, if the image shape
        is (512, 256, 256), the S2 size will be 128.

    Example:
        >>> import numpy as np
        >>> img_3d = np.random.randint(0, 2, size=(100, 100, 100))
        >>> s2_3d = calculate_s2_3d(img_3d)
        >>> print(s2_3d.shape)  # Will be (50,)
    """
    Nr = min(images.shape) // 2

    two_point_covariance = {}
    for j, direc in enumerate(["x", "y", "z"]):
        two_point_direc = two_point_correlation3D(images, dim=j, var=1)
        two_point_covariance[direc] = two_point_direc

    direc_covariances = {}
    for direc in ["x", "y", "z"]:
        direc_covariances[direc] = np.mean(
            np.mean(two_point_covariance[direc], axis=0), axis=0
        )[:Nr]

    average = (
        np.array(direc_covariances['x']) +
        np.array(direc_covariances['y']) +
        np.array(direc_covariances['z'])
    ) / 3

    return average

def cal_fn( polytope:np.ndarray, n:int)->np.ndarray:
    """Scaled polytope function f_n(r) from a raw Pn(r) curve:

        f_n(r) = (Pn(r) - phi^n) / (phi - phi^n),   phi = Pn(0)

    At r = 0 all n vertices sit on the same pixel, so Pn(0) = phi (the volume fraction);
    at large r they are uncorrelated, so Pn -> phi^n. f_n therefore goes from 1 at r = 0
    towards 0 once the structure has decorrelated. It is NOT forced to reach 0 at the last
    sampled r - a tail above 0 means the structure is still correlated at that distance,
    and small negative values around 0 are normal sampling noise.

    If the phase is absent (phi = 0) or fills the whole image (phi = 1) - e.g. an empty
    slice at the end of a stack, a small RES/REV crop that falls inside one phase, or an
    image that was not binarized (every non-zero label counts as the phase, so phi = 1) -
    there is no two-phase structure and f_n is undefined (0/0): the result is all NaN,
    returned without a RuntimeWarning.

    polytope: raw Pn curve, e.g. S2 or a higher-order polytope function (P3H, P3V, P4, P6).
    n: number of vertices of the polytope - 2 for S2, 3 for P3H/P3V, 4 for P4, 6 for P6."""
    phi = polytope[0]
    denominator = phi - phi ** n
    if denominator == 0:
        # phi = 0 or 1: undefined at EVERY r (see above) - all NaN, also at the always-0
        # odd-r entries of P3H/P3V, which would otherwise come out as -inf
        return np.full(np.shape(polytope), np.nan)
    return (polytope - phi ** n) / denominator

def calculate_s2_4d(images: np.ndarray, progress_callback=None):
    """
    Calculate S2 and scaled S2 (F2) for a stack of 3D volumes (e.g. the random subvolumes
    of one size in REV() - a stack of samples, not a time series), and summarise them per r.

    Each volume's S2 is the periodic S2 from calculate_s2_periodic_3d() (Torquato 2002,
    Sec. 12.5.1) - the same S2 the 3D polytope plots use - scaled with cal_fn(n=2).

    Args:
        images: 4D binary image array (values should be 0 and 1)
            Shape: (stack_number, depth, height, width)
        progress_callback: optional; called as progress_callback(done, total) while it
            runs, over the whole stack, in _s2_work() units.
    Returns:
    df_s2_grouped: a dataframe containing  average S2 values for all 3D volumes in the 4D stack.
    df_f2_grouped: a dataframe containing  average F2 values for all 3D volumes in the 4D stack.

    """
    s2_list = []
    f2_list = []
    work_per_volume = _s2_work(images.shape[1:])
    total_work = images.shape[0] * work_per_volume

    for i in range(images.shape[0]):
        s2_values = calculate_s2_periodic_3d(
            images[i],
            progress_callback=_shifted_progress(progress_callback, i * work_per_volume, total_work),
        )
        s2_list.append(s2_values)
        f2_list.append(cal_fn(s2_values, n = 2))
    # s2--------------------
    df_s2_list = []
    for k in np.arange(0, len(s2_list)):
        df_s2_list.append(pd.DataFrame(s2_list[k], columns = ['s2']))
    df_s2 = pd.concat(df_s2_list)
    df_s2['r'] = df_s2.index
    # df_s2_grouped = df_s2.groupby(['r']).agg( {'s2': [np.mean, np.std, np.size] } )
    df_s2_grouped = df_s2.groupby(['r']).agg( {'s2': ['mean', 'std', 'size'] } )
    
    # f2--------------------
    df_f2_list = []
    for k in np.arange(0, len(f2_list)):
        df_f2_list.append(pd.DataFrame(f2_list[k], columns = ['f2']))
    df_f2 = pd.concat(df_f2_list)
    df_f2['r'] = df_f2.index
    # df_f2_grouped = df_f2.groupby(['r']).agg( {'f2': [np.mean, np.std, np.size] } )
    df_f2_grouped = df_f2.groupby(['r']).agg( {'f2': ['mean', 'std', 'size'] } )

    return df_s2_grouped, df_f2_grouped

def REV(image: np.ndarray,
            img_size_list: List[int],
            n_rand_samples: int,
            progress_callback=None)-> Dict[str, pd.DataFrame]:

    """
    This function receives a 3D (XCT) image and calculates average S2 and F2 for the whole image and a number of random subvolumes.
    These average correlation functions can then be analysed to determine the REV for the image.
    S2 is the periodic S2 (calculate_s2_periodic_3d()), the same one the polytope plots use,
    and F2 is its scaled form cal_fn(S2, n=2).
    Parameters
    ----------
    image: np.ndarray
    This is the 3D image read as numpy array to do REV analysis on.

    img_size_list: List
    list of image sizes to calculate correlation functions. These sizes should be smaller than the whole image.

    n_rand_samples: int
    number of random images used for calculating REV. use 30 or more.

    progress_callback: optional
    called as progress_callback(done, total) while REV runs, so done / total is the fraction
    finished. Each S2 (of a subvolume or of the whole volume) counts by its amount of work
    (_s2_work()), so for a large volume most of the progress is the whole volume's S2.

    Returns
    --------
    It returns two dictionary: one for s2 (s2_3d_dict) and one for f2 (f2_3d_dict)
    """
    seed =33
    np.random.seed(seed)
    x_max, y_max, z_max = image.shape[:]

    s2_3d_dict = {}
    f2_3d_dict = {}

    size_work = [n_rand_samples * _s2_work((size, size, size)) for size in img_size_list]
    total_work = sum(size_work) + _s2_work(image.shape)
    work_before = 0  # work of the sizes already finished

    for image_size, work in zip(img_size_list, size_work):

        all_crops = np.zeros((n_rand_samples, image_size, image_size, image_size), dtype = np.uint8)
        for i in range(n_rand_samples):

            x = np.random.randint (0, x_max - image_size)
            y = np.random.randint (0, y_max - image_size)
            z = np.random.randint (0, z_max - image_size)

            crop_image = image[x:x + image_size, y:y + image_size, z:z + image_size]
            all_crops[i] = crop_image
            
        df_s2, df_f2 = calculate_s2_4d(
            all_crops,
            progress_callback=_shifted_progress(progress_callback, work_before, total_work),
        )
        s2_3d_dict[f'sub_{image_size}'] = df_s2
        f2_3d_dict[f'sub_{image_size}'] = df_f2
        work_before += work

    # calculate S2 and f2 for the whole volume
    s2_avg_original  = calculate_s2_periodic_3d(
        image, progress_callback=_shifted_progress(progress_callback, work_before, total_work)
    )
    f2_avg_original = cal_fn(s2_avg_original, n = 2)

    s2_3d_dict['original'] = s2_avg_original
    f2_3d_dict['original'] = f2_avg_original

        
    return s2_3d_dict, f2_3d_dict


## Funnctions for 2D RES analysis

def calculate_two_point_list(images:np.ndarray, progress_callback=None) -> List[np.ndarray]:
    """
    This function calculates S2 and its scaled form (F2) for each of n_imgs 2D images
    (e.g. the random crops of one size in RES()) and returns them as two lists.

    Each image's S2 is the periodic S2 from calculate_s2_periodic() (Torquato 2002,
    Sec. 12.5.1) - the same S2 the polytope plots use - scaled with cal_fn(n=2).

    Parameters:
    images: np.ndarray of shape (n_imgs, img_size, img_size)
    progress_callback: optional; called as progress_callback(done, total) while it runs,
        over all n_imgs images, in _s2_work() units.
    """
    s2_list = []
    f2_list = []
    work_per_image = _s2_work(images.shape[1:])
    total_work = images.shape[0] * work_per_image

    for i in range(images.shape[0]):
        s2_values = calculate_s2_periodic(
            images[i],
            progress_callback=_shifted_progress(progress_callback, i * work_per_image, total_work),
        )
        s2_list.append(s2_values)
        f2_list.append(cal_fn(s2_values, n= 2))

    return s2_list, f2_list


def list_to_df_two_point(s2_list:List[np.ndarray],
                         f2_list:Optional[List[np.ndarray]] = None
                         )-> pd.DataFrame:
    
    df_list = [pd.DataFrame(s2, columns = ['s2'] ) for s2 in s2_list]
    df = pd.concat(df_list)
    df['r'] = df.index
    df_grouped = df.groupby( ['r'] ).agg( {'s2': ['mean', 'std', 'size'] } )

    if f2_list is not None:
            
        df_f2_list = [pd.DataFrame(f2, columns = ['f2'] ) for f2 in f2_list]
        df_f2 = pd.concat(df_f2_list)
        df_f2['r'] = df_f2.index
        df_fn_grouped = df_f2.groupby( ['r'] ).agg( {'f2': ['mean', 'std', 'size'] } ) 

        return df_grouped, df_fn_grouped
    else:
        return df_grouped
    

def RES(image: np.ndarray,
            img_size_list: List[int],
            n_rand_samples: int,
            progress_callback=None)-> Dict[str, pd.DataFrame]:
    
    """
    This function receives a 2D binary image and calculates average S2 and F2 for the whole image and a number of random crops.
    These average correlation functions can then be analysed to determine the RES for the image.
    S2 is the periodic S2 (calculate_s2_periodic()), the same one the polytope plots use,
    and F2 is its scaled form cal_fn(S2, n=2).
    Parameters
    ----------
    image: np.ndarray
    This is the 2D binary image read as numpy array to do RES analysis on.

    img_size_list: List
    list of image sizes to calculate correlation functions. These sizes should be smaller than the whole image.

    n_rand_samples: int
    number of random images used for calculating REV. use 30 or more.

    progress_callback: optional
    called as progress_callback(done, total) while RES runs, so done / total is the fraction
    finished. Each S2 (of a crop or of the whole image) counts by its amount of work
    (_s2_work()), the same way as in REV().

    Returns
    --------
    It returns two dictionary: one for s2 (s2_dict) and one for f2 (f2_dict)
"""
    seed =33
    np.random.seed(seed)
    x_max, y_max = image.shape[:]

    s2_dict = {}
    f2_dict = {}

    size_work = [n_rand_samples * _s2_work((size, size)) for size in img_size_list]
    total_work = sum(size_work) + _s2_work(image.shape)
    work_before = 0  # work of the sizes already finished

    for image_size, work in zip(img_size_list, size_work):

        all_crops = np.zeros((n_rand_samples, image_size, image_size), dtype = np.uint8)
        for i in range(n_rand_samples):

            x = np.random.randint (0, x_max - image_size)
            y = np.random.randint (0, y_max - image_size)

            crop_image = image[x:x + image_size, y:y + image_size]
            all_crops[i] = crop_image
            
        s2_list, f2_list = calculate_two_point_list(
            all_crops,
            progress_callback=_shifted_progress(progress_callback, work_before, total_work),
        )

        s2_df, f2_df = list_to_df_two_point(s2_list, f2_list)


        s2_dict[f'sub_{image_size}'] = s2_df
        f2_dict[f'sub_{image_size}'] = f2_df
        work_before += work

    # calculate S2 and f2 for the whole image
    s2_avg_original  = calculate_s2_periodic(
        image, progress_callback=_shifted_progress(progress_callback, work_before, total_work)
    )
    f2_avg_original = cal_fn(s2_avg_original, n = 2)

    s2_dict['original'] = s2_avg_original
    f2_dict['original'] = f2_avg_original
        
    return s2_dict, f2_dict


###---------------------polytope functions using cpp code------------------------
class Microstructure:
    # init method
    def __init__(self, dims, ns):
        

        self.dims = dims  # number of dimensions (2 or 3)
        self.ns = ns  # number of samples per dimensions - all dims must have equal number of samples

        if dims == 2:  # 2D sample
            self.structure = np.ones((ns, ns))  # stores two-phase (binary) sampled microstructure
            self.sourceimage = np.ones((ns, ns))  # stores source image for self.structure
        elif dims == 3:  # 3D sample
            self.structure = np.ones((ns, ns, ns))
            self.sourceimage = np.ones((ns, ns, ns))
        else:  # only 2D or 3D are allowed
            raise Exception('Number of dimensions must be 2 or 3.')

    # Miscellanous class vars
    name = 'default_sample'  # sample name

    # dims = int(2)
    # ns = int(251)
    # structure = np.ones((ns, ns))
    # sourceimage = np.ones((ns, ns))

    def description(self):
        if self.dims == 2:
            desc_str = "Sample %s is a %dD microstructure with %d x %d pixels." % (
                self.name, self.dims, self.ns, self.ns)
        else:
            desc_str = "Sample %s is a %dD microstructure with %d x %d x %d pixels." % (
                self.name, self.dims, self.ns, self.ns, self.ns)
        return desc_str

    def volumefraction(self):
        self.ninclusion = 0  # number of inclusion/black pixels, assume black pixels have 0 value
        structure = self.structure
        # count inclusion pixels
        if self.dims == 2:
            for ix in range(self.ns):
                for iy in range(self.ns):
                    if structure[ix, iy] == 1: # pore =1, solid = 0
                        self.ninclusion += 1
        elif self.dims == 3:
            for ix in range(self.ns):
                for iy in range(self.ns):
                    for iz in range(self.ns):
                        if structure[ix, iy, iz] == 1:
                            self.ninclusion += 1
        # final volume fraction
        self.volfracvalue = self.ninclusion / (self.ns ** (self.dims))

    def list_inclusion_indeces(self):
        # set up
        self.volumefraction()
        inclist = np.zeros((self.dims, self.ninclusion), dtype=int)  # initiate array
        structure = self.structure  # get structure
        # get inclusion indeces
        iincl = 0
        if self.dims == 2:
            for ix in range(self.ns):
                for iy in range(self.ns):
                    if structure[ix, iy] == 1: #pore =1, solid=0
                        inclist[0, iincl] = ix
                        inclist[1, iincl] = iy
                        iincl += 1
        elif self.dims == 3:
            for ix in range(self.ns):
                for iy in range(self.ns):
                    for iz in range(self.ns):
                        if structure[ix, iy, iz] == 1:
                            inclist[0, iincl] = ix
                            inclist[1, iincl] = iy
                            inclist[2, iincl] = iz
                            iincl += 1
        # output
        self.inclusion_index_list = inclist

    def write_Mconfig(self, file_path=''):
        # check if inclusion list is there
        try:
            inclist = self.inclusion_index_list
        except ValueError:  # if not call listing method
            self.list_inclusion_indeces()
            inclist = self.inclusion_index_list

        # open files
        mconfig = 'Mconfig'
        extension = '.txt'
        myname = self.name
        filename = file_path + myname + '_' + mconfig + extension
        # filename = os.path.join(file_path, myname + '_' + mconfig + extension)

        file = open(filename, 'w')
        # print dims
        # print('%s' % self.ns, file=file)
        # print number of inclusion pixels
        print('%s' % self.ninclusion, file=file)
        # print inclusion index list
        for iincl in range(self.ninclusion):
            print('%s   %s' % (inclist[0, iincl], inclist[1, iincl]), file=file)
        # close file
        file.close()

    # calculating 2-point Correlation Function (S2)
    def estimate_twopoint_correlation(self, file_path='', cppcode_path='', runtime_path=os.getcwd(), verbose=False):
        # file info
        mconfig = 'Mconfig'
        extension = '.txt'
        myname = self.name
        currdir = os.getcwd()

        # Resolve to absolute paths (with the trailing separator these string-concatenation
        # paths expect) BEFORE chdir'ing anywhere. Without this, a caller-supplied relative
        # path (e.g. 'cpp_poly/512/runtime/output/') is interpreted relative to whatever the
        # current directory happens to be *after* the chdir below, not the directory the
        # caller actually meant - which breaks as soon as runtime_path itself is relative.
        file_path = os.path.abspath(file_path) + os.sep
        cppcode_path = os.path.abspath(cppcode_path) + os.sep
        runtime_path = os.path.abspath(runtime_path) + os.sep

        try:
            if runtime_path != currdir:
                os.chdir(runtime_path)

            file1name = runtime_path + mconfig + extension
            file2name = file_path + myname + '_' + mconfig + extension
            codepath = cppcode_path
            outputpath = file_path

            # check if Mconfig files exist
            if os.path.isfile(file2name):
    #             print('%s_Mconfig.txt file exists in: %s' % (self.name, file_path))
    #             print('Mconfig.txt file replaced in current directory')
    #             print('These are assumed to be the same: S2 estimation will proceed.')
                # Copy self.name_Mconfig.txt into Mconfig.txt
                shutil.copyfile(file2name, file1name)
            else:
    #             print('Writing %s_Mconfig.txt file in: %s' % (self.name, file_path))
    #             print('Writing Mconfig.txt file for sample %s in current directory' % (self.name))
                self.write_Mconfig(file_path=outputpath)
                # Copy self.name_Mconfig.txt into Mconfig.txt
                shutil.copyfile(file2name, file1name)

            # check if compiled C++ code is there
            cpp_executable = cppcode_path + 'L-S2_sample.2D'
            if os.path.isfile(cpp_executable):
                pass
            else:
                raise Exception('Executable L-S2_sample.2D not in: %s' % cppcode_path)

            # run C++ code
            cpp_output = subprocess.run(cpp_executable, capture_output=True)
            if verbose:
                print(cpp_output)
            if cpp_output.returncode != 0:
                raise RuntimeError(
                    f"L-S2_sample.2D exited with code {cpp_output.returncode}. "
                    f"stderr: {cpp_output.stderr!r}"
                )

            # load output from file into class attribute
            outputS2_file = runtime_path + 'TS2.txt'
            self.twopoint_corrfunc = np.loadtxt(outputS2_file)
        finally:
            # always return to the original directory, even if something above raised -
            # otherwise a failed call leaves the process cwd changed and every subsequent
            # call (which resolves its own paths relative to cwd) breaks too.
            os.chdir(currdir)

    # calculating n-Polytope functions
    def estimate_npolytope_functions(self, file_path='', cppcode_path='', runtime_path='', verbose=False):
        # file info
        mconfig = 'Mconfig'
        extension = '.txt'
        myname = self.name
        currdir = os.getcwd()

        # Resolve to absolute paths BEFORE chdir'ing anywhere - see the matching comment in
        # estimate_twopoint_correlation() above for why (relative paths silently break once
        # the process cwd has moved to runtime_path).
        file_path = os.path.abspath(file_path) + os.sep
        cppcode_path = os.path.abspath(cppcode_path) + os.sep
        runtime_path = os.path.abspath(runtime_path) + os.sep

        try:
            if runtime_path != currdir:
                os.chdir(runtime_path)

            file1name = runtime_path + mconfig + extension
            file2name = file_path + myname + '_' + mconfig + extension
            codepath = cppcode_path
            outputpath = file_path

            # check if Mconfig files exist
            if os.path.isfile(file2name):
    #             print('%s_Mconfig.txt file exists in: %s' % (self.name, file_path))
    #             print('Mconfig.txt file replaced in current directory')
    #             print('These are assumed to be the same: Pn estimation will proceed.')
                # Copy self.name_Mconfig.txt into Mconfig.txt
                shutil.copyfile(file2name, file1name)
            else:
    #             print('Writing %s_Mconfig.txt file in: %s' % (self.name, file_path))
    #             print('Writing Mconfig.txt file for sample %s in current directory' % (self.name))
                self.write_Mconfig(file_path=outputpath)
                # Copy self.name_Mconfig.txt into Mconfig.txt
                shutil.copyfile(file2name, file1name)

            # check if compiled C++ code is there
            cpp_executable = cppcode_path + '/Sample_Pn_UU'
            if os.path.isfile(cpp_executable):
                pass
            else:
                raise Exception('Executable Sample_Pn_UU not in: %s' % cppcode_path)

            # run C++ code
            cpp_output = subprocess.run(cpp_executable, capture_output=True)
            if verbose:
                print(cpp_output)
            if cpp_output.returncode != 0:
                # subprocess.run() does NOT raise on a non-zero/crashing return code by default,
                # so without this check a failed run (e.g. missing runtime DLLs for this 32-bit
                # MinGW build) silently falls through to loadtxt() below, which then reads
                # whatever old Sobj*.txt files happen to already be sitting in runtime_path.
                raise RuntimeError(
                    f"Sample_Pn_UU exited with code {cpp_output.returncode} (likely a missing "
                    f"runtime DLL, e.g. libgcc_s_dw2-1.dll / libstdc++-6.dll for this 32-bit "
                    f"MinGW build). stderr: {cpp_output.stderr!r}"
                )

            # load output from files into class attributes
            # S2
            outputS2_file = runtime_path + 'sobjS2.txt'
            self.polytope_S2 = np.loadtxt(outputS2_file)
            # L
            outputL_file = runtime_path + 'sobjL.txt'
            self.polytope_L = np.loadtxt(outputL_file)
            # P3V
            outputP3V_file = runtime_path + 'SobjTriV.txt'
            self.polytope_P3V = np.loadtxt(outputP3V_file)
            # P3H
            outputP3H_file = runtime_path + 'SobjTriH.txt'
            self.polytope_P3H = np.loadtxt(outputP3H_file)
            # P4
            outputP4_file = runtime_path + 'SobjSQF.txt'
            self.polytope_P4 = np.loadtxt(outputP4_file)
            # P6V
            outputP6V_file = runtime_path + 'SobjHesaVer.txt'
            self.polytope_P6V = np.loadtxt(outputP6V_file)
            # P8
            #outputP8_file = runtime_path + 'SobjOctagon.txt'
            #self.polytope_P8 = np.loadtxt(outputP8_file)
        finally:
            # always return to the original directory, even if something above raised - see
            # the matching comment in estimate_twopoint_correlation() above.
            os.chdir(currdir)

        # return to current directory when done
        os.chdir(currdir)

    # scaled autocovariance from S2
    def calculate_scaled_autocovariance(self):

        try:  # check for S2 from polytope sampling
            S2 = self.polytope_S2[:, 1]
            pass
        except ValueError:
            raise Exception("No previous S2 exists: first generate S2.")

        # then calculate f(r):
        phi1 = self.volfracvalue   # black phase volume fraction
        phi2 = 1.0 - phi1          # white phase volume fraction
        Xi_of_r = S2 - phi1**2
        f_of_r = Xi_of_r / (phi1 * phi2)
        self.scal_autocov = np.zeros(self.polytope_S2.shape)
        self.scal_autocov[:, 1] = f_of_r
        self.scal_autocov[:, 0] = self.polytope_S2[:, 0]

    # scaled correlations from polytopes
    def calculate_polytope_fn(self):
        """Legacy scaling for the old C++ workflow: uses the LAST sampled point of each Pn
        curve as its long-range floor. The GUI (calculate_polytopes_python) instead uses
        cal_fn(), whose floor is phi^n - kept as-is here so old results stay reproducible."""

        try:
            Pn = self.polytope_P3V[:, 1]
        except ValueError:
            raise Exception("Pn functions not found.")

        # P3V
        Pn = self.polytope_P3V[:, 1]
        phi = Pn[0]
        if Pn[-1] != 0.0:
            phi_n = Pn[-1]
        else:
            phi_n = Pn[-2]
        fn = (Pn - phi_n) / (phi - phi_n)
        self.polyfn_P3V = np.zeros(self.polytope_P3V.shape)
        self.polyfn_P3V[:, 1] = fn
        self.polyfn_P3V[:, 0] = self.polytope_P3V[:, 0]

        # P3H
        Pn = self.polytope_P3H[:, 1]
        phi = Pn[0]
        if Pn[-1] != 0.0:
            phi_n = Pn[-1]
        else:
            phi_n = Pn[-2]
        fn = (Pn - phi_n) / (phi - phi_n)
        self.polyfn_P3H = np.zeros(self.polytope_P3H.shape)
        self.polyfn_P3H[:, 1] = fn
        self.polyfn_P3H[:, 0] = self.polytope_P3H[:, 0]

        # P4
        Pn = self.polytope_P4[:, 1]
        phi = Pn[0]
        if Pn[-1] != 0.0:
            phi_n = Pn[-1]
        else:
            phi_n = Pn[-2]
        fn = (Pn - phi_n) / (phi - phi_n)
        self.polyfn_P4 = np.zeros(self.polytope_P4.shape)
        self.polyfn_P4[:, 1] = fn
        self.polyfn_P4[:, 0] = self.polytope_P4[:, 0]

        # P6V
        Pn = self.polytope_P6V[:, 1]
        phi = Pn[0]
        if Pn[-1] != 0.0:
            phi_n = Pn[-1]
        else:
            phi_n = Pn[-2]
        fn = (Pn - phi_n) / (phi - phi_n)
        self.polyfn_P6V = np.zeros(self.polytope_P6V.shape)
        self.polyfn_P6V[:, 1] = fn
        self.polyfn_P6V[:, 0] = self.polytope_P6V[:, 0]


def twoDCTimage2structure_mod(binary_image, par={'name': 'microstructure_from_image', 'begx': 10, 'begy': 10, 'nsamp': 1001, 'edge_buffer': 20,
                                            'thresholding_method': 'otsu', 'thresholding_weight': 1.0, 'nbins': 256,
                                            'make_figs': False, 'fig_res': 400, 'fig_path': ''}):

    #
    # begin by reading in image and check if ndarray class
    if type(binary_image) is np.ndarray:
        pass
    else:
        raise Exception('The input image must be of the numpy.ndarray class.')

    # check dimensions, argument consistency, etc.
    im_shape = binary_image.shape  # get array shape
    im_dims = len(im_shape)  # number of dimensions
    if im_dims != 2:  # dimensions must be 2
        raise Exception('input image must be 2D.')

    output_microstructure = Microstructure(im_dims, par['nsamp'])

    img_binary =binary_image

    output_microstructure.structure = img_binary
    output_microstructure.name = par['name']


    return output_microstructure


def calculate_polytopes(images, par, outputPn, cpathPn, runtimePn, polytope= 's2'):
    
    """this functions calculates polytopes for each image in batch and returns a dataframe with average polytope values.
     it also removes the **Mconfig.txt files in the runtime/output folder.
     we need to delete these files, otherwise it copies the results of previous implementation of the function.
    Inputs:
    images: real or fake batch of images:numpy array (slice, height, width)
    polytope: each of these polytopes can be calculated:
    s2: two-point correlation
    fn: autoscaled s2
    p3h: horizontal triangle
    p3v: vertical triangle
    p4: square
    p6: 
    L: lineal path
    
    Returns:
    1) dataframe containing polytope values
    2) the scaled version of dataframe"""
    
    if len(images.shape) == 3:
        
        
        poly_list = []
        fn_list = [] #scaled version

        image_number = 1
        for i in tqdm(range(images.shape[0])):
            #convert images in each batch into microstructure
            par['name']= f'batch_{image_number}'
            image_number += 1
            img_micr = twoDCTimage2structure_mod(images[i], par)
            img_micr.volumefraction()
            img_micr.list_inclusion_indeces()
            img_micr.estimate_npolytope_functions(file_path=outputPn, cppcode_path=cpathPn, runtime_path=runtimePn,verbose=False)

            img_micr.calculate_scaled_autocovariance()
            img_micr.calculate_polytope_fn()

            if polytope == 's2':
                poly_list.append(img_micr.polytope_S2)
                fn_list.append(img_micr.scal_autocov)
                
            elif polytope == 'p3h':
                poly_list.append(img_micr.polytope_P3H)
                fn_list.append(img_micr.polyfn_P3H)

            elif polytope == 'p3v':
                poly_list.append(img_micr.polytope_P3V)
                fn_list.append(img_micr.polyfn_P3V)

            elif polytope == 'p4':
                poly_list.append(img_micr.polytope_P4)
                fn_list.append(img_micr.polyfn_P4)

            elif polytope == 'p6':
                poly_list.append(img_micr.polytope_P6V)
                fn_list.append(img_micr.polyfn_P6V)
            elif polytope ==  'L':
                poly_list.append(img_micr.polytope_L)
                fn_list.append(img_micr.scal_autocov)
            else:
                raise Exception('Polytope function name is not correct. use one of the s2, p3h, p3v, p4, p6, or L')
        for filename in glob(outputPn + '/batch*'):
            os.remove(filename)         
        return poly_list, fn_list
    
    
    elif len(images.shape) == 2:
        image_number = 1
        
        par['name']= f'batch_{image_number}'
        image_number += 1
        img_micr = twoDCTimage2structure_mod(images, par)
        img_micr.volumefraction()
        img_micr.list_inclusion_indeces()
        img_micr.estimate_npolytope_functions(file_path=outputPn, cppcode_path=cpathPn, runtime_path=runtimePn,verbose=False)

        img_micr.calculate_scaled_autocovariance()
        img_micr.calculate_polytope_fn()
        
        for filename in glob(outputPn + '/batch*'):
            os.remove(filename) 

        if polytope == 's2':
            return img_micr.polytope_S2, img_micr.scal_autocov

        elif polytope == 'p3h':
            return img_micr.polytope_P3H, img_micr.polyfn_P3H

        elif polytope == 'p3v':
            return img_micr.polytope_P3V, img_micr.polyfn_P3V

        elif polytope == 'p4':
            return img_micr.polytope_P4, img_micr.polyfn_P4

        elif polytope == 'p6':
            return img_micr.polytope_P6V, img_micr.polyfn_P6V
        
        elif polytope ==  'L':
            
            return img_micr.polytope_L, img_micr.scal_autocov
        else:
            raise Exception('Polytope function name is not correct. use one of the s2, p3h, p3v, p4,  p6, or L')
            
    for filename in glob(outputPn + '/batch*'):
            os.remove(filename) 



###---------------------two-point cluster function C2 (periodic, no GooseEYE dependency)------------------------
#
# A from-scratch reimplementation of GooseEYE's clusters()/C2() for a single 2D binary image (need not be square), so users
# don't need to install GooseEYE (not on PyPI - conda-forge only, a compiled package - exactly the install
# friction this avoids). Matches GooseEYE's documented definition:
#     C2(dx) = P{cluster(x) = cluster(x+dx) != 0}
# i.e. the probability that two points separated by dx belong to the SAME connected cluster of the
# foreground phase (not just the same phase, which is what S2 measures). Clusters are labelled with
# 4-connectivity and periodic boundaries, matching GooseEYE.clusters()'s defaults (its "nearest"
# cross-shaped kernel, periodic=True).

@jit(nopython=True)
def _label_clusters_periodic(binary_image: np.ndarray) -> np.ndarray:
    """
    Label 4-connected clusters of the foreground phase (==1) in a 2D binary image, with periodic
    boundaries (row 0 is adjacent to the last row, column 0 is adjacent to the last column) - matches
    GooseEYE.clusters(img, periodic=True) with its default nearest-neighbour (cross-shaped) kernel.

    Uses an explicit-stack flood fill rather than recursion, since numba doesn't support recursive
    functions well and Python's recursion limit would be hit anyway on a 512x512 image. Because each
    neighbour lookup already wraps around the image edges, a cluster that straddles the boundary is
    discovered in a single flood fill - no separate "stitching" pass is needed.

    Returns an int32 array the same shape as the input: 0 = background, 1..n = cluster id.
    """
    n_rows, n_cols = binary_image.shape
    labels = np.zeros((n_rows, n_cols), dtype=np.int32)
    current_label = 0

    # Worst case, every foreground pixel gets pushed onto the stack exactly once (a pixel is only
    # ever pushed the moment its label goes from 0 to non-zero), so this size is always enough.
    stack_r = np.empty(n_rows * n_cols, dtype=np.int64)
    stack_c = np.empty(n_rows * n_cols, dtype=np.int64)

    for start_r in range(n_rows):
        for start_c in range(n_cols):
            if binary_image[start_r, start_c] == 1 and labels[start_r, start_c] == 0:
                current_label += 1
                stack_r[0] = start_r
                stack_c[0] = start_c
                stack_size = 1
                labels[start_r, start_c] = current_label

                while stack_size > 0:
                    stack_size -= 1
                    r = stack_r[stack_size]
                    c = stack_c[stack_size]

                    r_up = r - 1 if r > 0 else n_rows - 1
                    r_down = r + 1 if r < n_rows - 1 else 0
                    c_left = c - 1 if c > 0 else n_cols - 1
                    c_right = c + 1 if c < n_cols - 1 else 0

                    if binary_image[r_up, c] == 1 and labels[r_up, c] == 0:
                        labels[r_up, c] = current_label
                        stack_r[stack_size] = r_up
                        stack_c[stack_size] = c
                        stack_size += 1
                    if binary_image[r_down, c] == 1 and labels[r_down, c] == 0:
                        labels[r_down, c] = current_label
                        stack_r[stack_size] = r_down
                        stack_c[stack_size] = c
                        stack_size += 1
                    if binary_image[r, c_left] == 1 and labels[r, c_left] == 0:
                        labels[r, c_left] = current_label
                        stack_r[stack_size] = r
                        stack_c[stack_size] = c_left
                        stack_size += 1
                    if binary_image[r, c_right] == 1 and labels[r, c_right] == 0:
                        labels[r, c_right] = current_label
                        stack_r[stack_size] = r
                        stack_c[stack_size] = c_right
                        stack_size += 1

    return labels


@jit(nopython=True)
def _cluster_line_pair_counts(labels_line: np.ndarray, n: int, nt: int) -> np.ndarray:
    """
    For one periodic 1D line of cluster labels (a row or column), count for each distance
    r = 0..nt-1 how many pairs (i, i+r) [wrapped periodically, modulo the line's own length n]
    belong to the same non-zero cluster. Building block for C2(r) - same style as
    _s2_native_periodic_line() (used for the periodic S2 below), just testing cluster-label
    equality instead of raw phase equality.
    """
    counts = np.zeros(nt, dtype=np.float64)
    for i in range(n):
        li = labels_line[i]
        if li == 0:  # background pixel - can never be "in the same cluster" as anything
            continue
        for r in range(nt):
            j = i + r
            if j >= n:
                j -= n
            if labels_line[j] == li:
                counts[r] += 1.0
    return counts


@jit(nopython=True)
def compute_c2_cluster(labels: np.ndarray, nt: int) -> np.ndarray:
    """
    Two-point cluster function C2(r) = P(same non-zero cluster at distance r), periodic,
    averaged over rows + columns. The image need not be square: each row/column wraps around
    modulo its OWN length (same approach as _compute_s2_native_periodic()).
    """
    n_rows, n_cols = labels.shape
    total = np.zeros(nt, dtype=np.float64)
    for row in range(n_rows):
        total += _cluster_line_pair_counts(labels[row, :], n_cols, nt)  # a row has n_cols pixels
    for col in range(n_cols):
        total += _cluster_line_pair_counts(labels[:, col], n_rows, nt)  # a column has n_rows pixels
    # rows give n_rows*n_cols trials, columns the same again -> both directions weigh equally
    return total / (2.0 * n_rows * n_cols)


def calculate_c2(image_data: np.ndarray) -> np.ndarray:
    """
    Calculate the two-point cluster function C2(r) for a 2D binary image, without GooseEYE.

    C2(r) = P(two points a distance r apart belong to the same connected cluster of the
    foreground phase), periodic boundaries, 4-connectivity - matches
    GooseEYE.clusters(img, periodic=True) + GooseEYE.C2((Nr, Nr), C, C), radially averaged
    over rows and columns the same way calculate_s2_periodic() averages S2.

    Args:
        image_data: 2D binary image array (values should be 0 and 1); need not be square.

    Returns:
        1D array of C2 values, r = 0..Nt-1 where Nt = min(image_data.shape) // 2 - the same
        length (and r axis) as calculate_s2_periodic().
    """
    if image_data.ndim != 2:
        raise ValueError('calculate_c2 only supports 2D images.')

    nt = min(image_data.shape) // 2

    binary = (image_data != 0).astype(np.uint8)
    labels = _label_clusters_periodic(binary)
    c2_values = compute_c2_cluster(labels, nt)

    return c2_values


@jit(nopython=True)
def _s2_native_periodic_line(line: np.ndarray, n: int, nt: int) -> np.ndarray:
    """
    For one periodic 1D line (a row or column), count for each distance r = 0..nt-1 how many
    pairs (i, i+r) [wrapped periodically, modulo the line's own length n] are both foreground.
    Same style as _cluster_line_pair_counts() above, but testing raw phase equality instead of
    cluster-label equality - i.e. this is S2's building block (calculate_s2_periodic() and
    calculate_s2_periodic_3d()), using the SAME periodic modulus (n = the line's own length)
    as calculate_c2()/_label_clusters_periodic() and the 2D/3D lineal-path and polytope functions.
    """
    counts = np.zeros(nt, dtype=np.float64)
    for i in range(n):
        if line[i] != 1:
            continue
        for r in range(nt):
            j = i + r
            if j >= n:
                j -= n
            if line[j] == 1:
                counts[r] += 1.0
    return counts


@jit(nopython=True)
def _compute_s2_native_periodic(binary_image: np.ndarray, nt: int) -> np.ndarray:
    """
    S2(r), periodic: each row/column wraps around modulo its OWN length, so the image need
    not be square (same approach as _compute_s2_native_periodic_3d()). Averaged over rows
    and columns.
    """
    n_rows, n_cols = binary_image.shape
    total = np.zeros(nt, dtype=np.float64)
    for row in range(n_rows):
        total += _s2_native_periodic_line(binary_image[row, :], n_cols, nt)  # a row has n_cols pixels
    for col in range(n_cols):
        total += _s2_native_periodic_line(binary_image[:, col], n_rows, nt)  # a column has n_rows pixels
    # rows give n_rows*n_cols trials, columns the same again -> both directions weigh equally
    return total / (2.0 * n_rows * n_cols)


# Pixels/voxels of lines per progress report when an S2 calculation reports its progress
# (_s2_periodic_with_progress): a fraction of a second on a large volume, and a whole
# small crop at once.
_S2_PROGRESS_CHUNK = 2**20


def _s2_work(shape) -> int:
    """
    The amount of work of one periodic S2 calculation (calculate_s2_periodic(),
    calculate_s2_periodic_3d()) on an image of this shape: every pixel/voxel is visited
    once per axis, for each of the min(shape) // 2 distances. Progress is counted in these
    units, so that REV()/RES() can weigh the small crops against the (much larger) whole
    image and the progress bar moves evenly.
    """
    return len(shape) * math.prod(shape) * (min(shape) // 2)


def _shifted_progress(progress_callback, before: int, total: int):
    """
    A progress callback for one part of a longer calculation: it passes the part's own
    progress on as (before + done, total) of the whole calculation, where `before` is the
    work of the parts already finished. None (no progress wanted) stays None.
    """
    if progress_callback is None:
        return None
    return lambda done, _part_total: progress_callback(before + done, total)


@jit(nopython=True)
def _add_s2_lines(lines: np.ndarray, nt: int, total: np.ndarray) -> None:
    """Add the S2 pair counts of every line lines[a, b, :] to `total`, in place and in order."""
    n = lines.shape[2]
    for a in range(lines.shape[0]):
        for b in range(lines.shape[1]):
            total += _s2_native_periodic_line(lines[a, b, :], n, nt)


def _s2_periodic_with_progress(binary: np.ndarray, nt: int, progress_callback) -> np.ndarray:
    """
    Periodic S2 of a 2D or 3D binary image, computed a chunk of lines at a time, calling
    progress_callback(done, total) after each chunk (in _s2_work() units).

    It adds up the same lines in the same order as _compute_s2_native_periodic() and
    _compute_s2_native_periodic_3d(), so the result is identical, not just close.
    """
    if binary.ndim == 2:
        # the rows, then the columns - each line as lines[a, 0, :]
        line_sets = [binary[:, np.newaxis, :], binary.T[:, np.newaxis, :]]
    else:
        # the lines along axis 0, then 1, then 2 - each line as lines[a, b, :]
        line_sets = [np.moveaxis(binary, axis, -1) for axis in range(3)]

    total = np.zeros(nt, dtype=np.float64)
    work = _s2_work(binary.shape)
    done = 0
    for lines in line_sets:
        step = max(1, _S2_PROGRESS_CHUNK // (lines.shape[1] * lines.shape[2]))
        for start in range(0, lines.shape[0], step):
            chunk = lines[start:start + step]
            _add_s2_lines(chunk, nt, total)
            done += chunk.size * nt
            progress_callback(done, work)
    # each axis gives one trial per pixel/voxel -> every axis weighs equally
    return total / (binary.ndim * binary.size)


def calculate_s2_periodic(image_data: np.ndarray, progress_callback=None) -> np.ndarray:
    """
    Periodic two-point probability function S2(r) of a 2D binary image - the S2 used
    everywhere in the app: polytope plots, RES, and Chord Length.

    Follows Torquato (2002), Random Heterogeneous Materials, Sec. 12.5.1: a segment of r
    pixels is moved one pixel at a time along every row and column, and the number of
    times both ends lie in the phase is divided by the number of trials (the system size
    of the periodically replicated image). Same periodic convention as calculate_c2() and
    the lineal-path functions. calculate_s2() is the non-periodic version (not used by
    the GUI; kept as a reference).

    Args:
        image_data: 2D binary image array (values should be 0 and 1); need not be square.
        progress_callback: optional; called as progress_callback(done, total) while it
            runs, in _s2_work() units. The result is the same with or without it.

    Returns:
        1D array of S2 values, r = 0..Nt-1 where Nt = min(image_data.shape) // 2
    """
    if image_data.ndim != 2:
        raise ValueError('calculate_s2_periodic only supports 2D images.')

    nt = min(image_data.shape) // 2  # same length as calculate_s2() returns
    binary = (image_data != 0).astype(np.uint8)
    if progress_callback is not None:
        return _s2_periodic_with_progress(binary, nt, progress_callback)
    return _compute_s2_native_periodic(binary, nt)


###---------------------two-point cluster function C2 in 3D (periodic, no GooseEYE dependency)------------------------
#
# Direct 3D extension of the 2D C2 section above - same concept (connected-component labelling
# + periodic pair counting), just with a third axis and 6-connectivity (the 3D analogue of the
# 2D section's 4-connectivity) instead of 4. _cluster_line_pair_counts() and
# _s2_native_periodic_line() are reused as-is below - they already operate on a generic 1D line
# regardless of which image dimensionality it was sliced from.
#
# Memory/performance note: for a large cubic volume (e.g. 512^3), the flood-fill stack arrays
# and the labels array are each sized to the full voxel count, which is a few GB of temporary
# memory for that size (freed once the function returns) - see calculate_c2_3d()'s docstring.

@jit(nopython=True)
def _label_clusters_periodic_3d(binary_image: np.ndarray) -> np.ndarray:
    """
    Label 6-connected clusters of the foreground phase (==1) in a 3D binary image, with
    periodic boundaries in all three dimensions - the 3D analogue of
    _label_clusters_periodic() above (same explicit-stack flood-fill approach, just with a
    third axis and 6 neighbours - up/down/left/right/front/back - instead of 4).

    Returns an int32 array the same shape as the input: 0 = background, 1..n = cluster id.
    """
    n0, n1, n2 = binary_image.shape
    labels = np.zeros((n0, n1, n2), dtype=np.int32)
    current_label = 0

    # Worst case, every foreground voxel gets pushed onto the stack exactly once - same
    # reasoning as the 2D version, just one dimension higher.
    total_voxels = n0 * n1 * n2
    stack_0 = np.empty(total_voxels, dtype=np.int32)
    stack_1 = np.empty(total_voxels, dtype=np.int32)
    stack_2 = np.empty(total_voxels, dtype=np.int32)

    for start_0 in range(n0):
        for start_1 in range(n1):
            for start_2 in range(n2):
                if binary_image[start_0, start_1, start_2] == 1 and labels[start_0, start_1, start_2] == 0:
                    current_label += 1
                    stack_0[0] = start_0
                    stack_1[0] = start_1
                    stack_2[0] = start_2
                    stack_size = 1
                    labels[start_0, start_1, start_2] = current_label

                    while stack_size > 0:
                        stack_size -= 1
                        a = stack_0[stack_size]
                        b = stack_1[stack_size]
                        c = stack_2[stack_size]

                        a_minus = a - 1 if a > 0 else n0 - 1
                        a_plus = a + 1 if a < n0 - 1 else 0
                        b_minus = b - 1 if b > 0 else n1 - 1
                        b_plus = b + 1 if b < n1 - 1 else 0
                        c_minus = c - 1 if c > 0 else n2 - 1
                        c_plus = c + 1 if c < n2 - 1 else 0

                        if binary_image[a_minus, b, c] == 1 and labels[a_minus, b, c] == 0:
                            labels[a_minus, b, c] = current_label
                            stack_0[stack_size] = a_minus
                            stack_1[stack_size] = b
                            stack_2[stack_size] = c
                            stack_size += 1
                        if binary_image[a_plus, b, c] == 1 and labels[a_plus, b, c] == 0:
                            labels[a_plus, b, c] = current_label
                            stack_0[stack_size] = a_plus
                            stack_1[stack_size] = b
                            stack_2[stack_size] = c
                            stack_size += 1
                        if binary_image[a, b_minus, c] == 1 and labels[a, b_minus, c] == 0:
                            labels[a, b_minus, c] = current_label
                            stack_0[stack_size] = a
                            stack_1[stack_size] = b_minus
                            stack_2[stack_size] = c
                            stack_size += 1
                        if binary_image[a, b_plus, c] == 1 and labels[a, b_plus, c] == 0:
                            labels[a, b_plus, c] = current_label
                            stack_0[stack_size] = a
                            stack_1[stack_size] = b_plus
                            stack_2[stack_size] = c
                            stack_size += 1
                        if binary_image[a, b, c_minus] == 1 and labels[a, b, c_minus] == 0:
                            labels[a, b, c_minus] = current_label
                            stack_0[stack_size] = a
                            stack_1[stack_size] = b
                            stack_2[stack_size] = c_minus
                            stack_size += 1
                        if binary_image[a, b, c_plus] == 1 and labels[a, b, c_plus] == 0:
                            labels[a, b, c_plus] = current_label
                            stack_0[stack_size] = a
                            stack_1[stack_size] = b
                            stack_2[stack_size] = c_plus
                            stack_size += 1

    return labels


@jit(nopython=True)
def compute_c2_cluster_3d(labels: np.ndarray, nt: int) -> np.ndarray:
    """
    Two-point cluster function C2(r) for a 3D volume - need NOT be cubic. Each axis is
    scanned using its OWN length as its periodic wraparound modulus (matches how
    calculate_s2_3d() already handles non-cubic volumes: use the real extent along every
    axis, don't crop anything), and every line's histogram is truncated to the same `nt`
    output bins so the three axes' results stay directly summable.

    Normalisation note: for a periodic domain, (number of lines along an axis) x (length of
    each such line) always equals the total voxel count, regardless of shape - so all three
    scan directions contribute exactly n0*n1*n2 pair-evaluations each, and `3 * n0*n1*n2` is
    simply the non-cubic generalisation of the old `3 * maxx**3`.
    """
    n0, n1, n2 = labels.shape
    total = np.zeros(nt, dtype=np.float64)
    for i in range(n1):
        for j in range(n2):
            total += _cluster_line_pair_counts(labels[:, i, j], n0, nt)  # line along axis 0
    for i in range(n0):
        for j in range(n2):
            total += _cluster_line_pair_counts(labels[i, :, j], n1, nt)  # line along axis 1
    for i in range(n0):
        for j in range(n1):
            total += _cluster_line_pair_counts(labels[i, j, :], n2, nt)  # line along axis 2
    return total / (3.0 * n0 * n1 * n2)


def calculate_c2_3d(image_data: np.ndarray) -> np.ndarray:
    """
    Calculate the two-point cluster function C2(r) for a 3D binary volume, without GooseEYE.
    3D analogue of calculate_c2() above - same definition, 6-connectivity instead of 4,
    periodic in all three dimensions. Does NOT require a cubic volume - each axis is scanned
    using its own actual length (see compute_c2_cluster_3d()), the same way calculate_s2_3d()
    already supports non-cubic volumes, so no data is cropped or discarded.

    Note on cost: this is noticeably heavier than the 2D version. Both the flood-fill
    labelling and the O(3 * n^3 * Nt) pair-counting loop scale with the full voxel count, so
    a 512^3 volume does roughly 500x the work of a 512x512 image - expect a real wait (tens
    of seconds, not milliseconds) and a few GB of temporary memory for the labelling stacks
    on a volume that size. Should be run in a background thread in the GUI, same as the other
    calculations.

    Args:
        image_data: 3D binary image array (values should be 0 and 1)

    Returns:
        1D array of C2 values, r = 0..Nt-1 where Nt = min(image_data.shape) // 2
    """
    if image_data.ndim != 3:
        raise ValueError('calculate_c2_3d only supports 3D images.')

    nt = min(image_data.shape) // 2

    binary = (image_data != 0).astype(np.uint8)
    labels = _label_clusters_periodic_3d(binary)
    c2_values = compute_c2_cluster_3d(labels, nt)

    return c2_values


@jit(nopython=True)
def _compute_s2_native_periodic_3d(binary_image: np.ndarray, nt: int) -> np.ndarray:
    """
    S2(r) in 3D, periodic modulo each axis's OWN length (matches
    compute_c2_cluster_3d()'s non-cubic-capable convention above), averaged over all three axes.
    """
    n0, n1, n2 = binary_image.shape
    total = np.zeros(nt, dtype=np.float64)
    for i in range(n1):
        for j in range(n2):
            total += _s2_native_periodic_line(binary_image[:, i, j], n0, nt)
    for i in range(n0):
        for j in range(n2):
            total += _s2_native_periodic_line(binary_image[i, :, j], n1, nt)
    for i in range(n0):
        for j in range(n1):
            total += _s2_native_periodic_line(binary_image[i, j, :], n2, nt)
    return total / (3.0 * n0 * n1 * n2)


def calculate_s2_periodic_3d(image_data: np.ndarray, progress_callback=None) -> np.ndarray:
    """
    Periodic two-point probability function S2(r) of a 3D binary volume - the S2 used
    everywhere in the app for 3D data: polytope plots, REV (calculate_s2_4d()), and
    Chord Length.

    3D analogue of calculate_s2_periodic() (Torquato 2002, Sec. 12.5.1): sampled along all
    three axes, each wrapping around modulo its own length (no padding), and averaged.
    Same periodic convention as calculate_c2_3d() and calculate_L_3d().
    calculate_s2_3d() is the non-periodic version (not used by the GUI; kept as a reference).

    Args:
        image_data: 3D binary image array (values should be 0 and 1); need not be cubic.
        progress_callback: optional; called as progress_callback(done, total) while it
            runs, in _s2_work() units. The result is the same with or without it.

    Returns:
        1D array of S2 values, r = 0..Nt-1 where Nt = min(image_data.shape) // 2
    """
    if image_data.ndim != 3:
        raise ValueError('calculate_s2_periodic_3d only supports 3D images.')

    nt = min(image_data.shape) // 2

    binary = (image_data != 0).astype(np.uint8)
    if progress_callback is not None:
        return _s2_periodic_with_progress(binary, nt, progress_callback)
    return _compute_s2_native_periodic_3d(binary, nt)


###---------------------lineal-path function L in 3D (periodic, native convention)------------------------
#
# The lineal-path function L(r) = P(an entire straight line segment of length r lies fully
# within the foreground phase) is inherently a 1D measurement - it scans straight lines and
# measures chord lengths - so it generalises to 3D exactly like C2 did: scan lines along a
# third axis instead of two, and reuse the same per-line building block unchanged.
# _chord_counts_1d_native() (defined in the 2D polytope section below) needs no changes at
# all - it just treats whatever 1D array it's given as one periodic line, regardless of
# which 3D axis it was sliced from.
#
# Like calculate_c2_3d()/calculate_s2_periodic_3d() above and the 2D lineal path in
# calculate_polytopes_python(), this uses the native periodic convention (each axis wraps
# modulo its own length, no padding), which gives L(0) == porosity exactly.

@jit(nopython=True)
def compute_L_native_periodic_3d(binary_image: np.ndarray, nt: int) -> np.ndarray:
    """
    Lineal-path function L(r) in 3D, periodic modulo each axis's OWN length (matches
    compute_c2_cluster_3d()'s non-cubic-capable convention above), averaged over all three axes.
    """
    n0, n1, n2 = binary_image.shape
    total = np.zeros(nt, dtype=np.float64)
    for i in range(n1):
        for j in range(n2):
            total += _chord_counts_1d_native(binary_image[:, i, j], n0, nt)  # line along axis 0
    for i in range(n0):
        for j in range(n2):
            total += _chord_counts_1d_native(binary_image[i, :, j], n1, nt)  # line along axis 1
    for i in range(n0):
        for j in range(n1):
            total += _chord_counts_1d_native(binary_image[i, j, :], n2, nt)  # line along axis 2
    return total / (3.0 * n0 * n1 * n2)


def calculate_L_3d(image_data: np.ndarray) -> np.ndarray:
    """
    Calculate the lineal-path function L(r) for a 3D binary volume - the probability that an
    entire straight line segment of length r lies fully within the foreground phase. 3D
    analogue of the 2D lineal-path calculation inside calculate_polytopes_python()
    (compute_L_polytope()), scanned along three axes (x, y, z) instead of two (rows, columns),
    with the same native periodic convention. Does NOT require a cubic volume - see
    compute_L_native_periodic_3d().

    L(r) decays to 0 as r grows for any structure that isn't 100% foreground (an entire line
    segment fully inside the foreground phase becomes vanishingly likely once r exceeds the
    largest chord in the material) - it never levels off at a nonzero value the way S2 (at
    phi^2) or C2 (for a percolating structure) can. Its scaled curve is
    scale_by_initial_value() (L(r)/L(0)), the same scaling as the 2D L and as C2, so it
    always goes from 1 to 0.

    Args:
        image_data: 3D binary image array (values should be 0 and 1)

    Returns:
        1D array of L values, r = 0..Nt-1 where Nt = min(image_data.shape) // 2
    """
    if image_data.ndim != 3:
        raise ValueError('calculate_L_3d only supports 3D images.')

    nt = min(image_data.shape) // 2

    binary = (image_data != 0).astype(np.uint8)
    return compute_L_native_periodic_3d(binary, nt)


###---------------------polytope functions, pure Python/numba (no C++ executable)------------------------
#
# S2, L (lineal path), P3H/P3V (triangle), P4 (square) and P6 (hexagon) for a single 2D binary
# image. Ported function by function from cpp_poly/512/Cpp_source/Polytope/Sample_Pn_UU.cpp, but
# without Mconfig.txt, without a subprocess call, and without an image-size-specific compiled
# executable (Nt is derived from the image at runtime instead of being baked in with #define).
#
# Boundary convention: periodic, with each axis wrapping around modulo its OWN length (a row
# wraps at the number of columns, a column at the number of rows) - the same convention as
# calculate_s2_periodic(), calculate_c2() and the 3D functions. So:
#   - the image need not be square;
#   - every curve has Nt = min(image.shape) // 2 points, the largest distance that fits in
#     BOTH directions, so rows and columns are averaged over the same r range;
#   - P_n(0) is exactly the phase fraction phi, which cal_fn() relies on.
#
# The C++ instead only works on square images: it pads the image with one extra row and column
# of background and wraps with period N + 1 (MAXX = N + 1, Nt = N // 2). Running these functions
# on an image padded the same way - np.pad(image, ((0, 1), (0, 1))) - reproduces that convention
# exactly; compare_polytopes.py does this to check against the C++ executable.
#
# One deliberate deviation from the C++: its wraparound checks compare against MAXX
# ("if (x > MAXX) x -= MAXX;") instead of MAXX-1 ("if (x >= MAXX) ..."). Because C stores the
# config array row-major and contiguous, hitting x == MAXX exactly does not crash - it silently
# reads the next row's pixel 0 instead of wrapping back to this row's pixel 0. That is undefined
# behaviour, not a deliberate periodic-boundary design choice, so here every wrap is the correct
# `if x >= n: x -= n`. One such subtraction is enough: with nt <= min(shape) // 2, every vertex
# offset is smaller than the length of the axis it moves along (P6, the widest shape, reaches at
# most ~0.87 * min(shape) down and 0.75 * min(shape) across). This is noticeably faster than `%`
# in these hot loops; only call the kernels with the nt from _binary_config().
#
# Validated (on the padded image, as above) with compare_polytopes.py (repo root):
#  1) against the real sobj*.txt reference files that were already sitting in cpp_poly/512/runtime/,
#     by reconstructing the image from the Mconfig.txt in that same folder;
#  2) against a fresh run of the (statically-relinked) Sample_Pn_UU.exe on a real 512x512 XCT
#     sandstone slice (test_images/XCT_11.4um_binary0000.tif).
# S2, L, P4, P3H, P3V and P6 all matched closely in both runs (max abs diff ~1e-4, zero points differing
# by more than 1e-4) - the tiny residual differences are consistent with the rare pixels where the C++'s
# buggy `>` wraparound and the correct wraparound here disagree, not a real algorithmic mismatch.
# (Note: the original SobjHesaVer.txt (P6) sitting in cpp_poly/512/runtime/ was itself stale/
# inconsistent with the Mconfig.txt next to it - its R=0 value implied more foreground pixels than that
# image actually has - but the fresh exe run resolved that ambiguity and confirmed compute_p6_polytope
# is correct.)
#
# Large-R note: the polytopes are 2D shapes, so near the top of the r range they can span more than
# half the image (P6 is ~1.7R tall and 2R wide) and wrap onto themselves. This holds for square and
# non-square images alike.

def _binary_config(image: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Build the 0/1 'config' array the polytope functions work on (pore/foreground = 1, matches
    read_config() in the C++) and the number of distances Nt = min(image.shape) // 2.

    No padding: each axis wraps around at its own length (see the section note above), so any
    2D image works, square or not.

    Returns (config, nt).
    """
    if image.ndim != 2:
        raise ValueError('Input image must be 2D.')

    config = (image != 0).astype(np.uint8)
    nt = min(config.shape) // 2  # largest r that fits in both the row and the column direction
    return config, nt


@jit(nopython=True)
def _add_chord_length(counts: np.ndarray, length: int, nt: int) -> None:
    """
    Add one foreground chord of the given length to the sub-chord-length histogram `counts`:
    a chord of length L contains (L - r + 1) sub-intervals of length r, so bin r gets (L - r)
    added for r = 0..L (matches the `N2H[...][r] += (len - r)` loops in the C++).
    """
    for r in range(length + 1):
        if r < nt:
            counts[r] += (length - r)


@jit(nopython=True)
def _chord_counts_1d_native(line: np.ndarray, n: int, nt: int) -> np.ndarray:
    """
    Lineal-path sampling along one periodic 1D line of n pixels - a row or column of a 2D
    image (compute_L_polytope()), or a line along any axis of a 3D volume
    (compute_L_native_periodic_3d()).

    Step 1: classify every pixel by how many of its (periodic) neighbours are foreground:
    -1 = background, 0 = isolated foreground pixel, 1 = chord endpoint, 2 = inside a chord.
    Step 2: collect the endpoints (ener == 1) in array order, then walk them in consecutive
    pairs to get each chord's length, adding it to the histogram via _add_chord_length().
    A chord that straddles the array boundary (pixel 0 and pixel n-1 both foreground) is
    stitched together from the last and first endpoints instead of treated as two chords.

    Ported from sample_horizontal()/sample_vertical() in Sample_Pn_UU.cpp (both are the same
    algorithm, just applied to a row vs. a column), with one bug fixed: when the ENTIRE
    periodic line is foreground (no background pixel anywhere on it), the C++ adds `n - r` to
    each bin `r` - a formula for a *finite* chord of length n sitting inside a line that has a
    background boundary somewhere. But a fully-foreground periodic line has no boundary at
    all: every one of the n starting positions admits a valid segment of ANY length r (it just
    keeps going around the ring), so the correct count is a constant n at every r. A padded
    image (see the section note above) never has such a line, so the C++ comparison is
    unaffected.
    """
    counts = np.zeros(nt, dtype=np.float64)

    ener = np.empty(n, dtype=np.int64)
    flag_empty = 0
    for i in range(n):
        if line[i] == 0:
            ener[i] = -1
        else:
            en = 0
            neb1 = i - 1
            if neb1 < 0:
                neb1 += n
            if line[neb1] == 1:
                en += 1
            neb2 = i + 1
            if neb2 >= n:
                neb2 -= n
            if line[neb2] == 1:
                en += 1
            ener[i] = en
            flag_empty += 1

    position = np.empty(n, dtype=np.int64)
    ctp = 0
    for i in range(n):
        if ener[i] == 1:
            position[ctp] = i
            ctp += 1
        elif ener[i] == 0:
            counts[0] += 1.0  # isolated single-pixel chord: only contributes to r=0

    if line[0] == 1 and line[n - 1] == 1:
        # the foreground run straddles the periodic boundary
        if ctp > 2:
            i = 1
            while i < ctp - 1:
                length = position[i + 1] - position[i] + 1
                _add_chord_length(counts, length, nt)
                i += 2
            # wrap-around chord: from the last endpoint to the end, plus start to the first endpoint
            length = (position[0] + 1) + (n - position[ctp - 1])
            _add_chord_length(counts, length, nt)
        elif ctp == 2:
            length = (position[0] + 1) + (n - position[ctp - 1])
            _add_chord_length(counts, length, nt)
        elif ctp == 0 and flag_empty != 0:
            # whole line is foreground and periodic - no boundary anywhere, so every one of
            # the n starting positions admits a chord of any length r (FIX: constant n,
            # not `n - r` - see this function's docstring).
            for r in range(nt):
                counts[r] += n
    else:
        i = 0
        while i < ctp:
            length = position[i + 1] - position[i] + 1
            _add_chord_length(counts, length, nt)
            i += 2

    return counts


@jit(nopython=True)
def compute_L_polytope(config: np.ndarray, nt: int) -> np.ndarray:
    """
    Lineal-path function L(r), periodic, averaged over rows + columns. Each row/column wraps
    around modulo its OWN length, so the image need not be square.
    """
    n_rows, n_cols = config.shape
    total = np.zeros(nt, dtype=np.float64)
    for row in range(n_rows):
        total += _chord_counts_1d_native(config[row, :], n_cols, nt)  # a row has n_cols pixels
    for col in range(n_cols):
        total += _chord_counts_1d_native(config[:, col], n_rows, nt)  # a column has n_rows pixels
    # rows give n_rows*n_cols trials, columns the same again -> both directions weigh equally
    return total / (2.0 * n_rows * n_cols)


@jit(nopython=True)
def compute_p4_polytope(config: np.ndarray, nt: int) -> np.ndarray:
    """
    P4 (axis-aligned square) 4-point polytope function.

    For every foreground pixel (r,c) and side length R = 0..nt-1, tests whether the other
    3 corners of the R x R square - (r, c+R), (r+R, c), (r+R, c+R) - are also foreground.
    Row indices wrap modulo the number of rows, column indices modulo the number of columns.
    Ported from squrefunction() in Sample_Pn_UU.cpp (periodic wrap fixed, see section note above).
    """
    n_rows, n_cols = config.shape
    sq = np.zeros(nt, dtype=np.float64)
    for R in range(nt):
        for r in range(n_rows):
            for c in range(n_cols):
                if config[r, c] == 1:
                    xx = c + R  # column of the two right-hand corners
                    if xx >= n_cols:
                        xx -= n_cols
                    yy = r + R  # row of the two lower corners
                    if yy >= n_rows:
                        yy -= n_rows
                    if config[r, xx] == 1 and config[yy, c] == 1 and config[yy, xx] == 1:
                        sq[R] += 1.0
    return sq / (n_rows * n_cols)  # every pixel is tried once as the first corner


@jit(nopython=True)
def compute_p3v_polytope(config: np.ndarray, nt: int) -> np.ndarray:
    """
    P3-vertical (triangle) 3-point polytope function.

    For every foreground pixel (r,c) and even side length R = 0,2,4,...,nt-1 (odd R are left
    at 0, matching the C++ which only samples even R), tests a triangle with one vertical side
    of length R below (r,c) and an apex offset diagonally by R/2 * sqrt(3): the other two
    vertices are (r+R, c) and (r + R/2, c + R/2*sqrt(3) [+1 rounding term, except at R=0]).
    Ported from TriangleVer() in Sample_Pn_UU.cpp (periodic wrap fixed, see section note above).
    """
    n_rows, n_cols = config.shape
    tri = np.zeros(nt, dtype=np.float64)
    sqrt3 = math.sqrt(3.0)
    for R in range(0, nt, 2):
        half = R // 2
        # horizontal distance from the vertical side to the apex, in whole pixels
        if R == 0:
            shift = int(half * sqrt3)
        else:
            shift = int(half * sqrt3 + 1.0)
        for r in range(n_rows):
            for c in range(n_cols):
                if config[r, c] == 1:
                    xx = c + shift  # apex column
                    if xx >= n_cols:
                        xx -= n_cols
                    gg = r + half   # apex row
                    if gg >= n_rows:
                        gg -= n_rows
                    yy = r + R      # row of the second vertex on the vertical side
                    if yy >= n_rows:
                        yy -= n_rows
                    if config[yy, c] == 1 and config[gg, xx] == 1:
                        tri[R] += 1.0
    return tri / (n_rows * n_cols)


@jit(nopython=True)
def compute_p3h_polytope(config: np.ndarray, nt: int) -> np.ndarray:
    """
    P3-horizontal (triangle) 3-point polytope function - the row/column mirror of
    compute_p3v_polytope(): P3H of an image equals P3V of its transpose.
    Ported from TriangleHor() in Sample_Pn_UU.cpp.
    """
    n_rows, n_cols = config.shape
    tri = np.zeros(nt, dtype=np.float64)
    sqrt3 = math.sqrt(3.0)
    for R in range(0, nt, 2):
        half = R // 2
        # vertical distance from the horizontal side to the apex, in whole pixels
        if R == 0:
            shift = int(half * sqrt3)
        else:
            shift = int(half * sqrt3 + 1.0)
        for r in range(n_rows):
            for c in range(n_cols):
                if config[r, c] == 1:
                    yy = r + shift  # apex row
                    if yy >= n_rows:
                        yy -= n_rows
                    gg = c + half   # apex column
                    if gg >= n_cols:
                        gg -= n_cols
                    xx = c + R      # column of the second vertex on the horizontal side
                    if xx >= n_cols:
                        xx -= n_cols
                    if config[r, xx] == 1 and config[yy, gg] == 1:
                        tri[R] += 1.0
    return tri / (n_rows * n_cols)


@jit(nopython=True)
def compute_p6_polytope(config: np.ndarray, nt: int) -> np.ndarray:
    """
    P6-vertical (hexagon) 6-point polytope function.

    For every foreground pixel (r,c) and radius R = 0..nt-1, builds the other 5 vertices
    (P2..P6) of a hexagon around (r,c), rounding each coordinate with ceil() exactly as the
    C++ does, and tests whether all 5 are also foreground. The p*x coordinates are rows (wrap
    modulo the number of rows), the p*y coordinates are columns (wrap modulo the number of columns).
    Ported from HexagonVer() in Sample_Pn_UU.cpp (periodic wrap fixed, see section note above).
    Note: HexagonHor()/Octa()/Arbitrary() from the C++ are not ported - calculate_polytopes()
    never used them (only polytope_P6V / HexagonVer feeds the 'p6' result).
    """
    n_rows, n_cols = config.shape
    hexv = np.zeros(nt, dtype=np.float64)
    sqrt3 = math.sqrt(3.0)
    for R in range(nt):
        for r in range(n_rows):
            for c in range(n_cols):
                if config[r, c] == 1:
                    p2x = math.ceil(r + sqrt3 * 0.5 * R)
                    p2y = math.ceil(c - 0.5 * R)
                    p3x = math.ceil(r + sqrt3 * 0.5 * R + sqrt3 * 0.5 * R)
                    p3y = math.ceil(c + 0.5 * R - 0.5 * R)  # = c, never out of range
                    p4x = p3x
                    p4y = math.ceil(c + 0.5 * R - 0.5 * R + R)
                    p5x = p2x
                    p5y = math.ceil(c + R + 0.5 * R)
                    p6x = math.ceil(float(r))               # = r, never out of range
                    p6y = math.ceil(c + R)

                    # rows wrap at n_rows, columns at n_cols (p2y is the only one that can go negative)
                    if p2x >= n_rows:
                        p2x -= n_rows
                    if p2y < 0:
                        p2y += n_cols
                    if p3x >= n_rows:
                        p3x -= n_rows
                    if p4x >= n_rows:
                        p4x -= n_rows
                    if p4y >= n_cols:
                        p4y -= n_cols
                    if p5x >= n_rows:
                        p5x -= n_rows
                    if p5y >= n_cols:
                        p5y -= n_cols
                    if p6y >= n_cols:
                        p6y -= n_cols

                    i2x, i2y = int(p2x), int(p2y)
                    i3x, i3y = int(p3x), int(p3y)
                    i4x, i4y = int(p4x), int(p4y)
                    i5x, i5y = int(p5x), int(p5y)
                    i6x, i6y = int(p6x), int(p6y)

                    if (config[i2x, i2y] == 1 and config[i3x, i3y] == 1 and
                            config[i4x, i4y] == 1 and config[i5x, i5y] == 1 and
                            config[i6x, i6y] == 1):
                        hexv[R] += 1.0
    return hexv / (n_rows * n_cols)


def scale_by_initial_value(values: np.ndarray) -> np.ndarray:
    """
    Normalize a curve by its own r=0 value: f(r) = values(r) / values(0).

    This is the same idea as cal_fn() - f(r) = (P(r) - P_inf) / (P(0) - P_inf) - with
    P_inf = 0, for functions that decay to 0 at large r. So f(0) = 1 and f(r) -> 0, the
    same visual convention as the other scaled curves. Used for (2D and 3D):

    - the lineal-path function L: an entire segment of length r lying inside the phase
      becomes impossible once r exceeds the longest chord, so L(r) -> 0.
    - the two-point cluster function C2: C2(0) = phi, so f(r) = C2(r)/phi - the probability
      that the point at distance r lies in the SAME cluster, given the first point is in the
      phase. For isolated clusters (e.g. separate pores) C2(r) -> 0. If the phase percolates,
      C2(r) levels off at (phi * P)**2 instead (Torquato 2002), with P the fraction of the
      phase in the sample-spanning cluster - so a tail ABOVE 0 here shows long-range
      connectivity.

    If the phase is absent (values(0) = phi = 0), the result is all NaN (0/0), returned
    without a RuntimeWarning - the same convention as cal_fn().
    """
    if values[0] == 0:
        return np.full(np.shape(values), np.nan)
    return values / values[0]


def calculate_polytopes_python(image: np.ndarray,
                                polytopes: Tuple[str, ...] = ('p3h', 'p3v', 'p4', 'p6', 'L')
                                ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    Pure-Python/numba replacement for calculate_polytopes() + the compiled Sample_Pn_UU
    executable, for a SINGLE 2D binary image of any shape (need not be square). No
    Mconfig.txt/output files, no subprocess call, and no image-size-specific compiled
    executable are needed - this works directly on the numpy array.

    Parameters
    ----------
    image : 2D binary array (0 = solid/background, 1 = pore/foreground), square or not.
    polytopes : which functions to compute. Any of 's2', 'L', 'p3h', 'p3v', 'p4', 'p6'.

    Returns
    -------
    raw : dict {name -> Nt x 2 array of [r, value]}, Nt = min(image.shape) // 2, same layout
          as np.loadtxt('SobjXXX.txt') in the old cpp-based workflow.
    scaled : dict {name -> Nt x 2 array of [r, f(r)]}, the normalised companion curve:
          S2, P3H, P3V, P4 and P6 are scaled with cal_fn() as (Pn - phi^n) / (phi - phi^n),
          n = number of vertices (2, 3, 3, 4, 6); L is scaled as L(r) / L(0)
          (scale_by_initial_value()). Only the RAW curves of a padded image match the old C++
          workflow (see the section note above) - the old Microstructure class scaled the
          polytopes against their last sampled point instead of phi^n, and reused the S2 curve
          for L.
    """
    config, nt = _binary_config(image)

    r_axis = np.arange(nt, dtype=np.float64)
    raw: Dict[str, np.ndarray] = {}
    scaled: Dict[str, np.ndarray] = {}

    for name in polytopes:
        if name == 's2':
            values = _compute_s2_native_periodic(config, nt)  # the same S2 as calculate_s2_periodic()
            values_scaled = cal_fn(values, n=2)             # (S2 - phi^2) / (phi - phi^2), same formula as the GUI's S2
        elif name == 'L':
            values = compute_L_polytope(config, nt)
            values_scaled = scale_by_initial_value(values)  # L(r)/L(0): L's OWN curve; L -> 0 at large r, so no floor to subtract
        elif name == 'p3h':
            values = compute_p3h_polytope(config, nt)
            values_scaled = cal_fn(values, n=3)             # triangle: 3 vertices -> long-range limit phi^3
        elif name == 'p3v':
            values = compute_p3v_polytope(config, nt)
            values_scaled = cal_fn(values, n=3)
        elif name == 'p4':
            values = compute_p4_polytope(config, nt)
            values_scaled = cal_fn(values, n=4)             # square: 4 vertices -> phi^4
        elif name == 'p6':
            values = compute_p6_polytope(config, nt)
            values_scaled = cal_fn(values, n=6)             # hexagon: 6 vertices -> phi^6
        else:
            raise ValueError(f"Unknown polytope '{name}'. Use one of: s2, L, p3h, p3v, p4, p6.")

        raw[name] = np.column_stack((r_axis, values))
        scaled[name] = np.column_stack((r_axis, values_scaled))

    return raw, scaled


def compute_2d_polytope_curves(image_2d: np.ndarray, selected_polytopes: List[str]):
    """
    Compute raw/scaled curves for ONE 2D image and a list of selected function names.
    Shared by PolytopeCalculationThread (single-image case) and SliceEvolutionThread
    (looping over many slices/time steps), so the S2/C2/etc. branching logic isn't
    duplicated between the two.

    S2 is the periodic S2 (calculate_s2_periodic(), Torquato 2002 Sec. 12.5.1), scaled
    with cal_fn(n=2). C2 (calculate_c2(), same periodic convention) is scaled by its own
    r = 0 value, C2(r)/C2(0) = C2(r)/phi - see scale_by_initial_value().
    L, P3H, P3V, P4 and P6 come from calculate_polytopes_python().

    The image doesn't neeed to be square: every function uses the same periodic convention (each
    axis wraps at its own length) and returns Nt = min(image_2d.shape) // 2 points, e.g.
    r = 0..274 for a 551 x 580 slice - the same rule as compute_3d_polytope_curves().
    """
    raw_curves = {}
    scaled_curves = {}

    if 's2' in selected_polytopes:
        s2_values = calculate_s2_periodic(image_2d)  # periodic S2 (Torquato 2002, Sec. 12.5.1)
        r_axis = np.arange(len(s2_values), dtype=np.float64)
        raw_curves['s2'] = np.column_stack((r_axis, s2_values))
        scaled_curves['s2'] = np.column_stack((r_axis, cal_fn(s2_values, n=2)))

    if 'c2' in selected_polytopes:
        c2_values = calculate_c2(image_2d)
        r_axis = np.arange(len(c2_values), dtype=np.float64)
        raw_curves['c2'] = np.column_stack((r_axis, c2_values))
        scaled_curves['c2'] = np.column_stack((r_axis, scale_by_initial_value(c2_values)))  # C2(r)/phi

    other_polytopes = [name for name in selected_polytopes if name not in ('s2', 'c2')]
    if other_polytopes:
        other_raw, other_scaled = calculate_polytopes_python(image_2d, polytopes=tuple(other_polytopes))
        raw_curves.update(other_raw)
        scaled_curves.update(other_scaled)

    return raw_curves, scaled_curves

def compute_3d_polytope_curves(image_3d: np.ndarray, selected_polytopes: List[str]):
    """
    Compute raw/scaled curves for ONE 3D volume and a list of selected function names.
    Only s2/c2/L are supported in 3D (see PolytopeSettingsDialog.SUPPORT_3D) - any other
    name is silently ignored, same as compute_2d_polytope_curves does for unknown names
    it wasn't asked about.

    All three use the same periodic convention: S2 from calculate_s2_periodic_3d()
    (scaled with cal_fn(n=2)), C2 from calculate_c2_3d() (scaled as C2(r)/C2(0) =
    C2(r)/phi), L from calculate_L_3d() (scaled as L(r)/L(0)) - the same scalings as
    compute_2d_polytope_curves().
    """
    raw_curves = {}
    scaled_curves = {}

    if 's2' in selected_polytopes:
        s2_values = calculate_s2_periodic_3d(image_3d)
        r_axis = np.arange(len(s2_values), dtype=np.float64)
        raw_curves['s2'] = np.column_stack((r_axis, s2_values))
        scaled_curves['s2'] = np.column_stack((r_axis, cal_fn(s2_values, n=2)))

    if 'c2' in selected_polytopes:
        c2_values = calculate_c2_3d(image_3d)
        r_axis = np.arange(len(c2_values), dtype=np.float64)
        raw_curves['c2'] = np.column_stack((r_axis, c2_values))
        scaled_curves['c2'] = np.column_stack((r_axis, scale_by_initial_value(c2_values)))  # C2(r)/phi

    if 'L' in selected_polytopes:
        L_values = calculate_L_3d(image_3d)
        f_L_values = scale_by_initial_value(L_values)  # L decays to 0, so L(r)/L(0) is the right scaling
        r_axis = np.arange(len(L_values), dtype=np.float64)
        raw_curves['L'] = np.column_stack((r_axis, L_values))
        scaled_curves['L'] = np.column_stack((r_axis, f_L_values))

    return raw_curves, scaled_curves


##-------------------------------------------Omega metric to calculate the evolution of SMDs--------------------------
# def omega_n(polytope:List[np.ndarray],
#             delta_time:tuple =None):
#     """delta_time: tuple showing the first and last time step. e.g., (0,10)--> t0, t10"""
#     polytope =np.nan_to_num(polytope) # Convert Nan values to 0
    
#     if not delta_time:
#         delta_time = list(range(0, len(polytope)))
#     else:
#         delta_time = list(range(delta_time[0], delta_time[1]))
    
#     # N(L)--> number of different sized polytopes which will be number of r??
#     # for example if image size = 512, we have 256 rs--> N(L) = 256
#     # the function for calculating s2 is different than higher-order functions.
#      # s2 input is a list of length= number of timesteps
#     # each s2 in the list is a 1D vector of s2 values with length of r (Nl)
#     omega_list = []
#     if polytope[-1].ndim ==1:
#         N_L= 1/ len(polytope[-1])
#         for time in delta_time:
#             if type(polytope[time]) == int and polytope[time] == 0:
#                 omega = 0
#             else:
#                 omega =np.linalg.norm(polytope[time]-polytope[0], ord =1) # L1_norm
#             omega_t = N_L* omega
#             omega_list.append(omega_t)
        
#     elif polytope[0].ndim == 2:
#         N_L = 1/len(polytope[0][:, 0])
        
#         for time in delta_time:
#             omega =np.linalg.norm(polytope[time][:, 1]-polytope[0][:, 1], ord =1) # L1_norm
#             omega_t = N_L* omega
#             omega_list.append(omega_t)

#     return omega_list

def omega_n(curve_series: List[np.ndarray],
            reference_index: int = 0,
            time_range: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """
    Omega(t): the L1 distance between the curve at each time/slice index and a single
    reference curve (curve_series[reference_index]), normalized by the number of r-values
    so Omega is comparable across different image sizes / Nt values.

        Omega(t) = (1/Nr) * sum_r |curve(t)[r] - curve(reference)[r]|

    Args:
        curve_series: list of per-slice/per-time curves - either all 1D arrays of raw
            values (e.g. calculate_s2_periodic() output) or all 2D [r, value] arrays (e.g. from
            calculate_polytopes_python()/compute_2d_polytope_curves()) - must all be the
            same shape. Entries that aren't arrays (e.g. a bare 0 for a skipped slice) are
            treated as all-zero curves.
        reference_index: which entry of curve_series every other entry is compared against.
        time_range: (start, end), INCLUSIVE of both ends - e.g. (0, 10) computes Omega for
            indices 0..10. Defaults to the full curve_series.

    Returns:
        1D numpy array of Omega values, one per index in the requested range.
    """
    if not curve_series:
        raise ValueError('curve_series must not be empty.')

    reference_shape = np.asarray(curve_series[reference_index]).shape
    cleaned = [c if isinstance(c, np.ndarray) else np.zeros(reference_shape) for c in curve_series]
    curves = np.nan_to_num(np.stack(cleaned))  # shape (T, Nr) or (T, Nr, 2)

    if not (0 <= reference_index < len(curves)):
        raise ValueError(f'reference_index {reference_index} is out of range for {len(curves)} curves.')

    if time_range is None:
        indices = range(len(curves))
    else:
        start, end = time_range
        indices = range(start, end + 1)

    values = curves[..., 1] if curves.ndim == 3 else curves  # drop the r column if present
    n_r = values.shape[1]
    reference = values[reference_index]

    return np.array([np.linalg.norm(values[t] - reference, ord=1) / n_r for t in indices])

# ## this is delta omega without absolute difference so it shows the negative change...
# def delta_omega(polytope, delta_time =None):
#     """delta_time: tuple showing the first and last time step. e.g., (0,10)--> t0, t10"""
#     polytope =np.nan_to_num(polytope) # Convert Nan values to 0
    
#     if not delta_time:
#         delta_time = list(range(0, len(polytope)))
#     else:
#         delta_time = list(range(delta_time[0], delta_time[1]))
    
#     # N(L)--> number of different sized polytopes which will be number of r??
#     # for example if image size = 512, we have 256 rs--> N(L) = 256
#     # the function for calculating s2 is different than higher-order functions.
#      # s2 input is a list of length= number of timesteps
#     # each s2 in the list is a 1D vector of s2 values with length of r (Nl)
#     omega_list = []
#     if polytope[-1].ndim ==1:
#         N_L= 1/ len(polytope[-1])
#         for idx, time in enumerate(delta_time):
                       
#             if type(polytope[time]) != np.ndarray:
#                 omega = 0
#             else:
# #                 omega = np.linalg.norm(polytope[time]-polytope[time -1], ord =1) #L1 norm absolute distance
#                 omega = np.sum(polytope[time]-polytope[time -1]) # sum of distance
# #             if idx ==0:
# #                 omega =np.linalg.norm(polytope[time]-polytope[0], ord =1) # L1_norm
# #             else:
# #                 omega =np.linalg.norm(polytope[time]-polytope[time - 1], ord =1) # L1_norm
                
#             omega_t = N_L* omega
#             omega_list.append(omega_t)
        
#     elif polytope[0].ndim == 2:
#         N_L = 1/len(polytope[0][:, 0])
        
#         for idx, time in enumerate(delta_time):
# #             omega=0 if idx ==0 else np.linalg.norm(polytope[time][:, 1]-polytope[time -1][:, 1], ord =1)
#             omega=0 if idx ==0 else np.sum(polytope[time][:, 1]-polytope[time -1][:, 1]) # sum of distance
# #             omega =np.linalg.norm(polytope[time][:, 1]-polytope[0][:, 1], ord =1) # L1_norm
#             omega_t = N_L* omega
#             omega_list.append(omega_t)

#     return omega_list

def delta_omega(curve_series: List[np.ndarray],
                 signed: bool = False,
                 time_range: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """
    Delta-Omega(t): distance between each curve and the PREVIOUS one in the series (not a
    fixed reference), so it tracks step-to-step change rather than total drift from one
    point. Index 0 has no previous curve, so it's always 0.

    Args:
        curve_series: same convention as omega_n().
        signed: if False (default), uses the L1 norm - always >= 0, measuring the MAGNITUDE
            of change regardless of direction. If True, uses the plain sum of (signed)
            differences instead - can be positive or negative (shows net/directional drift),
            but a curve that increases in some places and decreases elsewhere by the same
            amount would misleadingly report ~0 even though it changed a lot. Use True only
            when you specifically want net drift, not overall magnitude of change.
        time_range: (start, end), INCLUSIVE of both ends, as in omega_n().

    Returns:
        1D numpy array of Delta-Omega values.
    """
    if not curve_series:
        raise ValueError('curve_series must not be empty.')

    reference_shape = np.asarray(curve_series[0]).shape
    cleaned = [c if isinstance(c, np.ndarray) else np.zeros(reference_shape) for c in curve_series]
    curves = np.nan_to_num(np.stack(cleaned))

    if time_range is None:
        indices = range(len(curves))
    else:
        start, end = time_range
        indices = range(start, end + 1)

    values = curves[..., 1] if curves.ndim == 3 else curves
    n_r = values.shape[1]

    omega_values = []
    for t in indices:
        if t == 0:
            omega_values.append(0.0)  # no previous curve exists at all
            continue
        diff = values[t] - values[t - 1]
        omega = np.sum(diff) if signed else np.linalg.norm(diff, ord=1)
        omega_values.append(omega / n_r)

    return np.array(omega_values)


def average_curve_series(curve_series: List[np.ndarray]) -> np.ndarray:
    """
    Average one function's curves over a series of slices, point by point in r - e.g. the
    S2 of every Z-slice of a volume -> one mean S2 curve (the "Average" tab of the slice
    evolution results).

    Args:
        curve_series: the [r, value] arrays of one function, one per slice, all with the
            same r axis (same convention as omega_n()).

    Returns:
        One [r, mean value] array with the same r axis. NaN values (e.g. every scaled curve
        of a slice that contains none of the phase, where phi = 0) are skipped, so the mean
        at that r is over the slices where the value is defined; it is NaN only if no slice
        has a value.
    """
    if not curve_series:
        raise ValueError('curve_series must not be empty.')

    curves = np.stack(curve_series)  # shape (n_slices, Nr, 2)
    with warnings.catch_warnings():
        # an r with no defined value on any slice -> NaN, which is expected, so no warning
        warnings.simplefilter('ignore', category=RuntimeWarning)
        mean_values = np.nanmean(curves[:, :, 1], axis=0)
    return np.column_stack((curves[0, :, 0], mean_values))


# ==============================================================
# METHOD 1: Mean chord length from the two-point correlation S2
#   Torquato, Random Heterogeneous Materials, Ch.2, Eq. 2.74:
#       ell_c^(i) = -phi_i / (dS2/dr)|_{r=0}
#   Phase-generic: whichever phase's S2 curve is passed in is the phase
#   the returned chord length is for - there is no separate "grain"
#   value, since that assumed a binary pore/grain split that doesn't
#   generalise past two phases.
# ==============================================================

def chord_length_from_S2(s2, num_points=2, dr=1.0):
    """
    Mean chord length of the phase of interest, from its radial S2.

    Parameters
    ----------
    s2 : np.ndarray
        Radial two-point correlation of the PHASE OF INTEREST, with
        s2[0] = phi (that phase's volume fraction).
        Sampled at r = 0, dr, 2*dr, ...  (for pixel images, dr = 1).
    num_points : int
        Number of small-r points used to fit the slope at the origin.
        Real S2(r) curves are concave near r=0 (steep initial drop, then
        flattening), so a fit window wider than a couple of points
        systematically UNDERESTIMATES the slope magnitude at r=0+ and
        thus OVERESTIMATES the chord length (validated against the direct
        run-length method in notebooks/chord_length_comparison.ipynb:
        num_points=2 agrees with the direct method to a few percent, while
        num_points=5 overestimates by ~25-35%, growing worse from there).
        Keep this at 2 (a plain one-step secant) unless there's a specific
        reason to widen it, and re-validate against the direct method if
        you do.
    dr : float
        Radial spacing between S2 samples (1 pixel for image data).

    Returns
    -------
    ell : mean chord length of the phase of interest, same units as dr.
    """
    phi = s2[0]                                   # S2(0) = phase-of-interest volume fraction

    # Clip to the number of samples actually available (e.g. small crops
    # where len(s2) < num_points), so r and s2[:n] always match in length.
    n = min(num_points, len(s2))

    # Actual r-distances of the first n samples
    r = np.arange(n) * dr                          # 0, dr, 2*dr, ...

    # Linear fit over the small-r region (S2 is linear near r=0, Eq. 2.32).
    slope = np.polyfit(r, s2[:n], 1)[0]            # dS2/dr estimated at origin
    slope_mag = abs(slope)                         # |dS2/dr|_0

    return phi / slope_mag                         # Eq. 2.74


# ==============================================================
# METHOD 2: Chord lengths by DIRECT sampling (run-lengths)
#   Definition, Eq. 2.67: chords are the line segments of a
#   scan line that lie entirely within one phase. We measure
#   run-lengths of consecutive phase pixels along scan lines
#   and average over directions to approximate isotropy.
#   This yields the FULL distribution p(z), not just the mean.
# ==============================================================

def _runs_1d(line):
    """Run-lengths of consecutive 1s in a 1D binary array, dropping border runs."""
    padded = np.concatenate(([0], line, [0]))     # sentinel zeros bound the runs
    diff = np.diff(padded)                          # +1 at start, -1 at end
    starts = np.where(diff == 1)[0]               # run start indices
    ends = np.where(diff == -1)[0]                # run end indices
    lengths = ends - starts                        # run lengths
    interior = (starts > 0) & (ends < len(line))  # discard truncated border runs
    return lengths[interior].tolist()


def sample_chords_nd(img, phase=1, axes=None):
    """
    Direct chord-length sampling for 2D OR 3D binary/labeled images.

    Scans along each requested axis by moving that axis to the front and
    iterating over all lines parallel to it. Works for any dimensionality.

    Parameters
    ----------
    img : np.ndarray        2D or 3D array.
    phase : int             Value identifying the phase of interest.
    axes : iterable or None The axes to scan along. Default: all axes
                            (0,1 for 2D; 0,1,2 for 3D).

    Returns
    -------
    np.ndarray of chord lengths (in pixels/voxels).
    """
    B = (img == phase).astype(np.uint8)           # binary indicator array
    if axes is None:
        axes = range(B.ndim)                       # scan every principal axis

    chords = []                                    # accumulate chords
    for ax in axes:                                # one scan direction per axis
        # Move the scan axis to position 0, then flatten the remaining axes so
        # every row of `lines` is a single scan line parallel to `ax`.
        moved = np.moveaxis(B, ax, 0)             # scan axis becomes axis 0
        lines = moved.reshape(moved.shape[0], -1) # columns = individual scan lines
        for line in lines.T:                       # iterate over each scan line
            chords += _runs_1d(line)              # collect its chords
    return np.asarray(chords, dtype=float)


def chord_pdf(chords, nbins=40):
    """
    Empirical chord-length PDF p(z) and mean chord length (Eq. 2.72).

    Returns
    -------
    (z, p_z, mean_chord) : bin centers, normalized density, first moment.
    """
    p_z, edges = np.histogram(chords, bins=nbins, density=True)  # normalized p(z)
    z = 0.5 * (edges[:-1] + edges[1:])            # bin midpoints
    mean_chord = chords.mean()                     # ell_c = <z>, Eq. 2.72
    return z, p_z, mean_chord


def chord_histogram(chords, bin_width=1, max_length=None):
    """
    Chord-length PDF p(z) on bins that each hold the same number of possible lengths -
    what the chord length result windows draw and export.

    Chords measured on a pixel grid are whole numbers (1, 2, 3, ... pixels). Bins of a
    fractional width (e.g. 40 bins over 0-100 px = 2.5 px) would alternately hold 2 and 3
    possible lengths, and even a perfectly flat distribution would come out as a zigzag
    of +-20%. Here every bin holds exactly `bin_width` lengths: bin k covers the lengths
    k*bin_width + 1 ... (k+1)*bin_width, so its edges lie halfway between whole numbers.

    p(z) is normalized over ALL chords, including those longer than max_length, so its
    values don't change with how much of the distribution is shown - the bars together
    hold the fraction of chords up to max_length.

    Args:
        chords: chord lengths in pixels/voxels (whole numbers), e.g. from sample_chords_nd.
        bin_width: width of every bin, in whole pixels (at least 1).
        max_length: longest chord length to include, in pixels - rounded up to a whole
            number of bins. None = the longest chord.

    Returns:
        (edges, p_z): the n+1 bin edges and the n densities, in pixel units. For physical
        units multiply the edges by the pixel size and divide p_z by it.
    """
    chords = np.asarray(chords)
    bin_width = int(bin_width)
    if bin_width < 1:
        raise ValueError(f"bin_width must be a whole number of pixels >= 1, got {bin_width}.")
    if max_length is None:
        max_length = chords.max() if chords.size else 1
    n_bins = max(1, int(np.ceil(max_length / bin_width)))
    edges = 0.5 + bin_width * np.arange(n_bins + 1)

    counts, _ = np.histogram(chords, bins=edges)
    if chords.size == 0:
        return edges, counts.astype(float)  # no chords at all: an empty (all-zero) distribution
    return edges, counts / (chords.size * bin_width)


def chord_length_quantile(chords, fraction=0.99):
    """
    The shortest whole chord length (in pixels) that at least `fraction` of the chords
    don't exceed - e.g. a default for the longest chord length to show, which leaves out
    only a long, sparse tail. Counts the whole-number lengths with np.bincount, which is
    much faster than sorting millions of chords of a large 3D volume.

    Returns 1 if there are no chords.
    """
    chords = np.asarray(chords)
    if chords.size == 0:
        return 1
    counts = np.bincount(np.rint(chords).astype(np.int64))
    covered = np.cumsum(counts)
    return max(1, int(np.searchsorted(covered, fraction * chords.size)))


# ==============================================================
# CONVENIENCE: run both methods and compare, for ONE phase of interest
# ==============================================================

def compare_chord_methods(img, s2_phase, phase=1, num_points=2, dr=1.0):
    """
    Compute the mean chord length of ONE phase both ways and print a
    side-by-side check.

    Parameters
    ----------
    img : np.ndarray
        2D or 3D image (used by the direct method).
    s2_phase : np.ndarray
        Radial S2 of `phase` (s2_phase[0] = that phase's volume fraction) -
        used by the S2-slope method.
    phase : int
        Pixel value identifying the phase of interest. Must match the
        phase `s2_phase` was computed for.

    Returns
    -------
    dict with 'via_S2' and 'direct' mean chord lengths for `phase`.
    """
    ell_via_s2 = chord_length_from_S2(s2_phase, num_points, dr)

    _, _, ell_direct = chord_pdf(sample_chords_nd(img, phase=phase))

    print(f"{'':12s}{'via S2':>12s}{'direct':>12s}")
    print(f"{'phase='+str(phase):12s}{ell_via_s2:12.3f}{ell_direct:12.3f}")

    return {'via_S2': ell_via_s2, 'direct': ell_direct}


def compute_chord_length_result(image: np.ndarray, phase: int = 1,
                                 num_points: int = 2, dr: float = 1.0,
                                 nbins: int = 40) -> Dict:
    """
    Single entry point for the GUI: mean chord length (both methods) and
    the chord-length distribution of ONE phase, for a 2D image or a 3D
    volume. Mirrors compute_2d_polytope_curves()/compute_3d_polytope_curves()'s
    role as the one call a calculation thread needs to make.

    Args:
        image: 2D or 3D array.
        phase: pixel value of the phase of interest. Only `1` is
            supported right now - calculate_s2_periodic()/calculate_s2_periodic_3d()
            always measure the foreground (non-zero) phase, so the S2-based estimate
            would silently be wrong for any other phase. Raises ValueError
            otherwise rather than returning an incorrect number.
        num_points, dr: passed to chord_length_from_S2().
        nbins: passed to chord_pdf().

    Every length is in pixels/voxels (the GUI asks for the pixel size separately and
    scales the results only for display and export).

    Returns
    -------
    dict with keys:
        'phase': the phase computed (currently always 1)
        'ell_via_s2': mean chord length from the S2 slope at r=0
        'ell_direct': mean chord length from direct run-length sampling
        'chords': raw chord lengths (np.ndarray) - the result windows bin these
            themselves (chord_histogram), so the bins can be changed without recomputing
        'z', 'p_z': a quick chord-length PDF with `nbins` bins over the whole range
            (chord_pdf) - not used by the GUI
    """
    # Guard rather than silently computing a wrong number: the periodic S2 functions
    # always measure the foreground phase, so any other `phase` here would give an
    # ell_via_s2 that doesn't actually match the `phase` the caller asked for.
    if phase != 1:
        raise ValueError(
            "compute_chord_length_result only supports phase=1 (foreground) - "
            "the S2 functions always measure the foreground phase, so the "
            "S2-based chord length would be wrong for any other phase."
        )

    # Pick the matching S2 function for the image's dimensionality - this is the
    # single place that dispatches 2D vs 3D, so callers (GUI threads) don't have to.
    # Same periodic S2 as the polytope plots and REV/RES.
    if image.ndim == 2:
        s2_phase = calculate_s2_periodic(image)
    elif image.ndim == 3:
        s2_phase = calculate_s2_periodic_3d(image)
    else:
        raise ValueError('compute_chord_length_result only supports 2D or 3D images.')

    # Method 1: mean chord length from the S2 slope at r=0 (fast - reuses the S2 curve).
    ell_via_s2 = chord_length_from_S2(s2_phase, num_points=num_points, dr=dr)

    # Method 2: direct run-length sampling - gives both the mean AND the full
    # distribution, at the cost of scanning every line in the image/volume.
    chords = sample_chords_nd(image, phase=phase)
    z, p_z, ell_direct = chord_pdf(chords, nbins=nbins)

    # Single dict so the GUI thread only has to emit/pass one object around -
    # 'chords' is kept (not just the histogram) so a plot window can re-bin it
    # or export the raw values to CSV without recomputing anything.
    return {
        'phase': phase,
        'ndim': image.ndim, # 2 -> pixels, 3 -> voxels; lets callers label units correctly
        'ell_via_s2': ell_via_s2,
        'ell_direct': ell_direct,
        'chords': chords,
        'z': z,
        'p_z': p_z,
    }