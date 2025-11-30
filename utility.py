# Import

import numpy as np

from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

from astropy.io import fits
from astropy.stats import mad_std
from astropy.visualization import ZScaleInterval

from photutils.detection import DAOStarFinder



def show_data(data, title=None, save_file="", figsize=None, should_show=True):
    """Generic procedure to show an image in the notebook, with an appropriate scaling"""
    
    z1, z2 = ZScaleInterval().get_limits(data)
    plt.figure(figsize=figsize)
    plt.imshow(data, origin="lower", cmap="gray", vmin=z1, vmax=z2)
    
    if title:
        plt.title(title)
    
    if save_file:
        plt.savefig(save_file)

    if should_show:
        plt.show()


def save_data(data, file_name):
    fits.PrimaryHDU(data=data).writeto(file_name + ".fits", overwrite=True)


fields = ['frame id', 'min', 'max', 'mean', 'median', 'mode', 'std', 'mad']


def compute_and_show_background(frame, sky_o, sky_w, sky_h):
    """Computes the background for a given frame with the given dimension and returns it.
    Plots the frame and the cropped area."""
    background_cropped_frame = frame[sky_o[1]:sky_o[1]+sky_w+1,sky_o[0]:sky_o[0]+sky_h+1]

    # plot science image
    fig = plt.figure(figsize=(8,4))
    ax1 = fig.add_subplot(121)
    interval = ZScaleInterval()
    z1, z2 = interval.get_limits(frame)
    ax1.imshow(frame, origin='lower', vmin=z1, vmax=z2, cmap="gray")
    ax1.add_patch(Rectangle(sky_o, sky_h, sky_w, fill=False, edgecolor='red'))
    # plot sky area
    ax2 = fig.add_subplot(122)
    interval = ZScaleInterval()
    z1, z2 = interval.get_limits(background_cropped_frame)
    ax2.imshow(background_cropped_frame, origin='lower', vmin=z1, vmax=z2, cmap="gray")

    return background_cropped_frame


def find_sources(FWHM, nsig, background, frame):
    bkg_sigma = mad_std(background.data)

    daofind = DAOStarFinder(fwhm=FWHM, threshold=nsig*bkg_sigma) # threshold may require adjustment
    sources = daofind(frame)

    sources.sort(keys='peak')
    for col in sources.colnames:
        sources[col].info.format = '%.8g'

    sources["sig_flux"] = np.sqrt(sources["flux"] + sources["npix"] * bkg_sigma)
    sources["sig_mag"] = (2.5/np.log(10)) * sources["sig_flux"] / sources["flux"]

    return sources

