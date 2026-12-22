"""Synthetic cubes of a galaxy centre: compact [Ne V] and [Ne III], [Ne II] in a ring."""
import os
import shutil

import numpy as np
from astropy.io import fits

import line_maps as lm

RA, DEC, PIXEL, Z = 150.0, 2.0, 0.2, 0.005
OMEGA = (PIXEL / 206264.806)**2


def make_cube(path, start, end, lines, step=0.0025, size=35, cont=0.0, slope=0.0, noise=0.0, pixel=PIXEL, seed=1):
    """lines: {rest wavelength: flux map function of (east, north) in W m^-2 per arcsec^2}."""
    wave = np.arange(start, end, step)
    mid = size // 2
    yy, xx = np.mgrid[:size, :size]
    east, north = -(xx - mid) * pixel, (yy - mid) * pixel
    omega = (pixel / 206264.806)**2
    jy = (cont + slope * (wave - wave.mean()))[:, None, None] * np.ones((1, size, size))
    for rest, pattern in lines.items():
        centre = rest * (1 + Z)
        sigma = centre * 120 / lm.C                                      # 120 km/s wide
        profile = np.exp(-0.5 * ((wave - centre) / sigma)**2) / (sigma * np.sqrt(2 * np.pi))    # per micron
        to_jy = wave**2 / (1e-26 * lm.C * 1e9)
        jy = jy + (profile * to_jy)[:, None, None] * pattern(east, north) * pixel**2
    if noise:
        jy = jy + np.random.default_rng(seed).normal(0, noise, jy.shape)
    h = fits.Header()
    h["CTYPE1"], h["CTYPE2"], h["CTYPE3"] = "RA---TAN", "DEC--TAN", "WAVE"
    h["CUNIT1"], h["CUNIT2"], h["CUNIT3"] = "deg", "deg", "um"
    h["CRVAL1"], h["CRVAL2"], h["CRVAL3"] = RA, DEC, wave[0]
    h["CRPIX1"], h["CRPIX2"], h["CRPIX3"] = mid + 1, mid + 1, 1
    h["CDELT1"], h["CDELT2"], h["CDELT3"] = -pixel / 3600, pixel / 3600, step
    h["PIXAR_SR"] = omega
    cube = (jy / omega / 1e6).astype(np.float32)
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(cube, h, "SCI"),
                  fits.ImageHDU(np.full_like(cube, 1e-3), h, "ERR")]).writeto(path, overwrite=True)


def ring(east, north):
    r = np.hypot(east, north)
    return 4e-18 * (0.15 + np.exp(-0.5 * ((r - 1.6) / 0.35)**2))


def core(peak):
    return lambda east, north: peak * np.exp(-0.5 * (np.hypot(east, north) / 0.5)**2) + 1e-19


if __name__ == "__main__":
    os.makedirs("example_cubes", exist_ok=True)
    make_cube("example_cubes/a.fits", 12.6, 13.2, {12.8136: ring}, cont=2e-4, slope=1e-4, noise=6e-6, seed=1)
    make_cube("example_cubes/b.fits", 14.1, 14.7, {14.3217: core(5e-18)}, cont=2e-4, slope=-1e-4, noise=6e-6, seed=2)
    make_cube("example_cubes/c.fits", 15.3, 15.9, {15.5551: core(8e-18)}, cont=2e-4, noise=6e-6, seed=3)
    lm.main(["example_cubes/a.fits", "example_cubes/b.fits", "example_cubes/c.fits", "--z", str(Z),
             "--line", "NeII", "--line", "NeV", "--line", "NeIII", "--ratio", "NeIII/NeII", "--ratio", "NeV/NeII",
             "--centre", f"{RA} {DEC}", "--aperture", "Core:0,0", "--aperture", "Ring:0,1.6", "--radius", "0.4",
             "--out", "example_maps"])
    shutil.copy("example_maps/maps.png", "example.png")
    print(open("example_maps/apertures.csv").read())
