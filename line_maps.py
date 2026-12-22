"""Emission-line maps and line ratios from JWST IFU cubes (MIRI MRS, NIRSpec ``*_s3d.fits``).

For every spaxel a straight line is fitted to two continuum windows and subtracted, and the
residual is integrated over the line. Fluxes are in W m^-2, observed (no extinction or
aperture correction).

Command line
  python line_maps.py CUBE [CUBE ...] --z 0.005 --line NeII --line NeIII [--line NAME=12.345]
         [--ratio NeIII/NeII] [--centre "RA Dec" --aperture NAME:DX,DY --radius 0.3 --shift 0.2]
         [--out maps]

It writes one FITS file per line (flux and uncertainty), a figure and, if apertures are given,
a table of aperture fluxes with the range of every ratio when the aperture is moved.
"""
import argparse
import csv
import os
import warnings

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from scipy.ndimage import map_coordinates

C = 2.99792458e5                                     # km/s
BLUE, RED, HALF = (-2200.0, -1000.0), (1000.0, 2200.0), 600.0      # default windows, km/s

# rest wavelength (micron) and, where the default would hit another line, the red window
LINES = {
    "H2S2": (12.2786, RED),
    "NeII": (12.8136, RED),
    "NeV": (14.3217, (1500.0, 2500.0)),              # [Cl II] 14.368 lies at +970 km/s
    "NeIII": (15.5551, RED),
    "H2S1": (17.0348, RED),
}


def read_cube(path):
    """Read a level-3 IFU cube with a linear wavelength axis."""
    with fits.open(path) as hdul, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        header = hdul["SCI"].header
        if header.get("CTYPE3", "WAVE").strip() != "WAVE":
            raise ValueError(f"{path}: only cubes with a linear wavelength axis are supported")
        wcs = WCS(header).celestial
        pixel = np.arange(header["NAXIS3"]) + 1 - header["CRPIX3"]
        wave = (header["CRVAL3"] + pixel * header["CDELT3"]) * u.Unit(header.get("CUNIT3", "um")).to(u.um)
        return dict(path=path, sci=hdul["SCI"].data.astype(float), wave=wave, wcs=wcs,
                    omega=header["PIXAR_SR"], pixel=np.mean(proj_plane_pixel_scales(wcs)) * 3600)


def _windows(wave, rest, z, half, blue, red):
    v = (wave / (rest * (1 + z)) - 1) * C
    line = np.abs(v) <= half
    cont = ((v >= blue[0]) & (v <= blue[1])) | ((v >= red[0]) & (v <= red[1]))
    covered = v[0] <= blue[0] and v[-1] >= red[1]
    return line, cont, covered


def line_map(cube, rest, z, half=HALF, blue=BLUE, red=RED):
    """Flux and uncertainty (W m^-2 per spaxel) of a line; spaxels with gaps become NaN.

    half, blue, red: half-width of the line and the two continuum windows in km/s.
    The uncertainty comes from the scatter of the continuum windows around their fit.
    """
    line, cont, covered = _windows(cube["wave"], rest, z, half, blue, red)
    if not covered or line.sum() < 3 or cont.sum() < 4:
        raise ValueError(f"line at {rest} um (z = {z}) is not covered by {cube['path']}")
    shape = cube["sci"].shape[1:]
    jy = (cube["sci"] * cube["omega"] * 1e6).reshape(len(cube["wave"]), -1)      # MJy/sr -> Jy
    good = np.isfinite(jy[line | cont]).all(axis=0)
    x = cube["wave"][cont]
    design = np.vstack([np.ones_like(x), x - x.mean()]).T
    coef = np.linalg.lstsq(design, jy[cont][:, good], rcond=None)[0]
    rms = np.sqrt(np.mean((jy[cont][:, good] - design @ coef)**2, axis=0))
    xl = cube["wave"][line]
    net = jy[line][:, good] - coef[0] - np.outer(xl - x.mean(), coef[1])
    # Jy -> W m^-2 per channel: F_lambda = F_nu c / lambda^2, times the channel width
    width = np.gradient(cube["wave"])[line]
    channel = 1e-26 * C * 1e9 / xl**2 * width
    flux, unc = np.full(jy.shape[1], np.nan), np.full(jy.shape[1], np.nan)
    flux[good] = channel @ net
    unc[good] = rms * np.sqrt(np.sum(channel**2))
    return flux.reshape(shape), unc.reshape(shape)


def line_flux(wave, flux, err, rest, z=0.0, half=HALF, blue=(-2400.0, -1200.0), red=(1200.0, 2400.0)):
    """The same measurement for one spectrum (micron, Jy): line flux and uncertainty in W m^-2.

    The uncertainty adds the errors of the line channels and that of the continuum level.
    """
    line, cont, covered = _windows(wave, rest, z, half, blue, red)
    if not covered or line.sum() < 3 or cont.sum() < 4:
        raise ValueError(f"line at {rest} um (z = {z}) is not covered")
    fit = np.polyfit(wave[cont], flux[cont], 1)
    channel = 1e-26 * np.abs(np.gradient(C * 1e9 / wave))[line]
    total = np.sum((flux - np.polyval(fit, wave))[line] * channel)
    level = np.std(flux[cont] - np.polyval(fit, wave[cont])) / np.sqrt(cont.sum()) * channel.sum()
    return total, np.hypot(np.sqrt(np.sum((err[line] * channel)**2)), level)


def aperture_sum(image, wcs, position, radius, sub=8):
    """Sum of an image in a circle (arcsec) and the fraction of the circle without valid data."""
    ny, nx = image.shape
    x0, y0 = (float(v) for v in wcs.world_to_pixel(position))
    r = radius / (np.mean(proj_plane_pixel_scales(wcs)) * 3600)
    xs = np.arange(int(np.floor(x0 - r - 1)), int(np.ceil(x0 + r + 2)))
    ys = np.arange(int(np.floor(y0 - r - 1)), int(np.ceil(y0 + r + 2)))
    step = (np.arange(sub) + 0.5) / sub - 0.5
    px = (xs[:, None] + step).ravel()
    py = (ys[:, None] + step).ravel()
    inside = np.hypot(px[None, :] - x0, py[:, None] - y0) <= r
    weight = inside.reshape(len(ys), sub, len(xs), sub).mean(axis=(1, 3))
    cut = np.full(weight.shape, np.nan)
    iy = np.where((ys >= 0) & (ys < ny))[0]
    ix = np.where((xs >= 0) & (xs < nx))[0]
    if len(iy) and len(ix):
        cut[np.ix_(iy, ix)] = image[np.ix_(ys[iy], xs[ix])]
    ok = np.isfinite(cut)
    if not weight.any():
        return np.nan, 1.0
    return float(np.sum(cut[ok] * weight[ok])), float(weight[~ok].sum() / weight.sum())


def offset(centre, east, north):
    return centre.spherical_offsets_by(east * u.arcsec, north * u.arcsec)


def shift_range(maps, pair, centre, aperture, radius, limit, step=0.1):
    """Smallest and largest log10 ratio when the aperture centre moves by up to ``limit`` arcsec."""
    grid = np.arange(-np.floor(limit / step + 1e-9), np.floor(limit / step + 1e-9) + 1) * step
    values = []
    for dx in grid:
        for dy in grid:
            if np.hypot(dx, dy) <= limit + 1e-9:
                a, b = (aperture_sum(maps[n][0], maps[n][2], offset(centre, aperture[0] + dx, aperture[1] + dy),
                                     radius)[0] for n in pair)
                if a > 0 and b > 0:
                    values.append(np.log10(a / b))
    return (min(values), max(values)) if values else (np.nan, np.nan)


def regrid(image, wcs_from, wcs_to, shape):
    """Bilinear interpolation of a map onto the pixel grid of another cube."""
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    x, y = wcs_from.world_to_pixel(wcs_to.pixel_to_world(xx, yy))
    return map_coordinates(image, [y, x], order=1, cval=np.nan, mode="constant")


def ratio_map(top, bottom, snr=3.0):
    """log10 of a line ratio on the grid of ``bottom`` where both lines exceed ``snr``.

    Each argument is (flux, uncertainty, wcs). Surface brightnesses are compared, so cubes with
    different pixel sizes can be combined.
    """
    f, e, w = bottom
    same = top[2] is w
    ft, et = (top[0], top[1]) if same else (regrid(m, top[2], w, f.shape) for m in top[:2])
    area = 1.0 if same else np.prod(proj_plane_pixel_scales(w)) / np.prod(proj_plane_pixel_scales(top[2]))
    with np.errstate(all="ignore"):
        return np.where((f > snr * e) & (ft > snr * et), np.log10(ft * area / f), np.nan)


# ---------------------------------------------------------------- output and command line

def write_map(path, name, flux, unc, wcs, rest, z):
    header = wcs.to_header()
    header["BUNIT"] = ("W m-2", "per spaxel")
    header["LINE"], header["RESTWAV"], header["ZSOURCE"] = name, (rest, "micron"), z
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(flux, header, "FLUX"),
                  fits.ImageHDU(unc, header, "UNC")]).writeto(path, overwrite=True)


def draw(path, maps, ratios, centre, apertures, radius):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [(n, np.where(m[0] > 3 * m[1], np.log10(np.abs(m[0])), np.nan), m[2],
               "log flux (W m$^{-2}$ spaxel$^{-1}$)", "magma") for n, m in maps.items()]
    panels += [(f"{a}/{b}", ratio_map(maps[a], maps[b]), maps[b][2], "log ratio", "viridis") for a, b in ratios]
    cols = min(3, len(panels))
    rows = -(-len(panels) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.9 * cols, 3.5 * rows), squeeze=False)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    for ax, (title, image, wcs, label, cmap) in zip(axes.flat, panels):
        yy, xx = np.mgrid[:image.shape[0], :image.shape[1]]
        sky = wcs.pixel_to_world(xx, yy)
        ref = centre if centre is not None else sky[image.shape[0] // 2, image.shape[1] // 2]
        east, north = (v.arcsec for v in ref.spherical_offsets_to(sky))
        mesh = ax.pcolormesh(east, north, image, cmap=cmap, shading="nearest")
        fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.03).set_label(label, fontsize=8)
        for name, (dx, dy) in apertures.items():
            ax.add_patch(plt.Circle((dx, dy), radius, fill=False, color="k", lw=1.6))
            ax.add_patch(plt.Circle((dx, dy), radius, fill=False, color="w", lw=0.8))
            ax.annotate(name, (dx, dy + radius), ha="center", va="bottom", fontsize=7, color="w",
                        bbox=dict(fc="k", alpha=0.5, lw=0, pad=1))
        shown = np.isfinite(image)
        reach = 1.05 * max(np.abs(east[shown]).max(), np.abs(north[shown]).max()) if shown.any() else 3
        ax.set(title=title, xlim=(reach, -reach), ylim=(-reach, reach), aspect="equal",
               xlabel="east offset (arcsec)", ylabel="north offset (arcsec)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def parse_line(text):
    name, _, wave = text.partition("=")
    if wave:
        return name, (float(wave), RED)
    if name not in LINES:
        raise argparse.ArgumentTypeError(f"unknown line {name}; use one of {', '.join(LINES)} or NAME=micron")
    return name, LINES[name]


def parse_aperture(text):
    name, _, offsets = text.partition(":")
    try:
        east, north = (float(v) for v in offsets.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not NAME:DX,DY") from None
    return name, (east, north)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cubes", nargs="+")
    p.add_argument("--z", type=float, required=True, help="redshift")
    p.add_argument("--line", action="append", type=parse_line, required=True, metavar="NAME[=MICRON]",
                   help=f"built in: {', '.join(LINES)}")
    p.add_argument("--ratio", action="append", default=[], metavar="A/B", help="ratio of two of the lines")
    p.add_argument("--centre", help='reference position for the apertures, e.g. "10h00m00.0s -20d00m00s"')
    p.add_argument("--aperture", action="append", type=parse_aperture, default=[], metavar="NAME:DX,DY")
    p.add_argument("--radius", type=float, default=0.3, help="aperture radius in arcsec (default 0.3)")
    p.add_argument("--shift", type=float, default=0.2, help="largest shift for the position test (arcsec)")
    p.add_argument("--out", default="maps")
    args = p.parse_args(argv)
    if args.aperture and not args.centre:
        p.error("--aperture needs --centre")
    lines, apertures = dict(args.line), dict(args.aperture)
    ratios = [tuple(r.split("/")) for r in args.ratio]
    for r in ratios:
        if len(r) != 2 or not set(r) <= set(lines):
            p.error(f"--ratio {'/'.join(r)}: both lines must be given with --line")

    os.makedirs(args.out, exist_ok=True)
    cubes = [read_cube(c) for c in args.cubes]
    maps = {}
    for name, (rest, red) in lines.items():
        cube = next((c for c in cubes if _windows(c["wave"], rest, args.z, HALF, BLUE, red)[2]), None)
        if cube is None:
            p.error(f"no cube covers {name} ({rest * (1 + args.z):.3f} um observed) and its continuum windows")
        flux, unc = line_map(cube, rest, args.z, red=red)
        maps[name] = (flux, unc, cube["wcs"])
        write_map(os.path.join(args.out, f"{name}.fits"), name, flux, unc, cube["wcs"], rest, args.z)
        print(f"{name}: {os.path.basename(cube['path'])}, peak {np.nanmax(flux):.3e} W m-2 per spaxel")
    centre = None
    if args.centre:
        centre = SkyCoord(args.centre, unit=(u.hourangle, u.deg) if any(c in args.centre for c in ":hms") else u.deg)
    draw(os.path.join(args.out, "maps.png"), maps, ratios, centre, apertures, args.radius)

    if apertures:
        head = ["aperture"] + [f"{q}_{n}" for n in maps for q in ("F", "e")] + ["missing"]
        head += [f"log_{a}/{b}{s}" for a, b in ratios for s in ("", "_min", "_max")]
        table = []
        for name, (dx, dy) in apertures.items():
            row, flux, missing = [name], {}, 0.0
            for n, (f, e, w) in maps.items():
                flux[n], gap = aperture_sum(f, w, offset(centre, dx, dy), args.radius)
                var, _ = aperture_sum(e**2, w, offset(centre, dx, dy), args.radius)
                row += [f"{flux[n]:.4e}", f"{np.sqrt(var):.1e}"]
                missing = max(missing, gap)
            row.append(f"{missing:.2f}")
            for a, b in ratios:
                value = np.log10(flux[a] / flux[b]) if flux[a] > 0 and flux[b] > 0 else np.nan
                lo, hi = shift_range(maps, (a, b), centre, (dx, dy), args.radius, args.shift)
                row += [f"{value:.3f}", f"{lo:.3f}", f"{hi:.3f}"]
            table.append(row)
        with open(os.path.join(args.out, "apertures.csv"), "w", newline="") as fh:
            csv.writer(fh).writerows([head] + table)
    print("results in", args.out)


if __name__ == "__main__":
    main()
