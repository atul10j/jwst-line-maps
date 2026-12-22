import os
import sys

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import example as ex
import line_maps as lm

CENTRE = SkyCoord(ex.RA, ex.DEC, unit="deg")
FLAT = 3e-18                                                    # W m^-2 arcsec^-2


@pytest.fixture(scope="module")
def flat(tmp_path_factory):
    path = tmp_path_factory.mktemp("cubes") / "flat.fits"
    ex.make_cube(path, 12.6, 13.2, {12.8136: lambda e, n: FLAT + 0 * e}, cont=1e-3, slope=5e-4, noise=1e-6)
    return lm.read_cube(path)


def test_flux_is_recovered_on_a_sloping_continuum(flat):
    flux, unc = lm.line_map(flat, 12.8136, ex.Z)
    assert np.median(flux) == pytest.approx(FLAT * ex.PIXEL**2, rel=2e-3)
    assert np.std(flux) == pytest.approx(np.median(unc), rel=0.25)


def test_uncovered_line_is_refused(flat):
    with pytest.raises(ValueError):
        lm.line_map(flat, 15.5551, ex.Z)


def test_spaxels_with_gaps_are_nan(flat):
    holed = dict(flat, sci=flat["sci"].copy())
    k = np.argmin(abs(flat["wave"] - 12.8136 * (1 + ex.Z)))
    holed["sci"][k, 5, 7] = np.nan
    flux, unc = lm.line_map(holed, 12.8136, ex.Z)
    assert np.isnan(flux[5, 7]) and np.isnan(unc[5, 7])
    assert np.isfinite(flux).sum() == flux.size - 1


def test_aperture_sum_and_missing_fraction(flat):
    flux, _ = lm.line_map(flat, 12.8136, ex.Z)
    total, missing = lm.aperture_sum(flux, flat["wcs"], CENTRE, 0.7)
    assert total == pytest.approx(np.pi * 0.7**2 * FLAT, rel=0.01)
    assert missing == 0
    half = np.where(np.arange(flux.shape[1]) > flux.shape[1] // 2, np.nan, flux)
    total, missing = lm.aperture_sum(half, flat["wcs"], CENTRE, 0.7)
    assert 0.3 < missing < 0.5
    assert lm.aperture_sum(flux, flat["wcs"], lm.offset(CENTRE, 0, 30), 0.7) == (0.0, 1.0)


def test_spectrum_version_agrees_with_the_map(flat):
    flux, _ = lm.line_map(flat, 12.8136, ex.Z)
    y = flat["sci"][:, 10, 10] * flat["omega"] * 1e6
    value, unc = lm.line_flux(flat["wave"], y, np.full_like(y, 1e-6), 12.8136, ex.Z)
    assert value == pytest.approx(flux[10, 10], rel=0.01)
    assert unc > 0


def test_ratio_map_allows_for_pixel_size(tmp_path):
    ex.make_cube(tmp_path / "a.fits", 12.6, 13.2, {12.8136: lambda e, n: FLAT + 0 * e}, noise=1e-7)
    ex.make_cube(tmp_path / "b.fits", 15.3, 15.9, {15.5551: lambda e, n: 2 * FLAT + 0 * e}, noise=1e-7, pixel=0.3)
    a, b = lm.read_cube(tmp_path / "a.fits"), lm.read_cube(tmp_path / "b.fits")
    ne2 = lm.line_map(a, 12.8136, ex.Z) + (a["wcs"],)
    ne3 = lm.line_map(b, 15.5551, ex.Z) + (b["wcs"],)
    ratio = lm.ratio_map(ne3, ne2)
    assert np.nanmedian(ratio) == pytest.approx(np.log10(2), abs=0.005)


def test_shift_range_brackets_the_nominal_ratio(tmp_path):
    ex.make_cube(tmp_path / "a.fits", 12.6, 13.2, {12.8136: ex.ring}, noise=1e-7)
    ex.make_cube(tmp_path / "b.fits", 15.3, 15.9, {15.5551: ex.core(8e-18)}, noise=1e-7)
    maps = {}
    for name, f, rest in (("NeII", "a.fits", 12.8136), ("NeIII", "b.fits", 15.5551)):
        c = lm.read_cube(tmp_path / f)
        maps[name] = lm.line_map(c, rest, ex.Z) + (c["wcs"],)
    nominal = np.log10(np.divide(*(lm.aperture_sum(maps[n][0], maps[n][2], lm.offset(CENTRE, 0, 0.8), 0.3)[0]
                                   for n in ("NeIII", "NeII"))))
    lo, hi = lm.shift_range(maps, ("NeIII", "NeII"), CENTRE, (0, 0.8), 0.3, 0.2)
    assert lo < nominal < hi


def test_command_line(tmp_path, flat):
    out = tmp_path / "out"
    lm.main([flat["path"].__str__(), "--z", str(ex.Z), "--line", "NeII", "--line", "mine=12.85", "--ratio", "mine/NeII",
             "--centre", "10:00:00 +02:00:00", "--aperture", "A:0.5,-0.5", "--radius", "0.5", "--out", str(out)])
    with fits.open(out / "NeII.fits") as hdul:
        assert hdul["FLUX"].header["LINE"] == "NeII"
        assert np.nanmedian(hdul["FLUX"].data) == pytest.approx(FLAT * ex.PIXEL**2, rel=2e-3)
    rows = open(out / "apertures.csv").read().splitlines()
    assert rows[1].startswith("A,") and (out / "maps.png").exists()
    assert float(rows[1].split(",")[1]) == pytest.approx(np.pi * 0.25 * FLAT, rel=0.02)
