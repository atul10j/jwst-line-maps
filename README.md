# jwst-line-maps

Maps of emission lines and of line ratios from JWST integral-field cubes (`*_s3d.fits`).

For every spaxel the script fits a straight line to two continuum windows, subtracts it and integrates the rest over the
emission line. It writes a FITS map of the flux and its uncertainty for each line, one overview figure, and a table of
fluxes in circular apertures. The table also gives the range of every line ratio when the aperture is moved by a small
distance, which shows how much a ratio depends on the exact position.

![Maps made from synthetic cubes](https://raw.githubusercontent.com/atul10j/jwst-line-maps/main/example.png)

## Install

Python 3.9 or later:

```
pip install jwst-line-maps
```

## Use

```
jwst-line-maps ch3-short_s3d.fits ch3-medium_s3d.fits ch3-long_s3d.fits --z 0.005 \
    --line NeII --line NeV --line NeIII --ratio NeIII/NeII --ratio NeV/NeII \
    --centre "10h00m00.0s +02d00m00s" --aperture Nucleus:0,0 --aperture Knot:0.1,-1.3 --radius 0.3 --out maps
```

The script picks the cube that covers each line. Built-in lines are H2 S(2) (`H2S2`), [Ne II] (`NeII`), [Ne V] (`NeV`),
[Ne III] (`NeIII`) and H2 S(1) (`H2S1`); any other line can be given as `NAME=rest wavelength in µm`.

For a single spectrum instead of a cube:

```python
import line_maps as lm
flux, error = lm.line_flux(wave, flux_jy, error_jy, rest=12.8136, z=0.005)      # W m^-2
```

In a copy of this repository, `python example.py` makes the figure above from synthetic cubes.

## Notes

- Lines are integrated over ±600 km/s and the continuum comes from 1000-2200 km/s on both sides. For [Ne V] 14.32 µm the
  red window starts at 1500 km/s, because [Cl II] 14.37 µm lies at +970 km/s. The windows are arguments of `line_map`.
- Fluxes are observed values, without corrections for extinction or for the PSF.
- Ratio maps show spaxels where both lines exceed three times their uncertainty. Maps with different pixel sizes are
  compared in surface brightness.
- Maps are not matched to a common PSF, so ratios of lines that are far apart in wavelength need care near a bright nucleus.

## Tests

```
git clone https://github.com/atul10j/jwst-line-maps.git
cd jwst-line-maps
pip install -e ".[test]"
pytest
```

## Author

Atul Kumar Singh

## License

MIT, see `LICENSE`.
