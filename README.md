# PIA

Digitize classified maps (e.g. landslide susceptibility maps) from figures in
published articles: pick the legend colours, classify the image, mask the map
area, enter ground control points, and export a classified GeoTIFF.

Method: Kreuzer et al. (2025), Natural Hazards,
https://doi.org/10.1007/s11069-025-07487-7

## Install

    pip install -e .

## Use

    pia figure.png          # or: pia figure.png.pia.toml

Get the image out of the PDF without resampling if it is a raster
(`pdfimages -png article.pdf fig`); render the page (`pdftoppm -r 300 -png`)
only for vector maps, since rendering adds in-between colours at every edge.

Workflow in the window:

1. **Pick colour** [C]: click each legend colour, in class order (class 1, 2, ...).
   The colour is the median of a 5x5 patch. The *Magnifier* window outlines
   the pixel under the cursor; move it where you like, its position is kept
   in `~/.config/pia/pia.ini`.
2. **Classify** [R], then tune **ΔE00 max** (the preview follows the slider;
   Ctrl+click it to type a value):
   pixels further from every legend colour stay unclassified (magenta in the
   *Classes* view) and are filled from their nearest classified neighbour.
   The status line shows ΔE under the cursor. Changing the colours marks the
   Classify button; nothing is reclassified until you press it.
3. **Mask**: `auto` takes the largest connected classified region after
   closing small gaps and filling holes; correct it with polygons
   (**Mask +** [A], **Mask -** [S], Enter closes, Backspace removes a vertex).
4. **Georeference**: set the CRS of the coordinates you will type
   (default EPSG:4326). Click graticule lines with **X tick** [X] and
   **Y tick** [Y]; every X tick is combined with every Y tick into a GCP.
   Use **Point** [P] for single points with both coordinates.
   Coordinates may be decimal, `D M` or `D M S`.
5. **Export** [Ctrl+E] writes `figure.tif`: classes 1..k, 0 = nodata,
   warped to the target CRS (default: UTM zone for geographic CRS) with an
   automatic cell size, colour table attached.

[Ctrl+S] saves everything to `figure.png.pia.toml`, a plain text file;
opening the image again restores it. Views: [1] image, [2] classes, [3] result.

## Test

    pip install -e '.[test]'
    pytest
