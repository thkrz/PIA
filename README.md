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

If text or a frame touches the map, erase a white margin around the map in an
image editor first; keep the legend and the coordinate ticks. If white is
itself a class, fill all the paper outside the map with a colour that is not in
the map instead, else the mask covers the whole page.

Workflow in the window:

1. **Pick colour** [C]: click each legend colour, in class order (class 1, 2, ...).
   The colour is the median of a 5x5 patch. Zoom in with
   the mouse wheel to hit small swatches or ticks.
2. **Classify** [R], then tune **ΔE00 max** (the preview follows the slider;
   Ctrl+click it to type a value):
   pixels further from every legend colour stay unclassified (magenta in the
   *Classes* view) and are filled from their nearest classified neighbour.
   The status line shows ΔE under the cursor. Changing the colours marks the
   Classify button; nothing is reclassified until you press it.
   **Auto** sets the highest value that keeps the mask on the map, usually a
   good start.
3. The map area is found automatically: the largest connected classified
   region, after closing gaps and filling holes. Everything else (legend,
   margins) is dimmed and becomes nodata. The mask follows ΔE00 max.
   If thick lines cut the map apart, raise **Gap**: lines up to about twice
   as wide are bridged.
4. **Georeference**: set the CRS of the coordinates you will type
   (default EPSG:4326). Click graticule lines with **X tick** [X] and
   **Y tick** [Y]; every X tick is combined with every Y tick into a GCP.
   Use **Point** [P] for single points with both coordinates.
   Coordinates may be decimal, `D M` or `D M S`.
5. **Export** [Ctrl+E] writes `figure.tif`: classes 1..k, 0 = nodata,
   warped to the target CRS (default: UTM zone for geographic CRS) with an
   automatic cell size, colour table attached.

[Ctrl+S] saves everything to `figure.png.pia.toml`, a plain text file;
opening the image again restores it.

Views: [1] image, [2] classes, [3] result, [4] residual. **Compare** [V] puts
the original beside the current view, with linked zoom and cursor.
The residual is the ΔE00 between each original pixel and the legend colour it
was assigned. It is below ΔE00 max for classified pixels, so higher values
mark pixels filled from a neighbour (roads, labels). It measures colour
mismatch, not correctness: a confusion of two similar legend colours stays low.

## Test

    pip install -e '.[test]'
    pytest
