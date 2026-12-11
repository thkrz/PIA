"""PIA graphical front end (imgui-bundle).

Usage: pia IMAGE | PROJECT.pia.toml
"""

import math
import sys

import numpy as np
from imgui_bundle import hello_imgui, imgui, immapp, implot
from imgui_bundle.imgui import ImVec2, ImVec4

from . import classify, geo
from .document import Document

TOOLS = [  # name, key, label, hint
    ("view", imgui.Key.escape, "View", "drag to pan, wheel to zoom, double-click to fit"),
    ("color", imgui.Key.c, "Pick colour", "click legend colours in class order, then Classify [R]"),
    ("x", imgui.Key.x, "X tick", "click a vertical graticule line or tick, then enter its X / longitude"),
    ("y", imgui.Key.y, "Y tick", "click a horizontal graticule line or tick, then enter its Y / latitude"),
    ("point", imgui.Key.p, "Point", "click a point of known X and Y"),
]
VIEWS = ["Image", "Classes", "Result", "Residual"]
RESIDUAL_MAX = 20.0  # ΔE00 at the top of the colour scale; fixed, so maps are comparable
UNCLASSIFIED = (255, 0, 255)

RED = ImVec4(0.9, 0.2, 0.2, 1)
YELLOW = ImVec4(1, 0.85, 0.1, 1)
CYAN = ImVec4(0.1, 0.85, 0.95, 1)


def spec(color, weight=2.0, **kw) -> implot.Spec:
    s = implot.Spec(**kw)
    s.line_color = color
    s.line_weight = weight
    s.flags = s.flags | implot.ItemFlags_.no_fit
    return s


def xy(a) -> tuple[np.ndarray, np.ndarray]:
    """Contiguous x and y columns of an (n, >=2) array, as ImPlot wants them."""
    a = np.asarray(a, dtype=float)
    return np.ascontiguousarray(a[:, 0]), np.ascontiguousarray(a[:, 1])


def pack(rgb) -> np.ndarray:
    """RGB colours (..., 3) as one 32-bit RGBA value each, so images are built by plain lookups."""
    rgb = np.asarray(rgb).astype(np.uint8)
    alpha = np.full(rgb.shape[:-1] + (1,), 255, dtype=np.uint8)
    return np.concatenate([rgb, alpha], axis=-1).view(np.uint32)[..., 0]


class App:
    def __init__(self, doc: Document):
        self.doc = doc
        self.tool = "view"
        self.view = 1 if doc.project.colors else 0
        self.dim = True  # darken outside the mask
        self.compare = False  # original beside the current view
        self.rgba = pack(doc.rgb)
        self.dark = pack(doc.rgb * 0.35)  # shown outside the mask
        self.textures = []  # one per plot, left to right
        self.panel = 0  # plot the cursor was last in
        self.residual = None  # ΔE00 image of the residual view
        self.residual_info = ""
        h, w = doc.shape
        self.limits = [implot.BoxedValue(v) for v in (0, w, 0, h)]  # shared by all plots
        self.fit = True
        self.dirty = True
        self.modified = False
        self.message = ""
        self.failed = False  # message is an error
        self.cursor = None  # (x, y) pixel coordinates under the mouse
        self.press = None  # screen position of a left-button press inside the plot
        self.pending = None  # ("x", col) | ("y", row) | ("point", col, row)
        self.open_popup = False
        self.inputs = ["", ""]
        self.input_error = ""
        self._geo_key = None
        self._geo_info = ""

    # --- state changes

    def save(self) -> None:
        self.message = f"saved {self.doc.save().name}"
        self.failed = False
        self.modified = False

    def export(self) -> None:
        try:
            self.message = f"wrote {self.doc.export().name}"
            self.failed = False
        except Exception as e:  # show, don't crash the GUI
            self.message = f"Not exported: {e}"
            self.failed = True
        self.dirty = True  # export classifies with the current colours

    def classify(self) -> None:
        self.doc.classify()
        self.dirty = True
        if self.view == 0:
            self.set_view(1)

    def auto_eps(self) -> None:
        try:
            self.doc.auto_eps()
            self.message = ""
            self.modified = True
        except ValueError as e:
            self.message = f"Auto: {e}"
            self.failed = True
        self.dirty = True

    # --- frame

    def gui(self) -> None:
        self.shortcuts()
        flags = imgui.ChildFlags_.borders | imgui.ChildFlags_.resize_x
        imgui.begin_child("side", ImVec2(hello_imgui.em_size(22), 0), flags)
        self.side_panel()
        imgui.end_child()
        imgui.same_line()
        imgui.begin_child("main")
        self.image_plot()
        self.status_line()
        imgui.end_child()
        self.coordinate_popup()

    def shortcuts(self) -> None:
        io = imgui.get_io()
        if io.want_text_input or imgui.is_popup_open("", imgui.PopupFlags_.any_popup_id):
            return
        ctrl = imgui.Key.mod_ctrl
        if imgui.is_key_chord_pressed(ctrl | imgui.Key.s):
            self.save()
            return
        if imgui.is_key_chord_pressed(ctrl | imgui.Key.e):
            self.export()
            return
        if imgui.is_key_chord_pressed(ctrl | imgui.Key.q):
            hello_imgui.get_runner_params().app_shall_exit = True
            return
        if io.key_ctrl:
            return
        for name, key, *_ in TOOLS:
            if imgui.is_key_pressed(key, False):
                self.tool = name
        if imgui.is_key_pressed(imgui.Key.r, False):
            self.classify()
        for i, key in enumerate([imgui.Key._1, imgui.Key._2, imgui.Key._3, imgui.Key._4]):
            if imgui.is_key_pressed(key, False):
                self.set_view(i)
        if imgui.is_key_pressed(imgui.Key.v, False):
            self.set_compare(not self.compare)

    def set_view(self, i: int) -> None:
        if i != self.view:
            self.view = i
            self.dirty = True

    def set_compare(self, on: bool) -> None:
        self.compare = on
        self.dirty = True
        # the plots change size: keep a zoomed-in spot, but refit if the whole image was visible
        h, w = self.doc.shape
        x0, x1, y0, y1 = (b.value for b in self.limits)
        self.fit = x0 <= 0 and x1 >= w or y0 <= 0 and y1 >= h
        if on and self.view == 0:
            self.view = 2

    # --- side panel

    def side_panel(self) -> None:
        doc, p = self.doc, self.doc.project
        imgui.text(p.image + (" *" if self.modified else ""))
        if imgui.button("Save"):
            self.save()
        imgui.set_item_tooltip("Ctrl+S: write " + doc.path.name)
        imgui.same_line()
        if imgui.button("Export"):
            self.export()
        imgui.set_item_tooltip("Ctrl+E: write the classified GeoTIFF")
        if self.message:
            color = RED if self.failed else imgui.get_style_color_vec4(imgui.Col_.text)
            imgui.push_style_color(imgui.Col_.text, color)
            imgui.text_wrapped(self.message)
            imgui.pop_style_color()
        imgui.separator()

        imgui.text("Tool")
        for name, key, label, hint in TOOLS:
            if imgui.radio_button(f"{label} [{imgui.get_key_name(key)}]", self.tool == name):
                self.tool = name
            imgui.set_item_tooltip(hint)
        imgui.text("View")
        for i, label in enumerate(VIEWS):
            if i % 2:
                imgui.same_line(hello_imgui.em_size(9))
            if imgui.radio_button(f"{label} [{i + 1}]##view", self.view == i):
                self.set_view(i)
        if self.view == 3 and self.residual_info:
            imgui.text_wrapped(self.residual_info)
        ch, on = imgui.checkbox("Compare with original [V]", self.compare)
        if ch:
            self.set_compare(on)
        ch, self.dim = imgui.checkbox("Dim outside mask", self.dim)
        if ch:
            self.dirty = True

        if imgui.collapsing_header("Classes", imgui.TreeNodeFlags_.default_open):
            self.classes_panel()
        if imgui.collapsing_header("Georeference", imgui.TreeNodeFlags_.default_open):
            self.georef_panel()

    def classes_panel(self) -> None:
        p = self.p
        ch, eps = imgui.slider_float("ΔE00 max", p.eps, 0.0, 50.0, "%.2f")
        imgui.set_item_tooltip(
            "colours further than this from every class stay unclassified (magenta)\nCtrl+click to type a value"
        )
        if ch:
            p.eps = min(max(eps, 0.0), 100.0)
            self.doc.reset()
            self.dirty = self.modified = True
        imgui.same_line()
        imgui.begin_disabled(not p.colors)
        if imgui.small_button("Auto"):
            self.auto_eps()
        imgui.end_disabled()
        imgui.set_item_tooltip("highest value that keeps the mask on the map")
        ch, gap = imgui.input_int("Gap (px)", p.gap)
        imgui.set_item_tooltip("the mask bridges lines up to about twice as wide")
        if ch:
            p.gap = min(max(gap, 0), 15)
            self.doc.reset()
            self.dirty = self.modified = True
        action = None
        for i, c in enumerate(p.colors):
            imgui.push_id(i)
            imgui.color_button("##c", ImVec4(c[0] / 255, c[1] / 255, c[2] / 255, 1), 0, ImVec2(hello_imgui.em_size(2), 0))
            imgui.same_line()
            imgui.text(f"{i + 1}  rgb({c[0]}, {c[1]}, {c[2]})")
            imgui.same_line()
            if i > 0 and imgui.small_button("up"):
                action = ("up", i)
            imgui.same_line()
            if imgui.small_button("del"):
                action = ("del", i)
            imgui.pop_id()
        if not p.colors:
            imgui.text_disabled("no classes: pick legend colours [C]")
        if action:
            what, i = action
            if what == "del":
                p.colors.pop(i)
            else:
                p.colors[i - 1], p.colors[i] = p.colors[i], p.colors[i - 1]
            self.modified = True
        stale = self.doc.stale
        if stale:
            imgui.push_style_color(imgui.Col_.button, ImVec4(0.75, 0.45, 0.05, 1))
        if imgui.button("Classify [R]"):
            self.classify()
        if stale:
            imgui.pop_style_color()
            imgui.set_item_tooltip("colours changed since the last classification")

    def georef_panel(self) -> None:
        p = self.p
        for attr, label, hint in (
            ("crs", "CRS", "CRS of the coordinates you enter, e.g. EPSG:4326"),
            ("target_crs", "Target", "output CRS; empty: UTM zone for geographic CRS, else same as CRS"),
        ):
            ch, v = imgui.input_text(label, getattr(p, attr))
            imgui.set_item_tooltip(hint)
            if ch:
                setattr(p, attr, v.strip())
                self.modified = True
        ch, v = imgui.input_float("Cell size", p.cell_size, 0, 0, "%.6g")
        imgui.set_item_tooltip("output pixel size in target units; 0: automatic")
        if ch:
            p.cell_size = max(v, 0.0)
            self.modified = True
        imgui.text_wrapped(self.geo_info())

        rows = [("x", i, f"X {v:g} @ col {c:.1f}") for i, (c, v) in enumerate(p.xticks)]
        rows += [("y", i, f"Y {v:g} @ row {r:.1f}") for i, (r, v) in enumerate(p.yticks)]
        rows += [("point", i, f"{x:g}, {y:g} @ {c:.1f}, {r:.1f}") for i, (c, r, x, y) in enumerate(p.points)]
        lists = {"x": p.xticks, "y": p.yticks, "point": p.points}
        delete = None
        for kind, i, text in rows:
            imgui.push_id(f"{kind}{i}")
            if imgui.small_button("del"):
                delete = (kind, i)
            imgui.same_line()
            imgui.text(text)
            imgui.pop_id()
        if delete:
            lists[delete[0]].pop(delete[1])
            self.modified = True

    def geo_info(self) -> str:
        p = self.p
        key = (p.crs, p.target_crs, p.cell_size, str(p.xticks), str(p.yticks), str(p.points))
        if key != self._geo_key:
            self._geo_key = key
            try:
                g, _, dst, cell = self.doc.georef()
                self._geo_info = f"{len(g)} GCPs -> {dst.name}, cell {cell:.6g}"
            except Exception as e:
                self._geo_info = str(e)
        return self._geo_info

    @property
    def p(self):
        return self.doc.project

    # --- image

    def display(self) -> np.ndarray:
        """Current view as packed RGBA."""
        doc = self.doc
        if not doc.classes:
            return self.rgba
        image = self.rgba
        if self.view == 1:
            image = pack([UNCLASSIFIED, *doc.classes])[doc.labels]
        elif self.view == 2:
            image = pack([(255, 255, 255), *doc.classes])[doc.result]
        elif self.view == 3:
            image = self.residual_rgba()
        return np.where(doc.mask, image, self.dark if self.dim else self.rgba)

    def residual_rgba(self) -> np.ndarray:
        """ΔE00 between the original and the assigned legend colour, on a colour scale."""
        doc = self.doc
        self.residual = doc.classifier.residual(doc.result)
        valid = doc.result > 0
        if not valid.any():
            self.residual_info = "nothing classified"
            return self.rgba
        filled = (doc.labels[valid] == 0).mean()
        self.residual_info = f"median ΔE {np.median(self.residual[valid]):.1f}, {filled:.1%} filled by neighbours"
        lut = [implot.sample_colormap(i / 255, implot.Colormap_.viridis) for i in range(256)]
        lut = pack(np.array([(c.x, c.y, c.z) for c in lut]) * 255)
        i = np.clip(np.nan_to_num(self.residual) / RESIDUAL_MAX * 255, 0, 255).astype(np.uint8)
        return lut[i]

    def image_plot(self) -> None:
        if self.dirty:
            images = [self.rgba, self.display()] if self.compare else [self.display()]
            images = [im.view(np.uint8).reshape(*im.shape, 4) for im in images]
            self.textures = [hello_imgui.create_texture_gpu_from_rgba_data(im) for im in images]
            self.panel = min(self.panel, len(self.textures) - 1)
            self.dirty = False
        scale = self.view == 3 and bool(self.doc.classes)
        bar = hello_imgui.em_size(5) if scale else 0
        avail = imgui.get_content_region_avail()
        gap = imgui.get_style().item_spacing.x
        n = len(self.textures)
        size = ImVec2(
            (avail.x - bar - gap * (n - 1 + scale)) / n,
            avail.y - imgui.get_frame_height_with_spacing(),
        )
        if self.fit:
            implot.set_next_axes_to_fit()
            self.fit = False
        cursor = None
        for i, texture in enumerate(self.textures):
            if i:
                imgui.same_line()
            cursor = self.plot(i, texture, size) or cursor
        self.cursor = cursor
        if imgui.is_mouse_released(imgui.MouseButton_.left):
            self.press = None
        if scale:
            imgui.same_line()
            implot.colormap_scale("ΔE00", 0, RESIDUAL_MAX, ImVec2(bar, size.y), cmap=implot.Colormap_.viridis)

    def plot(self, i: int, texture, size: ImVec2) -> tuple[float, float] | None:
        """Draw panel i; returns the cursor position if the mouse is in it."""
        h, w = self.doc.shape
        cursor = None
        flags = implot.Flags_.equal | implot.Flags_.no_legend | implot.Flags_.no_mouse_text
        if self.tool != "view":
            flags |= implot.Flags_.crosshairs
        if not implot.begin_plot(f"##map{i}", size, flags):
            return None
        implot.setup_axes("", "", 0, implot.AxisFlags_.invert)
        implot.setup_axis_links(implot.ImAxis_.x1, *self.limits[:2])
        implot.setup_axis_links(implot.ImAxis_.y1, *self.limits[2:])
        implot.plot_image(
            "##image",
            imgui.ImTextureRef(texture.texture_id()),
            implot.Point(0, 0),
            implot.Point(w, h),
            uv0=ImVec2(0, 1),
            uv1=ImVec2(1, 0),
        )
        self.overlays()
        if self.cursor and i != self.panel:  # same place in the other panel
            implot.plot_scatter("##twin", *xy([self.cursor]), spec(RED, marker=implot.Marker_.plus, marker_size=10))
        if implot.is_plot_hovered():
            self.panel = i
            cursor = self.mouse()
        implot.end_plot()
        return cursor

    def overlays(self) -> None:
        p = self.p
        lim = implot.get_plot_limits()
        top = min(lim.y.min, lim.y.max)
        left = min(lim.x.min, lim.x.max)
        if p.xticks:
            implot.plot_inf_lines("##xt", np.array([c for c, _ in p.xticks], float), spec(CYAN, 1.0))
            for c, v in p.xticks:
                implot.plot_text(f"{v:g}", c, top, ImVec2(0, 10))
        if p.yticks:
            s = spec(CYAN, 1.0)
            s.flags = s.flags | implot.InfLinesFlags_.horizontal
            implot.plot_inf_lines("##yt", np.array([r for r, _ in p.yticks], float), s)
            for r, v in p.yticks:
                implot.plot_text(f"{v:g}", left, r, ImVec2(30, 0))
        g = np.array(self.doc.gcps(), dtype=float).reshape(-1, 4)
        if len(g):
            implot.plot_scatter("##gcp", *xy(g), spec(YELLOW, marker=implot.Marker_.cross, marker_size=6))

    def mouse(self) -> tuple[float, float]:
        """Handle clicks in the hovered plot; returns the cursor position."""
        mp = implot.get_plot_mouse_pos()
        if imgui.is_mouse_clicked(imgui.MouseButton_.left):
            self.press = imgui.get_mouse_pos()
        if self.press is not None and imgui.is_mouse_released(imgui.MouseButton_.left):
            q = imgui.get_mouse_pos()
            if math.hypot(q.x - self.press.x, q.y - self.press.y) < 4:
                self.click(mp.x, mp.y)
        return mp.x, mp.y

    def click(self, x: float, y: float) -> None:
        h, w = self.doc.shape
        col, row = math.floor(x), math.floor(y)
        inside = 0 <= col < w and 0 <= row < h
        match self.tool:
            case "color" if inside:
                self.p.colors.append(classify.pick(self.doc.rgb, row, col).tolist())
                self.modified = True
            case "x":
                self.ask(("x", x))
            case "y":
                self.ask(("y", y))
            case "point":
                self.ask(("point", x, y))

    def status_line(self) -> None:
        hint = next(t[3] for t in TOOLS if t[0] == self.tool)
        if self.cursor is None:
            imgui.text_disabled(hint)
            return
        h, w = self.doc.shape
        col, row = math.floor(self.cursor[0]), math.floor(self.cursor[1])
        s = f"{self.cursor[0]:.1f}, {self.cursor[1]:.1f}"
        if 0 <= col < w and 0 <= row < h:
            r, g, b = self.doc.rgb[row, col]
            s += f"   rgb({r}, {g}, {b})"
            if self.doc.classes:
                k, d = self.doc.classifier.nearest(row, col)
                s += f"   class {k}" if d < self.p.eps else f"   unclassified, nearest {k}"
                s += f"  ΔE {d:.1f}"
                if self.view == 3 and self.doc.result[row, col]:
                    s += f"   residual {self.residual[row, col]:.1f} to class {self.doc.result[row, col]}"
        imgui.text(s)
        imgui.same_line()
        imgui.text_disabled("   " + hint)

    # --- coordinate entry

    def ask(self, pending) -> None:
        self.pending = pending
        self.inputs = ["", ""]
        self.input_error = ""
        self.open_popup = True

    def coordinate_popup(self) -> None:
        if self.open_popup:
            imgui.open_popup("Coordinate")
            self.open_popup = False
            focus = True
        else:
            focus = False
        opened, _ = imgui.begin_popup_modal("Coordinate", None, imgui.WindowFlags_.always_auto_resize)
        if not opened:
            return
        kind = self.pending[0]
        labels = {"x": ["X / longitude"], "y": ["Y / latitude"], "point": ["X / longitude", "Y / latitude"]}[kind]
        imgui.text_disabled("decimal, 'D M' or 'D M S'; S and W or a minus sign for negative")
        enter = False
        for i, label in enumerate(labels):
            if focus and i == 0:
                imgui.set_keyboard_focus_here()
            e, self.inputs[i] = imgui.input_text(label, self.inputs[i], imgui.InputTextFlags_.enter_returns_true)
            enter |= e
        if self.input_error:
            imgui.text_colored(RED, self.input_error)
        ok = imgui.button("OK") or enter
        imgui.same_line()
        if imgui.button("Cancel") or imgui.is_key_pressed(imgui.Key.escape):
            imgui.close_current_popup()
        elif ok:
            try:
                v = [geo.parse_coord(self.inputs[i]) for i in range(len(labels))]
            except ValueError as e:
                self.input_error = str(e)
            else:
                match self.pending:
                    case ("x", col):
                        self.p.xticks.append([col, v[0]])
                    case ("y", row):
                        self.p.yticks.append([row, v[0]])
                    case ("point", col, row):
                        self.p.points.append([col, row, v[0], v[1]])
                self.modified = True
                imgui.close_current_popup()
        imgui.end_popup()


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or args[0] in ("-h", "--help"):
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    app = App(Document(args[0]))
    rp = hello_imgui.RunnerParams()
    rp.callbacks.show_gui = app.gui
    rp.app_window_params.window_title = f"PIA - {app.doc.project.image}"
    rp.app_window_params.window_geometry.size = (1400, 900)
    # textures must be freed while the OpenGL context exists, else Python crashes on exit
    rp.callbacks.before_exit = lambda: app.textures.clear()
    # one settings file (panel width) for all maps: ~/.config/pia/pia.ini
    rp.ini_folder_type = hello_imgui.IniFolderType.app_user_config_folder
    rp.ini_filename = "pia/pia.ini"
    rp.ini_filename_use_app_window_title = False
    addons = immapp.AddOnsParams()
    addons.with_implot = True
    immapp.run(rp, addons)
    return 0
