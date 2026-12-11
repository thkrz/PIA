"""PIA graphical front end (imgui-bundle).

Usage: pia IMAGE | PROJECT.pia.toml
"""

import math
import sys

import numpy as np
from imgui_bundle import hello_imgui, imgui, immapp, implot
from imgui_bundle.imgui import ImVec2, ImVec4
from pyproj import CRS

from . import classify, geo, mask
from .document import Document

TOOLS = [  # name, key, label, hint
    ("view", imgui.Key.escape, "View", "drag to pan, wheel to zoom, double-click to fit"),
    ("color", imgui.Key.c, "Pick colour", "click legend colours in class order, then Classify [R]"),
    ("x", imgui.Key.x, "X tick", "click a vertical graticule line or tick, then enter its X / longitude"),
    ("y", imgui.Key.y, "Y tick", "click a horizontal graticule line or tick, then enter its Y / latitude"),
    ("point", imgui.Key.p, "Point", "click a point of known X and Y"),
    ("add", imgui.Key.a, "Mask +", "click vertices; Enter adds the polygon to the mask, Backspace removes a vertex"),
    ("sub", imgui.Key.s, "Mask -", "click vertices; Enter cuts the polygon from the mask, Backspace removes a vertex"),
]
VIEWS = ["Image", "Classes", "Result"]
UNCLASSIFIED = (255, 0, 255)

RED = ImVec4(0.9, 0.2, 0.2, 1)
GREEN = ImVec4(0.2, 0.85, 0.3, 1)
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


class App:
    def __init__(self, doc: Document):
        self.doc = doc
        self.tool = "view"
        self.view = 1 if doc.project.colors else 0
        self.dim = True  # darken outside the mask
        self.loupe = True  # magnifier window
        self.texture = None
        self.shown = None  # RGBA array currently in the texture
        self.loupe_texture = None
        self.loupe_key = None  # (col, row) shown in the magnifier
        self.loupe_cursor = None  # exact cursor position for the magnifier
        self.dirty = True
        self.fit = True
        self.modified = False
        self.message = ""
        self.cursor = None  # (x, y) pixel coordinates under the mouse
        self.press = None  # screen position of a left-button press inside the plot
        self.poly: list[list[float]] = []
        self.pending = None  # ("x", col) | ("y", row) | ("point", col, row)
        self.open_popup = False
        self.inputs = ["", ""]
        self.input_error = ""
        self._geo_key = None
        self._geo_info = ""

    # --- state changes

    def changed(self, what: str | None = None) -> None:
        """Mark the project modified; what in {eps, mask, edits} invalidates derived rasters."""
        if what:
            getattr(self.doc, f"{what}_changed")()
            self.dirty = True
        self.modified = True

    def save(self) -> None:
        self.message = f"saved {self.doc.save().name}"
        self.modified = False

    def export(self) -> None:
        try:
            self.message = f"wrote {self.doc.export().name}"
        except Exception as e:  # show, don't crash the GUI
            self.message = f"export failed: {e}"
        self.dirty = True  # export classifies with the current colours

    def classify(self) -> None:
        self.doc.classify()
        self.dirty = True
        if self.view == 0:
            self.set_view(1)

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
        if self.loupe:
            self.magnifier()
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
                self.set_tool(name)
        if imgui.is_key_pressed(imgui.Key.r, False):
            self.classify()
        for i, key in enumerate([imgui.Key._1, imgui.Key._2, imgui.Key._3]):
            if imgui.is_key_pressed(key, False):
                self.set_view(i)
        if self.poly:
            if imgui.is_key_pressed(imgui.Key.backspace):
                self.poly.pop()
            if imgui.is_key_pressed(imgui.Key.enter) or imgui.is_key_pressed(imgui.Key.keypad_enter):
                self.close_polygon()

    def set_tool(self, name: str) -> None:
        self.tool = name
        self.poly = []

    def set_view(self, i: int) -> None:
        if i != self.view:
            self.view = i
            self.dirty = True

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
            imgui.text_wrapped(self.message)
        imgui.separator()

        imgui.text("Tool")
        for name, key, label, hint in TOOLS:
            if imgui.radio_button(f"{label} [{imgui.get_key_name(key)}]", self.tool == name):
                self.set_tool(name)
            imgui.set_item_tooltip(hint)
        imgui.text("View")
        for i, label in enumerate(VIEWS):
            if i:
                imgui.same_line()
            if imgui.radio_button(f"{label}##view", self.view == i):
                self.set_view(i)
        ch, self.dim = imgui.checkbox("Dim outside mask", self.dim)
        if ch:
            self.dirty = True
        _, self.loupe = imgui.checkbox("Magnifier window", self.loupe)

        if imgui.collapsing_header("Classes", imgui.TreeNodeFlags_.default_open):
            self.classes_panel()
        if imgui.collapsing_header("Mask", imgui.TreeNodeFlags_.default_open):
            self.mask_panel()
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
            self.changed("eps")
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
            self.changed()
        stale = self.doc.stale
        if stale:
            imgui.push_style_color(imgui.Col_.button, ImVec4(0.75, 0.45, 0.05, 1))
        if imgui.button("Classify [R]"):
            self.classify()
        if stale:
            imgui.pop_style_color()
            imgui.set_item_tooltip("colours changed since the last classification")

    def mask_panel(self) -> None:
        p = self.p
        if imgui.begin_combo("Method", p.mask):
            for name in mask.METHODS:
                if imgui.selectable(name, name == p.mask)[0] and name != p.mask:
                    p.mask = name
                    self.changed("mask")
            imgui.end_combo()
        for label, polys in (("added", p.mask_add), ("cut", p.mask_sub)):
            imgui.push_id(label)
            imgui.text(f"{len(polys)} polygon(s) {label}")
            if polys:
                imgui.same_line()
                if imgui.small_button("undo"):
                    polys.pop()
                    self.changed("edits")
                imgui.same_line()
                if imgui.small_button("clear"):
                    polys.clear()
                    self.changed("edits")
            imgui.pop_id()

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
                self.changed()
        ch, v = imgui.input_float("Cell size", p.cell_size, 0, 0, "%.6g")
        imgui.set_item_tooltip("output pixel size in target units; 0: automatic")
        if ch:
            p.cell_size = max(v, 0.0)
            self.changed()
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
            self.changed()

    def geo_info(self) -> str:
        p = self.p
        key = (p.crs, p.target_crs, p.cell_size, str(p.xticks), str(p.yticks), str(p.points))
        if key != self._geo_key:
            self._geo_key = key
            g = self.doc.gcps()
            try:
                CRS.from_user_input(p.crs)
                if len(g) < 3:
                    raise ValueError("need at least 3 GCPs")
                src, dst = self.doc.crs()
                self._geo_info = f"{len(g)} GCPs -> {dst.name}, cell {self.doc.cell_size():.6g}"
            except Exception as e:
                self._geo_info = f"{len(g)} GCPs: {e}"
        return self._geo_info

    @property
    def p(self):
        return self.doc.project

    # --- image

    def display(self) -> np.ndarray:
        doc, colors = self.doc, np.array(self.doc.classes, dtype=np.uint8).reshape(-1, 3)
        rgb = doc.rgb
        if self.view == 1 and len(colors):
            rgb = np.vstack([UNCLASSIFIED, colors]).astype(np.uint8)[doc.labels]
        elif self.view == 2 and len(colors):
            rgb = np.where(doc.mask[..., None], np.vstack([(255, 255, 255), colors]).astype(np.uint8)[doc.result], rgb)
        if self.dim and len(colors):
            rgb = np.where(doc.mask[..., None], rgb, (rgb * 0.35).astype(np.uint8))
        alpha = np.full(rgb.shape[:2] + (1,), 255, dtype=np.uint8)
        return np.ascontiguousarray(np.concatenate([rgb, alpha], axis=2))

    def image_plot(self) -> None:
        if self.dirty or self.texture is None:
            self.shown = self.display()
            self.texture = hello_imgui.create_texture_gpu_from_rgba_data(self.shown)
            self.loupe_key = None
            self.dirty = False
        h, w = self.doc.shape
        if self.fit:
            implot.set_next_axes_to_fit()
            self.fit = False
        size = ImVec2(-1, -imgui.get_frame_height_with_spacing())
        flags = implot.Flags_.equal | implot.Flags_.no_legend | implot.Flags_.no_mouse_text
        if self.tool != "view":
            flags |= implot.Flags_.crosshairs
        if not implot.begin_plot("##map", size, flags):
            return
        implot.setup_axes("", "", 0, implot.AxisFlags_.invert)
        implot.plot_image(
            "##image",
            imgui.ImTextureRef(self.texture.texture_id()),
            implot.Point(0, 0),
            implot.Point(w, h),
            uv0=ImVec2(0, 1),
            uv1=ImVec2(1, 0),
        )
        self.overlays()
        self.mouse()
        implot.end_plot()

    def magnifier(self, r: int = 10, scale: int = 12) -> None:
        """Movable window with the enlarged (2r+1)^2 pixel neighbourhood of the cursor."""
        # follow the cursor; otherwise stay where it was last (and redraw if the view changed)
        self.loupe_cursor = self.cursor or self.loupe_cursor
        if self.loupe_cursor:
            col, row = math.floor(self.loupe_cursor[0]), math.floor(self.loupe_cursor[1])
            if self.loupe_key != (col, row):
                self.loupe_texture = hello_imgui.create_texture_gpu_from_rgba_data(self.loupe_image(col, row, r, scale))
                self.loupe_key = (col, row)
        size = (2 * r + 1) * scale
        vp = imgui.get_main_viewport()
        imgui.set_next_window_pos(ImVec2(vp.pos.x + vp.size.x - size - 40, vp.pos.y + 40), imgui.Cond_.first_use_ever)
        flags = imgui.WindowFlags_.always_auto_resize | imgui.WindowFlags_.no_scrollbar
        visible, self.loupe = imgui.begin("Magnifier", self.loupe, flags)
        if visible:
            if self.loupe_texture is None or self.loupe_key is None:
                imgui.dummy(ImVec2(size, size))
            else:
                imgui.image(imgui.ImTextureRef(self.loupe_texture.texture_id()), ImVec2(size, size))
                self.loupe_marks(imgui.get_item_rect_min(), r, scale)
            if self.loupe_cursor:
                imgui.text(f"{self.loupe_cursor[0]:.1f}, {self.loupe_cursor[1]:.1f}")
            else:
                imgui.text_disabled("move over the map")
        imgui.end()

    def loupe_image(self, col: int, row: int, r: int, scale: int) -> np.ndarray:
        h, w = self.doc.shape
        n = 2 * r + 1
        patch = np.full((n, n, 4), (40, 40, 40, 255), dtype=np.uint8)  # beyond the image edge
        r0, c0 = row - r, col - r
        rs, cs = slice(max(r0, 0), min(r0 + n, h)), slice(max(c0, 0), min(c0 + n, w))
        if rs.start < rs.stop and cs.start < cs.stop:
            patch[rs.start - r0 : rs.stop - r0, cs.start - c0 : cs.stop - c0] = self.shown[rs, cs]
        return np.ascontiguousarray(patch.repeat(scale, axis=0).repeat(scale, axis=1))

    def loupe_marks(self, o: ImVec2, r: int, scale: int) -> None:
        """Outline the pixel under the cursor and cross the exact (sub-pixel) position."""
        x, y = self.loupe_cursor
        col, row = self.loupe_key
        size = (2 * r + 1) * scale
        dl = imgui.get_window_draw_list()
        black, white = imgui.get_color_u32(ImVec4(0, 0, 0, 1)), imgui.get_color_u32(ImVec4(1, 1, 1, 1))
        a = ImVec2(o.x + r * scale, o.y + r * scale)
        b = ImVec2(a.x + scale, a.y + scale)
        dl.add_rect(a, b, black, thickness=3)
        dl.add_rect(a, b, white, thickness=1)
        cx = o.x + (x - col + r) * scale
        cy = o.y + (y - row + r) * scale
        dl.add_line(ImVec2(cx, o.y), ImVec2(cx, o.y + size), black, 1)
        dl.add_line(ImVec2(o.x, cy), ImVec2(o.x + size, cy), black, 1)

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
        for polys, color in ((p.mask_add, GREEN), (p.mask_sub, RED)):
            for i, poly in enumerate(polys):
                implot.plot_line(f"##poly{id(polys)}{i}", *xy(poly), spec(color, flags=implot.LineFlags_.loop))
        if self.poly:
            pts = self.poly + ([list(self.cursor)] if self.cursor else [])
            color = GREEN if self.tool == "add" else RED
            implot.plot_line("##edit", *xy(pts), spec(color, marker=implot.Marker_.circle, marker_size=3))

    def mouse(self) -> None:
        hovered = implot.is_plot_hovered()
        mp = implot.get_plot_mouse_pos()
        self.cursor = (mp.x, mp.y) if hovered else None
        if hovered and imgui.is_mouse_clicked(imgui.MouseButton_.left):
            self.press = imgui.get_mouse_pos()
        if self.press is not None and imgui.is_mouse_released(imgui.MouseButton_.left):
            q = imgui.get_mouse_pos()
            if hovered and math.hypot(q.x - self.press.x, q.y - self.press.y) < 4:
                self.click(mp.x, mp.y)
            self.press = None

    def click(self, x: float, y: float) -> None:
        h, w = self.doc.shape
        col, row = math.floor(x), math.floor(y)
        inside = 0 <= col < w and 0 <= row < h
        match self.tool:
            case "color" if inside:
                self.p.colors.append(classify.pick(self.doc.rgb, row, col).tolist())
                self.changed()
            case "x":
                self.ask(("x", x))
            case "y":
                self.ask(("y", y))
            case "point":
                self.ask(("point", x, y))
            case "add" | "sub":
                self.poly.append([x, y])

    def close_polygon(self) -> None:
        if len(self.poly) >= 3:
            (self.p.mask_add if self.tool == "add" else self.p.mask_sub).append(self.poly)
            self.changed("edits")
        self.poly = []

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
                self.changed()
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
    # one settings file (window positions, e.g. the magnifier) for all maps: ~/.config/pia/pia.ini
    rp.ini_folder_type = hello_imgui.IniFolderType.app_user_config_folder
    rp.ini_filename = "pia/pia.ini"
    rp.ini_filename_use_app_window_title = False
    addons = immapp.AddOnsParams()
    addons.with_implot = True
    immapp.run(rp, addons)
    return 0
