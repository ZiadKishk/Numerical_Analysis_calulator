"""
Numerical Analysis Calculator — MAT315
Based on course materials: Fixed Point, Bisection, Newton-Raphson,
Secant, False Position, Halley's, Aitken's, Lagrange/Newton Interpolation,
Numerical Integration & Differentiation, Linear Systems

Pure Python — ONLY stdlib: tkinter + math   (zero third-party packages)
"""

import tkinter as tk                          # tkinter is Python's built-in GUI toolkit — used for all windows, buttons, labels, canvas
from tkinter import messagebox, scrolledtext  # messagebox = pop-up error dialogs; scrolledtext = text area with built-in scrollbar
import math                                   # standard math library — provides sin, cos, log, sqrt, pi, e, etc.

# ─────────────────────────────────────────────────────────────
#  PURE-PYTHON HELPERS  (replace numpy / scipy without any import)
# ─────────────────────────────────────────────────────────────

def _linspace(start, stop, n):
    """Returns a list of n evenly-spaced numbers from start to stop (inclusive). Replaces numpy.linspace."""
    if n < 2:                                  # guard: if fewer than 2 points requested, just return the start value
        return [start]                         # single-element list avoids division-by-zero below
    step = (stop - start) / (n - 1)           # distance between consecutive points: total range ÷ (n-1) intervals
    return [start + i * step for i in range(n)]  # list comprehension: generate each point start + 0*step, 1*step, … (n-1)*step

def _percentile(data, pct):
    """Returns the pct-th percentile of a list. Used to clip outlier y-values on the canvas plotter."""
    if not data:                               # empty list guard — return 0 to avoid errors downstream
        return 0.0                             # default percentile of an empty dataset is 0
    s = sorted(data)                           # sort ascending so we can index by rank
    k = (len(s) - 1) * pct / 100.0            # convert percentile 0-100 to a fractional index into the sorted list
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)  # floor and ceiling indices around the fractional position k
    return s[lo] + (s[hi] - s[lo]) * (k - lo)     # linear interpolation between the two neighbouring values

NAN = float("nan")   # sentinel value: used to break line segments in the plotter when f(x) is undefined (e.g. log(0))

# ─────────────────────────────────────────────────────────────
#  COLOUR PALETTE & FONTS  (dark GitHub-inspired theme)
# ─────────────────────────────────────────────────────────────
BG         = "#0D1117"   # near-black — main window background
PANEL      = "#161B22"   # slightly lighter — sidebar and card backgrounds
ACCENT1    = "#58A6FF"   # blue — headings, active buttons, plot lines
ACCENT2    = "#3FB950"   # green — result highlights, Plot button, success states
ACCENT3    = "#F78166"   # red-orange — scatter points, root markers, category labels
TEXT_PRI   = "#E6EDF3"   # off-white — primary readable text
TEXT_SEC   = "#8B949E"   # muted grey — labels, tick marks, secondary info
BORDER     = "#30363D"   # dark grey — widget borders and grid lines
INPUT_BG   = "#0D1117"   # same as BG — background for Entry and canvas plot area
HOVER      = "#1F2937"   # slightly lighter than PANEL — button hover state

FONT_TITLE  = ("Courier New", 22, "bold")   # large bold monospace — app title in header
FONT_HEAD   = ("Courier New", 13, "bold")   # medium bold monospace — section headings and Calculate button
FONT_BODY   = ("Courier New", 11)           # regular monospace — labels and general body text
FONT_SMALL  = ("Courier New", 9)            # small monospace — sidebar method buttons and radio buttons
FONT_MONO   = ("Courier New", 10)           # regular monospace — Entry widget input text
FONT_RESULT = ("Courier New", 12, "bold")   # bold monospace — the green RESULT banner in the output box


# ─────────────────────────────────────────────────────────────
#  PURE-TKINTER CANVAS PLOTTER  (replaces matplotlib entirely)
# ─────────────────────────────────────────────────────────────

class CanvasPlot(tk.Canvas):
    """
    Lightweight function plotter built entirely on tk.Canvas.
    Supports: line, scatter, fill_between, axes, grid, title, legend.
    Replaces matplotlib entirely — zero third-party dependencies.
    """
    PAD_L = 52   # left padding in pixels — wide enough for y-axis tick labels
    PAD_R = 12   # right padding — small margin on the right edge
    PAD_T = 28   # top padding — space for the plot title text
    PAD_B = 32   # bottom padding — space for x-axis tick labels below the axis

    def __init__(self, master, **kw):
        kw.setdefault("bg", INPUT_BG)          # default background = dark INPUT_BG if caller didn't set one
        kw.setdefault("highlightthickness", 0) # remove the default tkinter focus border around the canvas
        super().__init__(master, **kw)         # call tk.Canvas.__init__ with all keyword args
        self._title  = ""                      # plot title string (empty = no title drawn)
        self._series = []                      # list of data series to draw; each entry is a tuple (kind, ...)
        self._legend = []                      # list of legend entries: (label_text, colour, kind)
        self.bind("<Configure>", lambda e: self._redraw())  # redraw whenever the canvas is resized

    # ── public API — called by the method run handlers ──────────

    def clear(self, title=""):
        self._title  = title   # set a new title for the plot
        self._series = []      # wipe all previously stored data series
        self._legend = []      # wipe all legend entries

    def plot(self, xs, ys, color=ACCENT1, width=1.5, label=""):
        self._series.append(("line", list(xs), list(ys), color, width))  # store a line series as a tuple tagged 'line'
        if label:                                                          # only add a legend entry if a label was provided
            self._legend.append((label, color, "line"))                   # legend entry: text, colour, marker style

    def scatter(self, xs, ys, color=ACCENT3, r=4, label=""):
        self._series.append(("scatter", list(xs), list(ys), color, r))  # store scatter series tagged 'scatter'; r = dot radius
        if label:                                                         # only add legend if label was given
            self._legend.append((label, color, "dot"))                   # legend uses a dot marker for scatter

    def fill_between(self, xs, ys, color=ACCENT1):
        self._series.append(("fill", list(xs), list(ys), color))  # store filled-area series: shades region between curve and y=0

    def axhline(self, y=0, color=TEXT_SEC):
        self._series.append(("hline", y, color))  # store a horizontal reference line at the given y value

    def axvline(self, x=0, color=TEXT_SEC):
        self._series.append(("vline", x, color))  # store a vertical reference line at the given x value

    def draw(self):
        self._redraw()  # public trigger: forces an immediate re-render of all stored series

    def animate(self, frames, interval=120):
        """
        Animate a sequence of plot states.
        frames : list of callables — each callable sets up _series/_title for one frame.
                 Called in order with a delay of `interval` ms between frames.
        interval: milliseconds between frames.
        """
        self._anim_frames   = list(frames)    # store all frame-setup callables
        self._anim_index    = 0               # start at the first frame
        self._anim_interval = interval        # delay between frames in ms
        self._anim_running  = True            # flag so we can cancel mid-animation
        self._anim_job      = None            # will hold the after() job id
        self._anim_step()                     # kick off the first frame immediately

    def stop_animation(self):
        """Cancel any running animation."""
        self._anim_running = False                           # clear flag so _anim_step exits
        if getattr(self, "_anim_job", None):                 # if a scheduled callback exists
            self.after_cancel(self._anim_job)               # cancel it
            self._anim_job = None                           # clear reference

    def _anim_step(self):
        """Called once per animation frame by tkinter's after() scheduler."""
        if not getattr(self, "_anim_running", False):       # animation was cancelled
            return                                           # exit immediately — do not schedule the next frame
        if self._anim_index >= len(self._anim_frames):      # all frames shown
            self._anim_running = False                       # mark finished
            return                                           # exit — animation is complete
        self._anim_frames[self._anim_index]()               # call the current frame setup function
        self._redraw()                                       # re-render the canvas
        self._anim_index += 1                               # advance to next frame
        self._anim_job = self.after(                        # schedule next frame
            self._anim_interval, self._anim_step)           # after() calls _anim_step again after the interval

    # ── internal rendering engine ───────────────────────────────

    def _redraw(self):
        self.delete("all")           # erase every canvas item before redrawing (like clearing a frame buffer)
        W = self.winfo_width()       # current pixel width of the canvas widget
        H = self.winfo_height()      # current pixel height of the canvas widget
        if W < 20 or H < 20:        # canvas is too small to draw anything useful
            return                   # exit early to avoid geometry errors

        pl = self.PAD_L; pr = self.PAD_R   # local copies of left/right padding
        pt = self.PAD_T; pb = self.PAD_B   # local copies of top/bottom padding
        pw = W - pl - pr                   # usable plot area width in pixels
        ph = H - pt - pb                   # usable plot area height in pixels

        # ── compute data bounds ───────────────────────────────
        all_xs, all_ys = [], []          # collect all finite x and y values across every series (to compute axis bounds)
        for s in self._series:           # iterate every stored series tuple
            kind = s[0]                        # first element of every series tuple is the kind tag
            if kind in ("line", "scatter", "fill"):    # these three kinds have x,y data lists
                for x, y in zip(s[1], s[2]):           # iterate paired x and y values
                    if y == y:                          # NaN check: NaN != NaN in Python — skip undefined points
                        all_xs.append(x); all_ys.append(y)  # collect all finite coordinates
            elif kind == "hline":
                all_ys.append(s[1])            # horizontal line contributes only a y value to bounds
            elif kind == "vline":
                all_xs.append(s[1])            # vertical line contributes only an x value to bounds

        if not all_xs: all_xs = [-1, 1]       # fallback x range if no data was added
        if not all_ys: all_ys = [-1, 1]       # fallback y range if no data was added

        xmin, xmax = min(all_xs), max(all_xs) # raw x data bounds
        ymin, ymax = min(all_ys), max(all_ys) # raw y data bounds

        # clip extreme y outliers — prevents one spike from crushing the whole plot
        if len(all_ys) > 4:                   # need at least a few points to compute a meaningful percentile
            y95 = _percentile([abs(v) for v in all_ys], 95) * 1.5  # 95th percentile of |y| × 1.5 gives a generous clip threshold
            if y95 > 0:                        # only clip if threshold is positive (sanity check)
                ymin = max(ymin, -y95)         # clip ymin to -threshold if it's more extreme
                ymax = min(ymax,  y95)         # clip ymax to +threshold if it's more extreme

        xspan = xmax - xmin or 1              # total x range; 'or 1' prevents zero-span if all x are equal
        yspan = ymax - ymin or 1              # total y range; same zero-span guard
        xmin -= xspan * 0.04;  xmax += xspan * 0.04   # add 4% padding left and right so data doesn't touch the border
        ymin -= yspan * 0.08;  ymax += yspan * 0.08   # add 8% padding top and bottom (more to give breathing room)

        def tx(x):
            # transform: map data x → canvas pixel x
            # (x - xmin) / range gives a 0..1 fraction; multiply by plot width pw and offset by left pad pl
            return pl + (x - xmin) / (xmax - xmin) * pw

        def ty(y):
            # transform: map data y → canvas pixel y
            # canvas y increases downward, so we invert: 1 - fraction
            return pt + (1 - (y - ymin) / (ymax - ymin)) * ph

        # ── plot background ───────────────────────────────────
        self.create_rectangle(pl, pt, pl+pw, pt+ph,
                              fill=INPUT_BG, outline=BORDER)   # draw the dark plot area rectangle with a border

        # ── grid + tick labels ────────────────────────────────
        self._draw_grid(tx, ty, xmin, xmax, ymin, ymax, pl, pt, pw, ph)  # delegate grid/tick drawing to helper

        # ── render each series in order ───────────────────────
        for s in self._series:                                 # iterate every stored series and draw it
            kind = s[0]                        # read the kind tag from the series tuple

            if kind == "hline":                                # horizontal reference line
                y0 = ty(s[1])                  # convert data y to canvas pixel y
                if pt <= y0 <= pt+ph:          # only draw if the line is within the plot area vertically
                    self.create_line(pl, y0, pl+pw, y0,
                                     fill=s[2], dash=(4,3), width=1)  # dashed horizontal line across full width

            elif kind == "vline":                              # vertical reference line
                x0 = tx(s[1])                  # convert data x to canvas pixel x
                if pl <= x0 <= pl+pw:          # only draw if within plot area horizontally
                    self.create_line(x0, pt, x0, pt+ph,
                                     fill=s[2], dash=(4,3), width=1)  # dashed vertical line full height

            elif kind == "fill":                               # filled area between curve and y=0
                xs, ys, color = s[1], s[2], s[3]   # unpack the fill series data
                y0px = max(pt, min(pt+ph, ty(0)))   # canvas y pixel for y=0, clamped to plot area
                pts_list = []                       # list of alternating x,y pixel coordinates for the polygon
                # start at y=0 on the left edge of the data
                if xs:                              # only if there are data points
                    pts_list += [tx(xs[0]), y0px]   # bottom-left anchor point of the filled polygon
                for x, y in zip(xs, ys):            # add each curve point to the polygon outline
                    if y == y:                       # skip NaN points
                        pts_list += [tx(x), max(pt, min(pt+ph, ty(y)))]  # add clamped curve point
                if xs:                              # close the polygon back to y=0
                    pts_list += [tx(xs[-1]), y0px]  # bottom-right anchor back to y=0
                if len(pts_list) >= 6:              # need at least 3 points (6 coords) to draw a polygon
                    self.create_polygon(pts_list, fill=color,
                                        stipple="gray25", outline="")  # gray25 stipple gives a semi-transparent shaded look

            elif kind == "line":                               # continuous line series
                xs, ys, color, width = s[1], s[2], s[3], s[4]   # unpack line series
                seg = []                            # current contiguous segment of pixel coords
                for x, y in zip(xs, ys):            # iterate each data point
                    if y != y:                      # NaN encountered → flush the current segment
                        if len(seg) >= 4:           # need at least 2 points (4 coords) to draw a line
                            self.create_line(seg, fill=color,
                                             width=width, smooth=True)  # smooth=True uses Bezier curves between points
                        seg = []                    # reset segment — gap in the curve
                    else:
                        px = tx(x)                          # convert data x to pixel x
                        py = max(pt-2, min(pt+ph+2, ty(y))) # clamp pixel y to ±2px outside plot area (allows slight overflow)
                        seg += [px, py]                     # append this point to the current segment
                if len(seg) >= 4:                           # draw the last (or only) segment
                    self.create_line(seg, fill=color, width=width, smooth=True)  # draw the final (or only) segment

            elif kind == "scatter":                           # scatter plot series
                xs, ys, color, r = s[1], s[2], s[3], s[4]   # unpack scatter series; r = dot radius in pixels
                for x, y in zip(xs, ys):            # iterate each data point
                    if y == y:                      # skip NaN points
                        px, py = tx(x), ty(y)       # convert data coords to canvas pixels
                        self.create_oval(px-r, py-r, px+r, py+r,
                                         fill=color, outline="white", width=1)  # draw a small circle (oval with equal radii)

        # ── clip strips: mask any drawing that overflowed into the padding ─
        self.create_rectangle(0,    0,    pl,      H, fill=PANEL, outline="")  # left margin mask
        self.create_rectangle(pl+pw, 0,   W,       H, fill=PANEL, outline="")  # right margin mask
        self.create_rectangle(0,    0,    W,      pt, fill=PANEL, outline="")  # top margin mask
        self.create_rectangle(0,    pt+ph, W,      H, fill=PANEL, outline="")  # bottom margin mask
        # Re-draw border on top of clips so the plot box edge is clean
        self.create_rectangle(pl, pt, pl+pw, pt+ph, fill="", outline=BORDER)  # plot area border rectangle (no fill)

        # ── title text ────────────────────────────────────────
        if self._title:                            # only draw title if one was set
            self.create_text(pl + pw//2, pt//2 + 2,   # horizontally centred above the plot area
                             text=self._title,
                             fill=TEXT_PRI, font=("Courier New", 9),
                             anchor="center")      # centred above the plot area

        # ── legend ────────────────────────────────────────────
        lx, ly = pl + 8, pt + 8                   # starting pixel position for the legend (top-left of plot area)
        for label, color, lkind in self._legend:   # iterate each legend entry
            if lkind == "line":
                self.create_line(lx, ly+6, lx+18, ly+6, fill=color, width=2)  # short coloured line for line series
            else:
                self.create_oval(lx+5, ly+2, lx+13, ly+10,
                                 fill=color, outline="")   # small filled circle for scatter series
            self.create_text(lx+22, ly+6, text=label, fill=TEXT_PRI,
                             font=("Courier New", 8), anchor="w")  # label text to the right of the marker
            ly += 16   # move down 16 pixels for the next legend entry

    def _draw_grid(self, tx, ty, xmin, xmax, ymin, ymax, pl, pt, pw, ph):
        def nice_ticks(lo, hi, count=6):
            """Compute human-readable tick positions with at most count+1 ticks between lo and hi."""
            span = hi - lo                         # total range to cover
            if span == 0:                          # degenerate case: all values are equal
                return [lo]                        # single tick at that value
            raw = span / count                     # ideal raw step size
            mag = 10 ** math.floor(math.log10(abs(raw) or 1e-10))  # order of magnitude of raw step
            for step in (mag, 2*mag, 2.5*mag, 5*mag, 10*mag):      # try these 'nice' multiples in order
                if span / step <= count + 1:       # stop as soon as the step gives ≤ count+1 ticks
                    break
            start = math.ceil(lo / step) * step   # first tick at or above lo, snapped to the step grid
            ticks, v = [], start                   # accumulate tick values starting from 'start'
            while v <= hi + 1e-9:                  # include hi (with floating-point tolerance)
                ticks.append(round(v, 10)); v += step  # round to avoid floating-point noise in labels
            return ticks

        for xv in nice_ticks(xmin, xmax, 7):      # generate up to 8 nice x tick values
            px = tx(xv)                            # convert tick x value to canvas pixel
            if pl <= px <= pl+pw:                  # only draw ticks that fall inside the plot area
                self.create_line(px, pt+ph, px, pt+ph+4, fill=TEXT_SEC)               # short tick mark below axis
                self.create_line(px, pt, px, pt+ph, fill=BORDER, dash=(2,4))          # dashed vertical grid line
                self.create_text(px, pt+ph+14, text=f"{xv:.3g}",                      # tick label using 3 significant digits
                                 fill=TEXT_SEC, font=("Courier New", 7), anchor="center")  # centred below the tick

        for yv in nice_ticks(ymin, ymax, 5):      # generate up to 6 nice y tick values
            py = ty(yv)                            # convert tick y value to canvas pixel
            if pt <= py <= pt+ph:                  # only draw ticks inside the plot area
                self.create_line(pl-4, py, pl, py, fill=TEXT_SEC)                     # short tick mark left of axis
                self.create_line(pl, py, pl+pw, py, fill=BORDER, dash=(2,4))          # dashed horizontal grid line
                self.create_text(pl-6, py, text=f"{yv:.3g}",                          # tick label using 3 significant digits
                                 fill=TEXT_SEC, font=("Courier New", 7), anchor="e")  # right-aligned left of the tick


# ─────────────────────────────────────────────────────────────
#  NUMERICAL METHODS  (pure math — zero third-party libs)
# ─────────────────────────────────────────────────────────────

def safe_eval(expr_str, x_val):
    """Evaluate a one-variable math expression string at x_val, safely (no dangerous builtins)."""
    ns = {                                         # build the evaluation namespace dict
        "x": x_val,                                # inject the current x value so the expression can reference 'x'
        "sin": math.sin,  "cos": math.cos,  "tan": math.tan,      # standard trig functions (radians)
        "exp": math.exp,  "log": math.log,  "log10": math.log10,  # exponential and logarithm functions
        "sqrt": math.sqrt,"abs": abs,        "pi": math.pi, "e": math.e,  # square root, absolute value, constants π and e
        "sinh": math.sinh,"cosh": math.cosh,"tanh": math.tanh,    # hyperbolic trig functions
        "asin": math.asin,"acos": math.acos,"atan": math.atan,    # inverse trig functions
        "cot": lambda v: math.cos(v)/math.sin(v),                 # cotangent — not in math module, defined as cos/sin
    }
    try:
        return eval(expr_str, {"__builtins__": {}}, ns)  # evaluate expression string safely; empty __builtins__ blocks dangerous calls like open() or __import__()
    except Exception as ex:
        raise ValueError(f"Cannot evaluate f({x_val}): {ex}")  # convert any eval error to a user-friendly message

def _d1(f, x, h=1e-7):
    # first derivative via central difference: [f(x+h) - f(x-h)] / (2h)
    # central difference is O(h²) accurate; h=1e-7 balances truncation and round-off error
    return (safe_eval(f, x+h) - safe_eval(f, x-h)) / (2*h)

def _d2(f, x, h=1e-5):
    # second derivative via three-point formula: [f(x+h) - 2f(x) + f(x-h)] / h²
    # h=1e-5 (larger than _d1's h) avoids catastrophic cancellation in the numerator
    return (safe_eval(f, x+h) - 2*safe_eval(f, x) + safe_eval(f, x-h)) / h**2


# ── Root Finding ──────────────────────────────────────────────

def method_bisection(f, a, b, tol=1e-6, max_iter=100):
    fa, fb = safe_eval(f,a), safe_eval(f,b)              # evaluate f at both bracket endpoints
    if fa*fb > 0: raise ValueError("f(a) and f(b) must have opposite signs.")  # same sign = no guaranteed root between them
    steps, c = [], a                                      # initialise step log; c = current best estimate (starts at a)
    for i in range(1, max_iter+1):                        # iterate up to max_iter times
        c = (a+b)/2; fc = safe_eval(f,c); err = abs(b-a)/2  # midpoint c; f(c); error = half the interval width
        steps.append({"iter":i,"a":a,"b":b,"c":c,"f(c)":fc,"error":err})  # log this iteration
        if err < tol or abs(fc) < tol: break              # converged: interval small enough or midpoint is effectively a root
        if fa*fc < 0: b,fb = c,fc                         # root is in left half [a,c] → update right endpoint
        else:         a,fa = c,fc                         # root is in right half [c,b] → update left endpoint
    return c, steps                                       # return best root estimate and full iteration log

def method_fixed_point(g, x0, tol=1e-6, max_iter=100):
    x, steps = x0, []                                    # start from initial guess x0; empty step log
    for i in range(1, max_iter+1):                        # iterate up to max_iter times
        xn = safe_eval(g,x); err = abs(xn-x)             # compute next iterate xn = g(x); error = |xn - x|
        steps.append({"iter":i,"x_n":x,"x_n+1":xn,"error":err})  # log this iteration
        x = xn                                            # update x to the new iterate
        if err < tol: break                               # converged: successive iterates are close enough
    return x, steps                                       # return fixed point and iteration log

def method_newton_raphson(f, x0, tol=1e-6, max_iter=100):
    x, steps = x0, []                                    # start from initial guess; empty step log
    for i in range(1, max_iter+1):                        # iterate up to max_iter times
        fx = safe_eval(f,x); dfx = _d1(f,x)              # evaluate f(x) and its numerical derivative f'(x)
        if abs(dfx) < 1e-14: raise ValueError("Derivative near zero.")  # flat tangent would cause division by ~zero
        xn = x - fx/dfx; err = abs(xn-x)                 # Newton update: x_new = x - f(x)/f'(x); error = |x_new - x|
        steps.append({"iter":i,"x_n":x,"f(x_n)":fx,"f'(x_n)":dfx,"x_n+1":xn,"error":err})  # log iteration
        x = xn                                            # advance to the new estimate
        if err < tol: break                               # converged: correction step is smaller than tolerance
    return x, steps                                       # return root estimate and iteration log

def method_secant(f, x0, x1, tol=1e-6, max_iter=100):
    steps = []                                            # empty step log
    for i in range(1, max_iter+1):                        # iterate up to max_iter times
        f0,f1 = safe_eval(f,x0), safe_eval(f,x1)         # evaluate f at both current points
        if abs(f1-f0) < 1e-14: raise ValueError("f(x1)-f(x0) near zero.")  # denominator near zero = degenerate secant line
        x2 = x1 - (x1-x0)*f1/(f1-f0); err = abs(x2-x1)  # secant formula: x_new = x1 - f(x1)*(x1-x0)/(f(x1)-f(x0))
        steps.append({"iter":i,"x_n":x0,"x_n+1":x1,"x_n+2":x2,"error":err})  # log iteration
        x0,x1 = x1,x2                                    # shift the two-point window forward
        if err < tol: break                               # converged: correction is small enough
    return x1, steps                                      # x1 holds the last computed estimate

def method_false_position(f, a, b, tol=1e-6, max_iter=100):
    fa,fb = safe_eval(f,a), safe_eval(f,b)               # evaluate f at bracket endpoints
    if fa*fb > 0: raise ValueError("f(a) and f(b) must have opposite signs.")  # sign-change requirement
    steps, c = [], a                                      # empty step log; c = current best estimate
    for i in range(1, max_iter+1):                        # iterate up to max_iter times
        fa,fb = safe_eval(f,a), safe_eval(f,b)            # re-evaluate f at current bracket (a or b may have moved)
        c = (a*fb - b*fa)/(fb-fa); fc = safe_eval(f,c); err = abs(fc)  # regula falsi formula: x-intercept of secant line; error = |f(c)|
        steps.append({"iter":i,"a":a,"b":b,"c":c,"f(c)":fc,"error":err})  # log iteration
        if err < tol: break                               # converged: f(c) is effectively zero
        if fa*fc < 0: b = c                               # root in [a,c] → move right endpoint to c
        else:         a = c                               # root in [c,b] → move left endpoint to c
    return c, steps                                       # return false-position root estimate and log

def method_halley(f, x0, tol=1e-6, max_iter=100):
    x, steps = x0, []                                    # start from initial guess; empty step log
    for i in range(1, max_iter+1):                        # iterate up to max_iter times
        fx=safe_eval(f,x); dfx=_d1(f,x); d2fx=_d2(f,x)  # evaluate f, f', and f'' at current x
        denom = 2*dfx**2 - fx*d2fx                        # Halley's denominator: 2f'² - f·f''
        if abs(denom) < 1e-14: raise ValueError("Denominator near zero.")  # degenerate case: falls back to Newton but undefined here
        xn = x - (2*fx*dfx)/denom; err = abs(xn-x)       # Halley's update formula — cubically convergent near the root
        steps.append({"iter":i,"x_n":x,"f(x_n)":fx,"x_n+1":xn,"error":err})  # log iteration
        x = xn                                            # advance to the new estimate
        if err < tol: break                               # converged: correction is smaller than tolerance
    return x, steps                                       # return root estimate and iteration log

def method_aitken(g, x0, tol=1e-6, max_iter=100):
    x, steps = x0, []                                    # start from initial guess; empty step log
    for i in range(1, max_iter+1):                        # iterate up to max_iter times
        x1 = safe_eval(g,x); x2 = safe_eval(g,x1)        # generate two successive iterates: x1=g(x), x2=g(x1)
        denom = x2 - 2*x1 + x                             # Aitken's Δ² denominator: second difference of the sequence
        if abs(denom) < 1e-14:                            # denominator near zero means the sequence has already converged
            steps.append({"iter":i,"x_n":x,"x_n+1":x1,"x_acc":x1,"error":0.0})  # log with zero error
            x=x1; break                                   # accept x1 as the fixed point
        xa = x - (x1-x)**2/denom; err = abs(xa-x)        # Aitken's extrapolated estimate: collapses 3 iterates into a much better one
        steps.append({"iter":i,"x_n":x,"x_n+1":x1,"x_acc":xa,"error":err})  # log: x_acc is the accelerated estimate
        x = xa                                            # continue from the accelerated estimate next iteration
        if err < tol: break                               # converged: extrapolated correction is small enough
    return x, steps                                       # return accelerated fixed point and iteration log


# ── Interpolation ─────────────────────────────────────────────

def lagrange_interpolation(xs, ys, x_eval):
    result, basis = 0.0, []                               # accumulator for P(x_eval); list of basis polynomial values
    for i in range(len(xs)):                              # loop over each data node i
        li = 1.0                                          # start the i-th Lagrange basis polynomial at 1
        for j in range(len(xs)):                          # multiply by each factor (x_eval - x_j)/(x_i - x_j)
            if i != j:                                    # skip j=i to avoid division by zero
                li *= (x_eval-xs[j])/(xs[i]-xs[j])       # accumulate the product of basis factors
        basis.append(li); result += ys[i]*li              # store L_i(x_eval) and add y_i * L_i to the result
    return result, basis                                  # return interpolated value and list of individual basis values

def newton_divided_differences(xs, ys):
    n = len(xs); table = [list(ys)]                       # table[0] = original y values (zeroth divided differences)
    for k in range(1, n):                                 # build each successive column of the divided-difference table
        row = [(table[k-1][i+1]-table[k-1][i])/(xs[i+k]-xs[i])  # k-th divided difference: (prev[i+1]-prev[i]) / (x[i+k]-x[i])
               for i in range(n-k)]                       # each column is one shorter than the previous
        table.append(row)                                 # append the new column to the table
    return [table[k][0] for k in range(n)], table        # coefficients = first element of each column; return with full table

def newton_dd_eval(xs, coeffs, x_eval):
    result, prod = coeffs[0], 1.0                         # start with the zeroth coefficient f[x0]; prod tracks (x-x0)(x-x1)…
    for k in range(1, len(coeffs)):                       # add each higher-order term
        prod *= (x_eval-xs[k-1]); result += coeffs[k]*prod  # prod accumulates basis products; add coeff[k]*prod to result
    return result                                         # return Newton polynomial evaluated at x_eval


# ── Numerical Integration ──────────────────────────────────────

def trapezoidal_rule(f, a, b, n):
    h = (b-a)/n                                      # width of each sub-interval: total range ÷ number of intervals
    xs = [a+i*h for i in range(n+1)]                 # generate n+1 evenly-spaced x values from a to b
    ys = [safe_eval(f,x) for x in xs]                # evaluate f at each x value
    result = h*(ys[0]/2 + sum(ys[1:-1]) + ys[-1]/2) # trapezoidal formula: endpoints get weight 1/2, interior points get weight 1
    return result, [{"i":i,"x_i":xs[i],"f(x_i)":ys[i]} for i in range(n+1)]  # return result and per-point log

def simpsons_rule(f, a, b, n):
    if n%2 != 0: n += 1                              # Simpson's rule requires an even number of sub-intervals — auto-correct
    h = (b-a)/n                                      # sub-interval width
    xs = [a+i*h for i in range(n+1)]                 # n+1 evenly-spaced sample points
    ys = [safe_eval(f,x) for x in xs]                # function values at each sample point
    s = ys[0]+ys[-1]                                 # start accumulator with endpoint values (weight 1 each)
    for i in range(1,n): s += (4 if i%2 else 2)*ys[i]  # odd-indexed interior points get weight 4; even-indexed get weight 2
    return s*h/3, [{"i":i,"x_i":xs[i],"f(x_i)":ys[i]} for i in range(n+1)]  # multiply by h/3 per Simpson's formula

def romberg_integration(f, a, b, order=4):
    R = [[0.0]*order for _ in range(order)]           # 2D table R[i][j]; R[i][0] = trapezoidal with 2^i sub-intervals
    steps = []                                        # log of each table entry computed
    for i in range(order):                            # compute base trapezoidal estimates for i=0,1,…,order-1
        n=2**i; h=(b-a)/n                             # double the number of intervals each row: 1, 2, 4, 8, …
        xs=[a+j*h for j in range(n+1)]                # sample points for this row's trapezoidal estimate
        ys=[safe_eval(f,x) for x in xs]               # function values at those points
        R[i][0] = h*(ys[0]/2+sum(ys[1:-1])+ys[-1]/2) # trapezoidal estimate at this refinement level
        steps.append(f"R[{i}][0] = {R[i][0]:.8f}")   # log this base estimate
    for j in range(1,order):                          # Richardson extrapolation: combine columns to eliminate error terms
        for i in range(j,order):                      # each column j uses rows from j onwards
            R[i][j] = R[i][j-1]+(R[i][j-1]-R[i-1][j-1])/(4**j-1)  # extrapolation formula: eliminates O(h^(2j)) error
            steps.append(f"R[{i}][{j}] = {R[i][j]:.8f}")  # log this refined estimate
    return R[order-1][order-1], R, steps              # best estimate is the bottom-right corner of the table

def _gl_nodes_weights(n):
    """Gauss-Legendre nodes and weights on [-1,1] computed via Newton's method on Legendre polynomial recurrence."""
    nodes, weights = [], []                           # will accumulate node positions and corresponding weights
    for i in range(1, n//2+1):                       # loop over unique node pairs (nodes are symmetric about 0)
        xi = math.cos(math.pi*(i-0.25)/(n+0.5))      # initial guess for i-th node using Chebyshev approximation
        for _ in range(100):                          # Newton-Raphson refinement loop (converges in <20 iterations typically)
            p0,p1 = 1.0,xi                            # initialise Legendre polynomial recurrence: P0=1, P1=x
            for k in range(2,n+1): p0,p1 = p1,((2*k-1)*xi*p1-(k-1)*p0)/k  # recurrence: P_k = [(2k-1)x P_{k-1} - (k-1)P_{k-2}] / k
            dp = n*(p0-xi*p1)/(1-xi*xi)               # derivative of P_n via the standard formula: P_n' = n(P_{n-1}-xP_n)/(1-x²)
            dx = p1/dp; xi -= dx                      # Newton step: x_new = x - P_n(x)/P_n'(x)
            if abs(dx) < 1e-15: break                 # converged: correction is below machine epsilon
        p0,p1 = 1.0,xi                                # recompute the Legendre polynomial at the converged node for weight
        for k in range(2,n+1): p0,p1 = p1,((2*k-1)*xi*p1-(k-1)*p0)/k  # same recurrence as above
        dp = n*(p0-xi*p1)/(1-xi*xi)                   # derivative at the converged node
        w = 2.0/((1-xi*xi)*dp*dp)                     # Gauss-Legendre weight formula: w = 2 / [(1-x²)(P_n'(x))²]
        nodes+=[-xi,xi]; weights+=[w,w]               # nodes are symmetric: ±xi both have the same weight
    if n%2==1:                                        # odd n has an extra node at x=0 (the midpoint)
        nodes.append(0.0)                             # add the zero node
        p0,p1=1.0,0.0                                 # P_0(0)=1, P_1(0)=0
        for k in range(2,n+1): p0,p1=p1,((2*k-1)*0.0*p1-(k-1)*p0)/k  # evaluate P_n(0) via recurrence
        dp=n*p0                                       # P_n'(0) = n·P_{n-1}(0) simplifies because P_1(0)=0
        weights.append(2.0/(dp*dp))                   # weight at x=0
    pairs=sorted(zip(nodes,weights))                  # sort node-weight pairs by node position (ascending)
    return [p[0] for p in pairs],[p[1] for p in pairs]  # return separate sorted nodes and weights lists

def gauss_legendre(f, a, b, n=5):
    pts,wts = _gl_nodes_weights(n)                    # get the n Gauss nodes on [-1,1] and their weights
    mid,half = (a+b)/2,(b-a)/2                        # affine transform parameters: t = mid + half*xi maps [-1,1] → [a,b]
    result,nv = 0.0,[]                                # accumulate integral; nv = per-node detail log
    for xi,wi in zip(pts,wts):                        # loop over each Gauss node and its weight
        t=mid+half*xi; fv=safe_eval(f,t)              # map node xi to actual interval; evaluate f there
        nv.append({"node":xi,"t":t,"f(t)":fv,"weight":wi,"contribution":wi*fv})  # log this node's contribution
        result+=wi*fv                                 # accumulate weighted function value
    return result*half, nv                            # multiply by half (Jacobian of the affine map [a,b]→[-1,1])


# ── Numerical Differentiation ─────────────────────────────────

def forward_diff(f,x,h=1e-4):
    # Forward difference: f'(x) ≈ [f(x+h) - f(x)] / h
    # First-order accurate O(h) — uses one function evaluation ahead of x
    return (safe_eval(f,x+h)-safe_eval(f,x))/h

def backward_diff(f,x,h=1e-4):
    # Backward difference: f'(x) ≈ [f(x) - f(x-h)] / h
    # First-order accurate O(h) — uses one function evaluation behind x
    return (safe_eval(f,x)-safe_eval(f,x-h))/h

def central_diff(f,x,h=1e-4):
    # Central difference: f'(x) ≈ [f(x+h) - f(x-h)] / (2h)
    # Second-order accurate O(h²) — much more accurate than forward/backward for the same h
    return (safe_eval(f,x+h)-safe_eval(f,x-h))/(2*h)

def second_diff(f,x,h=1e-4):
    # Second derivative: f''(x) ≈ [f(x+h) - 2f(x) + f(x-h)] / h²
    # Standard three-point second-derivative formula, accurate to O(h²)
    return (safe_eval(f,x+h)-2*safe_eval(f,x)+safe_eval(f,x-h))/h**2


# ── Partial Derivatives (two-variable functions f(x,y)) ───────

def safe_eval_2d(expr_str, x_val, y_val):
    """Evaluate a two-variable expression f(x,y) safely — same sandbox as safe_eval but includes y."""
    ns = {
        "x": x_val, "y": y_val,                       # inject both variables into the evaluation namespace
        "sin": math.sin,  "cos": math.cos,  "tan": math.tan,     # trig functions
        "exp": math.exp,  "log": math.log,  "log10": math.log10, # exponential and logarithm
        "sqrt": math.sqrt,"abs": abs,        "pi": math.pi, "e": math.e,  # sqrt, abs, constants
        "sinh": math.sinh,"cosh": math.cosh,"tanh": math.tanh,            # hyperbolic functions
        "asin": math.asin,"acos": math.acos,"atan": math.atan,            # inverse trig
        "cot": lambda v: math.cos(v)/math.sin(v),                         # cotangent defined as cos/sin
    }
    try:
        return eval(expr_str, {"__builtins__": {}}, ns)  # evaluate safely; __builtins__ blocked to prevent dangerous calls
    except Exception as ex:
        raise ValueError(f"Cannot evaluate f({x_val},{y_val}): {ex}")

def partial_dx(f, x, y, h=1e-5):
    """First partial derivative ∂f/∂x (central difference)."""
    return (safe_eval_2d(f,x+h,y) - safe_eval_2d(f,x-h,y)) / (2*h)

def partial_dy(f, x, y, h=1e-5):
    """First partial derivative ∂f/∂y (central difference)."""
    return (safe_eval_2d(f,x,y+h) - safe_eval_2d(f,x,y-h)) / (2*h)

def partial_dx2(f, x, y, h=1e-5):
    """Second partial derivative ∂²f/∂x²."""
    return (safe_eval_2d(f,x+h,y) - 2*safe_eval_2d(f,x,y) + safe_eval_2d(f,x-h,y)) / h**2

def partial_dy2(f, x, y, h=1e-5):
    """Second partial derivative ∂²f/∂y²."""
    return (safe_eval_2d(f,x,y+h) - 2*safe_eval_2d(f,x,y) + safe_eval_2d(f,x,y-h)) / h**2

def partial_dxdy(f, x, y, h=1e-5):
    """Mixed partial derivative ∂²f/∂x∂y."""
    return (safe_eval_2d(f,x+h,y+h) - safe_eval_2d(f,x+h,y-h)
            - safe_eval_2d(f,x-h,y+h) + safe_eval_2d(f,x-h,y-h)) / (4*h**2)

def gradient_magnitude(f, x, y, h=1e-5):
    """Magnitude of gradient |∇f| = sqrt((∂f/∂x)² + (∂f/∂y)²)."""
    fx = partial_dx(f, x, y, h)
    fy = partial_dy(f, x, y, h)
    return math.sqrt(fx**2 + fy**2)


# ── Double Integration ────────────────────────────────────────

def double_integral_simpson(f, ax, bx, ay, by, nx=10, ny=10):
    """
    Approximates ∬ f(x,y) dy dx over [ax,bx]×[ay,by]
    using composite Simpson's 1/3 rule in both dimensions.
    nx and ny must be even (auto-adjusted if not).
    Returns (result, steps_list).
    """
    if nx % 2 != 0: nx += 1
    if ny % 2 != 0: ny += 1
    hx = (bx - ax) / nx
    hy = (by - ay) / ny
    xs = [ax + i*hx for i in range(nx+1)]
    ys = [ay + j*hy for j in range(ny+1)]

    def simp_weight_x(i): return 1 if i in (0,nx) else (4 if i%2 else 2)  # Simpson x-weights: 1 for endpoints, 4 for odd interior, 2 for even interior
    def simp_weight_y(j): return 1 if j in (0,ny) else (4 if j%2 else 2)  # Simpson y-weights: same pattern in y direction

    total = 0.0          # accumulates the weighted sum across all (i,j) grid points
    steps = []           # log list — one entry per x-strip showing its contribution
    for i, xi in enumerate(xs):      # outer loop over x grid points
        row_sum = 0.0                 # accumulate weighted f-values along this x-strip (varying j)
        for j, yj in enumerate(ys):  # inner loop over y grid points at fixed xi
            fval = safe_eval_2d(f, xi, yj)          # evaluate f(xi, yj)
            w = simp_weight_x(i) * simp_weight_y(j) # combined 2D weight = product of x-weight and y-weight
            row_sum += w * fval                      # add weighted function value to this strip's sum
        steps.append({"i": i, "x_i": xi, "row_contrib": row_sum * hx * hy / 9})  # log this strip's scaled contribution
        total += row_sum             # add this strip to the grand total
    result = total * hx * hy / 9    # scale by hx*hy/9 (the Simpson 2D constant)
    return result, steps             # return integral result and per-strip log

def double_integral_gauss(f, ax, bx, ay, by, nx=5, ny=5):
    """
    Approximates ∬ f(x,y) dy dx using Gauss-Legendre quadrature
    with nx nodes in x and ny nodes in y.
    Returns (result, steps_list).
    """
    pts_x, wts_x = _gl_nodes_weights(nx)          # Gauss-Legendre nodes and weights for the x direction
    pts_y, wts_y = _gl_nodes_weights(ny)          # Gauss-Legendre nodes and weights for the y direction
    midx, halfx = (ax+bx)/2, (bx-ax)/2            # affine map parameters: maps [-1,1] → [ax,bx]
    midy, halfy = (ay+by)/2, (by-ay)/2            # affine map parameters: maps [-1,1] → [ay,by]
    total = 0.0           # accumulates the weighted sum
    steps = []            # log list — one entry per (xi,yj) node pair
    k = 0                 # global node-pair counter for the log
    for xi, wi in zip(pts_x, wts_x):              # outer loop: each x Gauss node xi with its weight wi
        tx = midx + halfx*xi                      # map x node from [-1,1] to [ax,bx]
        for yj, wj in zip(pts_y, wts_y):         # inner loop: each y Gauss node yj with its weight wj
            ty = midy + halfy*yj                  # map y node from [-1,1] to [ay,by]
            fval = safe_eval_2d(f, tx, ty)        # evaluate f at the mapped (tx, ty) point
            contrib = wi * wj * fval              # contribution of this node pair: weight_x × weight_y × f(tx,ty)
            steps.append({"k": k, "x": tx, "y": ty, "f(x,y)": fval,   # log node details
                           "w_i*w_j": wi*wj, "contrib": contrib})
            total += contrib                      # add node contribution to running total
            k += 1                                # increment global node-pair counter
    result = total * halfx * halfy               # multiply by Jacobian halfx*halfy to convert from [-1,1]² to [ax,bx]×[ay,by]
    return result, steps                          # return integral approximation and node log

def double_integral_trapezoidal(f, ax, bx, ay, by, nx=10, ny=10):
    """
    Approximates ∬ f(x,y) dy dx using composite Trapezoidal rule.
    Returns (result, steps_list).
    """
    hx = (bx - ax) / nx             # step size in the x direction
    hy = (by - ay) / ny             # step size in the y direction
    xs = [ax + i*hx for i in range(nx+1)]  # nx+1 evenly-spaced x grid points from ax to bx
    ys = [ay + j*hy for j in range(ny+1)]  # ny+1 evenly-spaced y grid points from ay to by

    def tw_x(i): return 0.5 if i in (0, nx) else 1.0  # trapezoidal x-weight: 0.5 for first/last, 1.0 for interior
    def tw_y(j): return 0.5 if j in (0, ny) else 1.0  # trapezoidal y-weight: same pattern in y direction

    total = 0.0          # accumulates the weighted sum
    steps = []           # log list — one entry per x strip
    for i, xi in enumerate(xs):        # outer loop over x grid points
        row_sum = 0.0                   # accumulate weighted values along this x-strip
        for j, yj in enumerate(ys):    # inner loop over y grid points
            fval = safe_eval_2d(f, xi, yj)          # evaluate f(xi, yj)
            row_sum += tw_x(i) * tw_y(j) * fval     # add weight_x × weight_y × f to strip sum
        steps.append({"i": i, "x_i": xi, "row_contrib": row_sum * hx * hy})  # log this strip's contribution
        total += row_sum               # add strip total to grand total
    result = total * hx * hy          # scale by hx*hy (cell area) to get the integral
    return result, steps              # return result and strip log


# ── Non-Linear Systems ───────────────────────────────────────

def safe_eval_system(exprs, vals):
    """
    Evaluate a list of expressions [f1, f2, ...] at a dict of variable values.
    vals = {'x1': v1, 'x2': v2, ...}  — supports up to x5.
    Returns a list of float results.
    """
    ns = dict(vals)                                       # start namespace with variable values (x1, x2, ...)
    ns.update({                                           # extend namespace with all allowed math functions
        "sin": math.sin,  "cos": math.cos,  "tan": math.tan,      # trig functions
        "exp": math.exp,  "log": math.log,  "log10": math.log10,  # exponentials and logarithms
        "sqrt": math.sqrt,"abs": abs,        "pi": math.pi, "e": math.e,  # sqrt, absolute value, constants
        "sinh": math.sinh,"cosh": math.cosh,"tanh": math.tanh,    # hyperbolic functions
        "asin": math.asin,"acos": math.acos,"atan": math.atan,    # inverse trig
    })                                                    # namespace is now complete — ready for eval
    results = []                                          # collect evaluated values
    for expr in exprs:                                    # evaluate each equation expression
        try:
            results.append(float(eval(expr, {"__builtins__": {}}, ns)))  # safe eval with blocked builtins
        except Exception as ex:
            raise ValueError(f"Cannot evaluate '{expr}': {ex}")  # user-friendly error
    return results                                        # return list of f_i values at current point

def _numerical_jacobian(exprs, vals, h=1e-6):
    """
    Compute the Jacobian matrix J[i][j] = ∂f_i/∂x_j numerically
    using central differences.  vals is a dict {'x1':v1, 'x2':v2, ...}.
    Returns J as a list-of-lists.
    """
    keys = sorted(vals.keys())                            # ['x1','x2',...] — sorted for consistent column order
    n = len(exprs)                                        # number of equations = number of rows in J
    J = [[0.0]*n for _ in range(n)]                       # initialise n×n Jacobian with zeros
    f0 = safe_eval_system(exprs, vals)                    # baseline function values at current point
    for j, key in enumerate(keys):                        # for each variable (column j)
        vp = dict(vals); vp[key] += h                     # perturb variable key forward by h
        vm = dict(vals); vm[key] -= h                     # perturb variable key backward by h
        fp = safe_eval_system(exprs, vp)                  # f evaluated at +h
        fm = safe_eval_system(exprs, vm)                  # f evaluated at -h
        for i in range(n):                                # fill column j of the Jacobian
            J[i][j] = (fp[i] - fm[i]) / (2 * h)          # central difference: ∂f_i/∂x_j ≈ [f_i(x+h) - f_i(x-h)] / 2h
    return J                                              # return the complete numerical Jacobian

def nonlinear_newton(exprs, x0_dict, tol=1e-6, max_iter=50):
    """
    Newton-Raphson for non-linear systems:
        x_{k+1} = x_k - J(x_k)^{-1} · F(x_k)
    Solves J·Δx = -F then updates x ← x + Δx using Gaussian elimination.
    exprs  : list of equation strings, each = 0  (e.g. 'x1**2 + x2**2 - 4')
    x0_dict: initial guess dict {'x1': v1, 'x2': v2, ...}
    Returns (solution_dict, steps_list).
    """
    x = dict(x0_dict)                                    # working copy of current iterate
    keys = sorted(x.keys())                               # variable names in fixed order
    n = len(exprs)                                        # system size
    steps = []                                            # iteration log

    for it in range(1, max_iter + 1):                     # iterate up to max_iter times
        F = safe_eval_system(exprs, x)                    # evaluate F(x) — should approach zero
        J = _numerical_jacobian(exprs, x)                 # compute Jacobian at current x numerically
        neg_F = [-fi for fi in F]                         # right-hand side of J·Δx = -F
        try:
            delta, _, _ = gaussian_elimination(J, neg_F)  # solve for the Newton step Δx
        except ValueError:
            raise ValueError("Jacobian is singular — system may have no solution near this guess.")

        for i, key in enumerate(keys):                    # apply the Newton step to each variable
            x[key] += delta[i]                            # x_new = x_old + Δx_i

        err = max(abs(d) for d in delta)                  # convergence criterion: max correction across all variables
        step_row = {"iter": it, "error": err}             # build log row
        for key in keys:                                  # record current value of each variable
            step_row[key] = x[key]
        steps.append(step_row)                            # append to iteration log

        if err < tol:                                     # converged: all corrections are smaller than tolerance
            break

    return x, steps                                       # return solution dict and iteration history

def nonlinear_jacobi(exprs, x0_dict, tol=1e-6, max_iter=100):
    """
    Jacobi Iterative method for non-linear systems.
    Each equation f_i = 0 must be rewritten as x_i = g_i(x1,x2,...).
    The user supplies the g_i expressions (the isolation functions).
    All variables from the PREVIOUS iteration are used simultaneously
    to compute the NEXT iteration — this is the Jacobi (not Gauss-Seidel) rule.
    exprs  : list of g_i expression strings (x_i = g_i(...))
    x0_dict: initial guess dict
    Returns (solution_dict, steps_list).
    """
    x = dict(x0_dict)                                    # working copy of current iterate
    keys = sorted(x.keys())                               # ['x1','x2',...] in fixed order
    steps = []                                            # iteration log

    for it in range(1, max_iter + 1):                     # iterate up to max_iter times
        new_vals = safe_eval_system(exprs, x)             # evaluate ALL g_i using ONLY old x values (Jacobi rule)
        x_new = {keys[i]: new_vals[i] for i in range(len(keys))}  # build new iterate dict from g evaluations

        err = max(abs(x_new[k] - x[k]) for k in keys)   # max change across all variables
        step_row = {"iter": it, "error": err}            # log row
        for key in keys:                                  # record each new variable value
            step_row[key] = x_new[key]
        steps.append(step_row)                           # append log row

        x = x_new                                        # advance: replace old iterate with new one
        if err < tol:                                     # converged: no variable changed by more than tol
            break

    return x, steps                                       # return solution dict and iteration history


# ── Linear Systems ────────────────────────────────────────────

def gaussian_elimination(A, b):
    """
    Solves A·x = b using Gaussian Elimination with FULL partial pivoting.

    Before elimination begins, the function checks that each diagonal
    element A[col][col] is the largest (in absolute value) among all
    rows below it in that column.  If a larger element exists in a
    lower row, that row is swapped UP to become the pivot row.  This
    guarantees numerical stability and is logged in swap_log so the
    UI can show the user exactly which rows were exchanged and why.

    Steps returned: list of augmented-matrix snapshots after each
    elimination pass, plus the swap_log list of row-exchange messages.
    """

    # ── 1. Safety copies so we never mutate the caller's lists ──
    A = [row[:] for row in A]   # deep-copy every row of A into a new list
    b = b[:]                    # shallow copy of b (contains floats, so safe)
    n = len(b)                  # number of equations (= number of unknowns)
    steps    = []               # will store matrix snapshots after each pass
    swap_log = []               # will store human-readable row-swap messages

    # ── 2. Forward Elimination with Partial Pivoting ─────────────
    for col in range(n):
        # col is the current pivot column (0 → x1, 1 → x2, 2 → x3, …)

        # 2a. Find the row index (among rows col..n-1) that has the
        #     LARGEST absolute value in the current column.
        #     This is the "partial pivot" search.
        pivot_row = col                          # start assuming the pivot is already in place
        for r in range(col + 1, n):             # scan every row below the current diagonal
            if abs(A[r][col]) > abs(A[pivot_row][col]):  # found a bigger absolute value?
                pivot_row = r                    # remember this row as the new pivot candidate

        # 2b. If the best pivot is NOT already on the diagonal, swap rows.
        #     This ensures A[col][col] (the pivot element) is the largest
        #     in its column, which is what the user's requirement asks for:
        #     x1 coefficient must dominate column 0,
        #     x2 coefficient must dominate column 1, etc.
        if pivot_row != col:
            # swap the two rows in A
            A[col], A[pivot_row] = A[pivot_row], A[col]
            # swap the corresponding right-hand-side entries
            b[col], b[pivot_row] = b[pivot_row], b[col]
            # record the swap so the UI output can show it clearly
            swap_log.append(
                f"  ↕  Row {col+1} ↔ Row {pivot_row+1}  "
                f"(pivot |A[{pivot_row+1}][{col+1}]| = "
                f"{abs(A[col][col]):.6f} was larger — row moved up)"
            )
        else:
            # no swap needed; diagonal element was already the largest
            swap_log.append(
                f"  ✔  Col {col+1}: diagonal element "
                f"|A[{col+1}][{col+1}]| = {abs(A[col][col]):.6f} "
                f"is already the largest — no swap needed"
            )

        # 2c. Singular-matrix guard: if the best pivot is effectively
        #     zero, the system has no unique solution.
        if abs(A[col][col]) < 1e-12:
            raise ValueError(
                f"Matrix is singular at column {col+1} "
                f"(pivot ≈ 0 after pivoting). "
                f"The system has no unique solution."
            )

        # 2d. Eliminate all entries BELOW the pivot in this column.
        for row in range(col + 1, n):           # for every row below the pivot row
            if abs(A[row][col]) < 1e-15:        # already zero? skip to save work
                continue
            factor = A[row][col] / A[col][col]  # multiplier = element / pivot
            for j in range(col, n):             # subtract factor × pivot row from current row
                A[row][j] -= factor * A[col][j] # zero out column 'col' in this row
            b[row] -= factor * b[col]           # apply same operation to right-hand side

        # 2e. Save a snapshot of the matrix after this elimination pass
        steps.append([r[:] for r in A])         # deep-copy current state of A

    # ── 3. Back Substitution ─────────────────────────────────────
    # After forward elimination, A is upper-triangular.
    # We now solve for each unknown from bottom to top.
    x = [0.0] * n                               # initialise solution vector with zeros
    for i in range(n - 1, -1, -1):             # iterate from last row (n-1) up to row 0
        x[i] = b[i]                             # start with the right-hand-side value
        for j in range(i + 1, n):              # subtract contributions of already-known variables
            x[i] -= A[i][j] * x[j]             # A[i][j] * x[j] is already solved
        x[i] /= A[i][i]                         # divide by the diagonal to isolate x[i]

    # ── 4. Return solution vector, elimination snapshots, swap log ─
    return x, steps, swap_log                   # caller unpacks all three


# ─────────────────────────────────────────────────────────────
#  MAIN APPLICATION
# ─────────────────────────────────────────────────────────────

class NumericalCalculator(tk.Tk):
    """Main application window — subclasses tk.Tk so it IS the root window."""

    # Methods that show the graph panel — all others hide it entirely
    _GRAPH_METHODS = {
        "Bisection", "Newton-Raphson", "Secant", "False Position",
        "Halley's", "Lagrange", "Newton Divided Diff",
        "Trapezoidal", "Simpson's 1/3", "Romberg", "Gauss-Legendre",
        "NL Newton-Raphson", "NL Jacobi",
    }

    def __init__(self):
        super().__init__()                                   # initialise the root Tk window
        self.title("Numerical Analysis Calculator — MAT315") # window title bar text
        # ── Full-screen / maximised on every platform ──────────
        try:
            self.state("zoomed")                             # Windows / some Linux WMs: maximise the window
        except tk.TclError:
            try:
                self.attributes("-zoomed", True)            # Linux (GTK): alternative maximise attribute
            except tk.TclError:
                self.attributes("-fullscreen", True)        # macOS fallback: true full-screen mode
        self.minsize(1100, 700)                              # prevent the window shrinking below a usable size
        self.configure(bg=BG)                               # fill root background with the dark theme colour
        self.current_method = None                          # tracks which method is currently selected
        self._nl_last       = None                          # stores last NL system run result for the Plot button
        self._build_ui()                                    # construct all widgets; must be called after attributes are set

    # ── Layout builder ─────────────────────────────────────────

    def _build_ui(self):
        """Build the entire widget tree: header, sidebar, input area, graph panel, output log."""

        # ── Header bar (top strip, fixed height 60 px) ─────────
        hdr = tk.Frame(self, bg=PANEL, height=60)           # dark panel header frame
        hdr.pack(fill="x")                                  # stretch full window width
        hdr.pack_propagate(False)                           # lock height to 60 px; children cannot expand it
        tk.Label(                                           # app title label on the left
            hdr, text="◈  NUMERICAL ANALYSIS CALCULATOR",
            font=FONT_TITLE, bg=PANEL, fg=ACCENT1
        ).pack(side="left", padx=20, pady=12)              # left-aligned with padding
        tk.Label(                                           # subtitle on the right
            hdr, text="MAT315  •  Pure Python  •  zero dependencies",
            font=FONT_SMALL, bg=PANEL, fg=TEXT_SEC
        ).pack(side="right", padx=20)                      # right-aligned

        tk.Frame(self, bg=ACCENT1, height=2).pack(fill="x") # 2 px blue accent divider line under header

        # ── Body (everything below the header) ─────────────────
        body = tk.Frame(self, bg=BG)                        # main content frame
        body.pack(fill="both", expand=True)                 # fills all remaining vertical space

        # ── Sidebar (left panel, fixed 220 px wide) ────────────
        sidebar = tk.Frame(body, bg=PANEL, width=220)       # slightly wider for better label fit
        sidebar.pack(side="left", fill="y")                 # stick to the left edge, stretch full height
        sidebar.pack_propagate(False)                       # lock width to 220 px
        self._build_sidebar(sidebar)                        # populate sidebar with method buttons

        # ── Right content panel ─────────────────────────────────
        right = tk.Frame(body, bg=BG)                       # holds input area + graph + output log
        right.pack(side="left", fill="both", expand=True)   # takes all remaining space to the right of sidebar

        # configure grid so rows expand correctly when window is resized
        right.rowconfigure(0, weight=0)                     # row 0 = input area — fixed height
        right.rowconfigure(1, weight=2)                     # row 1 = graph panel — gets 2 parts of spare space
        right.rowconfigure(2, weight=3)                     # row 2 = output log  — gets 3 parts of spare space
        right.columnconfigure(0, weight=1)                  # single column stretches full width

        # ── Input area (top of right panel) ─────────────────────
        self.input_frame = tk.Frame(right, bg=PANEL)        # dark panel for method-specific widgets
        self.input_frame.grid(                              # use grid so row weights apply
            row=0, column=0, sticky="ew", padx=10, pady=(10, 5))

        # ── Graph panel (middle of right panel) ─────────────────
        self.graph_outer = tk.Frame(right, bg=PANEL)        # container for the plot label + canvas
        self.graph_outer.grid(                              # placed in row 1 of the right grid
            row=1, column=0, sticky="nsew", padx=10, pady=(0, 5))
        tk.Label(                                           # small heading above the canvas
            self.graph_outer, text="[ FUNCTION PLOT ]",
            font=FONT_HEAD, bg=PANEL, fg=ACCENT1
        ).pack(anchor="w", padx=12, pady=(6, 2))           # left-aligned heading
        self.plot = CanvasPlot(self.graph_outer, bg=PANEL)  # the custom tkinter plotter (replaces matplotlib)
        self.plot.pack(fill="both", expand=True,            # fills all space inside graph_outer
                       padx=10, pady=(0, 8))

        # ── Output / Iteration Log (bottom of right panel) ──────
        out_frame = tk.Frame(right, bg=PANEL)               # dark panel for the scrollable text output
        out_frame.grid(                                     # placed in row 2 of the right grid
            row=2, column=0, sticky="nsew", padx=10, pady=(0, 10))
        out_frame.rowconfigure(1, weight=1)                 # let the text widget row expand
        out_frame.columnconfigure(0, weight=1)              # let it expand horizontally too
        tk.Label(                                           # heading above the log
            out_frame, text="[ ITERATION LOG ]",
            font=FONT_HEAD, bg=PANEL, fg=ACCENT1
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(8, 2))
        self.output = scrolledtext.ScrolledText(            # scrollable text area for iteration tables
            out_frame, font=FONT_MONO, bg=INPUT_BG, fg=TEXT_PRI,
            insertbackground=ACCENT1, bd=0, relief="flat",
            state="disabled", height=14)                    # start disabled so users cannot type in it
        self.output.grid(                                   # fills the log frame
            row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))

        self._select_method("Bisection")                    # load the Bisection method UI as the default

    def _build_sidebar(self, parent):
        """Populate the left sidebar with a scrollable list of categorised method buttons."""
        # ── scrollable canvas trick ────────────────────────────────
        # tk has no ScrolledFrame, so we put a Canvas inside the sidebar
        # and bind the mouse-wheel to scroll it.
        canvas = tk.Canvas(parent, bg=PANEL,                 # canvas acts as the scroll viewport
                           highlightthickness=0,             # no focus border
                           bd=0)                             # no canvas border
        scrollbar = tk.Scrollbar(parent, orient="vertical",  # vertical scrollbar on the right of the sidebar
                                 command=canvas.yview)       # scrollbar controls the canvas view
        canvas.configure(yscrollcommand=scrollbar.set)       # canvas tells scrollbar where it is
        scrollbar.pack(side="right", fill="y")               # scrollbar on the far right of sidebar
        canvas.pack(side="left", fill="both", expand=True)   # canvas fills the rest of the sidebar

        inner = tk.Frame(canvas, bg=PANEL)                   # inner frame that holds all buttons (can be taller than viewport)
        win_id = canvas.create_window((0, 0),                # embed the inner frame at the top-left of the canvas
                                      window=inner,
                                      anchor="nw")           # anchor=nw so it starts at top-left

        def _on_frame_configure(event):
            """Update canvas scroll region whenever inner frame changes size."""
            canvas.configure(scrollregion=canvas.bbox("all"))  # bbox("all") = bounding box of all canvas items = full inner frame size

        def _on_canvas_configure(event):
            """Keep inner frame width equal to canvas width."""
            canvas.itemconfig(win_id, width=event.width)    # stretch inner frame to fill sidebar width

        def _on_mousewheel(event):
            """Scroll the sidebar canvas with the mouse wheel."""
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")  # delta/120 = scroll direction & speed on Windows/macOS

        inner.bind("<Configure>", _on_frame_configure)       # recalculate scroll region when inner frame size changes
        canvas.bind("<Configure>", _on_canvas_configure)     # resize inner frame when sidebar is resized
        canvas.bind_all("<MouseWheel>", _on_mousewheel)      # bind mouse-wheel globally so hovering anywhere scrolls sidebar

        # ── sidebar heading ────────────────────────────────────
        tk.Label(inner, text="METHODS", font=FONT_HEAD,      # top heading label
                 bg=PANEL, fg=TEXT_SEC
                 ).pack(pady=(16, 6), padx=10, anchor="w")

        categories = {                                        # ordered mapping: category → list of method names
            "Root Finding":       ["Bisection", "Fixed Point", "Newton-Raphson",
                                   "Secant", "False Position", "Halley's", "Aitken's Δ²"],
            "Interpolation":      ["Lagrange", "Newton Divided Diff"],
            "Integration":        ["Trapezoidal", "Simpson's 1/3", "Romberg",
                                   "Gauss-Legendre", "Double Integral"],
            "Differentiation":    ["Numerical Deriv.", "Partial Deriv."],
            "Linear Systems":     ["Gaussian Elimination"],
            "Non-Linear Systems": ["NL Newton-Raphson", "NL Jacobi"],
        }

        self.btn_refs = {}                                    # method_name → Button widget, used by _highlight_btn

        for cat, methods in categories.items():              # iterate each category section
            tk.Label(inner, text=cat.upper(),                # category heading in UPPERCASE orange
                     font=("Courier New", 8, "bold"),
                     bg=PANEL, fg=ACCENT3
                     ).pack(anchor="w", padx=14, pady=(10, 2))  # left-aligned with top spacing

            for m in methods:                                # one button per method
                btn = tk.Button(
                    inner, text=f"  {m}",                   # two-space indent makes buttons feel nested
                    font=FONT_SMALL,
                    bg=PANEL, fg=TEXT_PRI,
                    bd=0, relief="flat",                     # borderless flat button matches dark theme
                    activebackground=HOVER,                  # lighter shade on mouse-press
                    activeforeground=ACCENT1,
                    anchor="w",                              # left-align text inside button
                    cursor="hand2",                          # pointer cursor shows it's clickable
                    command=lambda mm=m: self._select_method(mm))  # mm=m default captures current loop value
                btn.pack(fill="x", padx=6, pady=1, ipady=5) # full-width, tall enough to be easy to click
                self.btn_refs[m] = btn                       # store so _highlight_btn can style it

    # ── Input widget helpers ───────────────────────────────────

    def _clear_input(self):
        """Destroy all child widgets in input_frame and reset the entries dict."""
        for w in self.input_frame.winfo_children():             # iterate every widget currently in the input area
            w.destroy()                                         # destroy it — removes it from the window and frees memory
        self.entries = {}                                       # reset the entries dict so stale keys cannot be read

    def _label(self, p, text, col, row):
        """Place a styled descriptive Label at (col, row) in grid container p."""
        tk.Label(p, text=text, font=FONT_BODY, bg=PANEL,       # muted secondary-text colour for labels
                 fg=TEXT_SEC, anchor="w"
                 ).grid(row=row, column=col, sticky="w",        # left-aligned in its grid cell
                        padx=(12,4), pady=4)

    def _entry(self, p, key, default, col, row, width=22):
        """Create a styled Entry widget, pre-fill it, store it in self.entries[key]."""
        e = tk.Entry(p, font=FONT_MONO, bg=INPUT_BG,           # dark input background matches the canvas
                     fg=TEXT_PRI, insertbackground=ACCENT1,     # cursor bar is the blue accent colour
                     bd=1, relief="flat",                       # minimal border
                     highlightthickness=1,                      # thin focus ring
                     highlightbackground=BORDER,                # unfocused ring = dark border colour
                     highlightcolor=ACCENT1,                    # focused ring = blue accent colour
                     width=width)
        e.insert(0, default)                                    # pre-fill the Entry with the default value string
        e.grid(row=row, column=col, sticky="ew", padx=4, pady=4) # stretch horizontally in its cell
        self.entries[key] = e                                   # register so run handlers can read via self.entries[key].get()
        return e                                                # return the widget in case the caller needs it

    def _run_btn(self, p, cmd, row, col=0, colspan=2):
        """Place the blue CALCULATE button at (col, row) spanning colspan columns."""
        tk.Button(p, text="▶  CALCULATE", font=FONT_HEAD,
                  bg=ACCENT1, fg=BG,                            # blue background, dark text for contrast
                  bd=0, relief="flat",
                  activebackground=ACCENT2,                     # turns green when held
                  activeforeground=BG,
                  cursor="hand2", command=cmd,
                  padx=20, pady=8
                  ).grid(row=row, column=col, columnspan=colspan,
                         padx=12, pady=12, sticky="w")

    def _plot_btn(self, p, cmd, row, col=2):
        """Place the PLOT button at (col, row) — only called for plottable methods."""
        tk.Button(p, text="📈  PLOT", font=FONT_HEAD,
                  bg="#21262D", fg=ACCENT1,                     # dark background with blue text
                  bd=0, relief="flat",
                  activebackground=HOVER,
                  activeforeground=ACCENT2,
                  cursor="hand2", command=cmd,
                  padx=16, pady=8
                  ).grid(row=row, column=col, padx=4, pady=12, sticky="w")

    def _highlight_btn(self, method):
        """Highlight the active sidebar button and reset all others."""
        for name, btn in self.btn_refs.items():                 # iterate every sidebar button
            if name == method:                                   # this is the newly selected method
                btn.configure(bg="#1C3A5E", fg=ACCENT1)         # dark blue background + bright blue text = active
            else:
                btn.configure(bg=PANEL, fg=TEXT_PRI)            # reset to default panel colour and muted text

    # ── Graph panel visibility ─────────────────────────────────

    def _show_graph(self):
        """Make the graph panel visible by placing it back into the grid."""
        self.graph_outer.grid(                                  # re-insert graph_outer into row 1 of the right grid
            row=1, column=0, sticky="nsew", padx=10, pady=(0, 5))

    def _hide_graph(self):
        """Completely hide the graph panel — gives the output log more vertical space."""
        self.plot.stop_animation()                              # cancel any running animation before hiding
        self.plot.clear()                                       # wipe canvas content so old plot doesn't reappear
        self.graph_outer.grid_remove()                          # remove from grid layout (widget still exists, just invisible)

    # ── Method Selector ───────────────────────────────────────

    def _select_method(self, method):
        """Switch to a new method: highlight its button, rebuild inputs, show/hide graph."""
        self.current_method = method                            # remember which method is active
        self._highlight_btn(method)                             # update sidebar button colours
        self._clear_input()                                     # destroy old input widgets
        p = self.input_frame                                    # shorthand for the input container

        # method heading label at the top of the input area
        tk.Label(p, text=f"  {method.upper()}", font=FONT_HEAD,
                 bg=PANEL, fg=ACCENT1
                 ).grid(row=0, column=0, columnspan=4,
                        sticky="w", padx=12, pady=(10,4))

        # show or hide the graph panel based on whether this method has a meaningful plot
        if method in self._GRAPH_METHODS:
            self._show_graph()                                  # graph panel visible for plottable methods
        else:
            self._hide_graph()                                  # graph panel hidden — output log expands to fill space

        # dispatch to the correct setup function for this method
        {
            "Bisection":            self._setup_bisection,
            "Fixed Point":          self._setup_fixed_point,
            "Newton-Raphson":       self._setup_newton,
            "Secant":               self._setup_secant,
            "False Position":       self._setup_false_position,
            "Halley's":             self._setup_halley,
            "Aitken's Δ²":         self._setup_aitken,
            "Lagrange":             self._setup_lagrange,
            "Newton Divided Diff":  self._setup_newton_dd,
            "Trapezoidal":          self._setup_trapz,
            "Simpson's 1/3":        self._setup_simpsons,
            "Romberg":              self._setup_romberg,
            "Gauss-Legendre":       self._setup_gauss,
            "Numerical Deriv.":     self._setup_diff,
            "Partial Deriv.":       self._setup_partial_deriv,
            "Double Integral":      self._setup_double_integral,
            "Gaussian Elimination": self._setup_gauss_elim,
            "NL Newton-Raphson":    self._setup_nl_newton,
            "NL Jacobi":            self._setup_nl_jacobi,
        }.get(method, lambda: None)()                          # call the setup function; do nothing for unknown keys

    # ─────── Root Finding UIs ─────────────────────────────────

    def _setup_bisection(self):
        p = self.input_frame
        self._label(p,"f(x) =",0,1); self._entry(p,"f","x**3 - x - 2",1,1,28)
        self._label(p,"a =",2,1);    self._entry(p,"a","1",3,1,8)
        self._label(p,"b =",0,2);    self._entry(p,"b","2",1,2,8)
        self._label(p,"Tolerance =",2,2); self._entry(p,"tol","1e-6",3,2,8)
        self._label(p,"Max iter =",0,3);  self._entry(p,"max_iter","50",1,3,8)
        self._run_btn(p, self._run_bisection, 4)
        self._plot_btn(p, self._plot_function, 4)

    def _run_bisection(self):
        try:
            f=self.entries["f"].get(); a=float(self.entries["a"].get())
            b=float(self.entries["b"].get()); tol=float(self.entries["tol"].get())
            mi=int(self.entries["max_iter"].get())
            root,steps = method_bisection(f,a,b,tol,mi)
            self._show_steps(steps, f"ROOT ≈ {root:.10f}", ["iter","a","b","c","f(c)","error"])
            self._plot_root(f,a,b,root,steps)   # animated with iteration brackets
        except Exception as ex: messagebox.showerror("Error",str(ex))

    def _setup_fixed_point(self):
        p = self.input_frame
        self._label(p,"g(x) =",0,1); self._entry(p,"g","(x + 2/x)/2",1,1,28)
        self._label(p,"x₀ =",2,1);   self._entry(p,"x0","2",3,1,8)
        self._label(p,"Tolerance =",0,2); self._entry(p,"tol","1e-6",1,2,8)
        self._label(p,"Max iter =",2,2);  self._entry(p,"max_iter","50",3,2,8)
        self._run_btn(p, self._run_fixed_point, 3)

    def _run_fixed_point(self):
        try:
            g  = self.entries["g"].get()                         # read the iteration function g(x) string
            x0 = float(self.entries["x0"].get())                 # read the starting guess
            tol = float(self.entries["tol"].get())               # read the convergence tolerance
            mi  = int(self.entries["max_iter"].get())            # read max iterations
            root, steps = method_fixed_point(g, x0, tol, mi)    # run fixed-point iteration
            self._show_steps(steps, f"FIXED POINT ≈ {root:.10f}",
                             ["iter","x_n","x_n+1","error"])     # display iteration table in log
        except Exception as ex: messagebox.showerror("Error", str(ex))  # show error popup on failure

    def _setup_newton(self):
        p = self.input_frame                                     # shorthand for the input container
        self._label(p,"f(x) =",0,1); self._entry(p,"f","x**3 - x - 2",1,1,28)  # function label + entry
        self._label(p,"x₀ =",2,1);   self._entry(p,"x0","2",3,1,8)              # initial guess
        self._label(p,"Tolerance =",0,2); self._entry(p,"tol","1e-6",1,2,8)     # convergence tolerance
        self._label(p,"Max iter =",2,2);  self._entry(p,"max_iter","50",3,2,8)  # iteration limit
        self._run_btn(p, self._run_newton, 3)                    # CALCULATE button
        self._plot_btn(p, self._plot_function, 3)                # PLOT button — animated curve sweep

    def _run_newton(self):
        try:
            f  = self.entries["f"].get()                         # read function string
            x0 = float(self.entries["x0"].get())                 # read initial guess
            tol = float(self.entries["tol"].get())               # read tolerance
            mi  = int(self.entries["max_iter"].get())            # read max iterations
            root, steps = method_newton_raphson(f, x0, tol, mi) # run Newton-Raphson
            self._show_steps(steps, f"ROOT ≈ {root:.10f}",
                             ["iter","x_n","f(x_n)","f'(x_n)","x_n+1","error"])  # display table
            self._plot_root(f, x0-2, x0+2, root, steps)         # animated plot: sweep + iterate lines + root pulse
        except Exception as ex: messagebox.showerror("Error", str(ex))

    def _setup_secant(self):
        p = self.input_frame                                     # shorthand for the input container
        self._label(p,"f(x) =",0,1); self._entry(p,"f","x**3 - x - 2",1,1,28)  # function label + entry
        self._label(p,"x₀ =",2,1);   self._entry(p,"x0","1",3,1,8)             # first starting point
        self._label(p,"x₁ =",0,2);   self._entry(p,"x1","2",1,2,8)             # second starting point
        self._label(p,"Tolerance =",2,2); self._entry(p,"tol","1e-6",3,2,8)    # convergence tolerance
        self._run_btn(p, self._run_secant, 3)                    # CALCULATE button
        self._plot_btn(p, self._plot_function, 3)                # PLOT button

    def _run_secant(self):
        try:
            f  = self.entries["f"].get()                         # read function string
            x0 = float(self.entries["x0"].get())                 # read first starting point
            x1 = float(self.entries["x1"].get())                 # read second starting point
            tol = float(self.entries["tol"].get())               # read tolerance
            root, steps = method_secant(f, x0, x1, tol)         # run Secant method
            self._show_steps(steps, f"ROOT ≈ {root:.10f}",
                             ["iter","x_n","x_n+1","x_n+2","error"])  # display iteration table
            self._plot_root(f, x0-1, x1+1, root, steps)         # animated plot with Secant iterates
        except Exception as ex: messagebox.showerror("Error", str(ex))

    def _setup_false_position(self):
        p = self.input_frame                                     # shorthand for the input container
        self._label(p,"f(x) =",0,1); self._entry(p,"f","x**3 - x - 2",1,1,28)  # function label + entry
        self._label(p,"a =",2,1);    self._entry(p,"a","1",3,1,8)               # left bracket endpoint
        self._label(p,"b =",0,2);    self._entry(p,"b","2",1,2,8)               # right bracket endpoint
        self._label(p,"Tolerance =",2,2); self._entry(p,"tol","1e-6",3,2,8)    # convergence tolerance
        self._run_btn(p, self._run_false_pos, 3)                 # CALCULATE button
        self._plot_btn(p, self._plot_function, 3)                # PLOT button

    def _run_false_pos(self):
        try:
            f   = self.entries["f"].get()                        # read function string
            a   = float(self.entries["a"].get())                 # read left bracket
            b   = float(self.entries["b"].get())                 # read right bracket
            tol = float(self.entries["tol"].get())               # read tolerance
            root, steps = method_false_position(f, a, b, tol)   # run False Position / Regula Falsi
            self._show_steps(steps, f"ROOT ≈ {root:.10f}",
                             ["iter","a","b","c","f(c)","error"])  # display table
            self._plot_root(f, a, b, root, steps)                # animated plot with bracket shrinking frames
        except Exception as ex: messagebox.showerror("Error", str(ex))

    def _setup_halley(self):
        p = self.input_frame                                     # shorthand for the input container
        self._label(p,"f(x) =",0,1); self._entry(p,"f","x**3 - x - 2",1,1,28)  # function label + entry
        self._label(p,"x₀ =",2,1);   self._entry(p,"x0","2",3,1,8)             # initial guess
        self._label(p,"Tolerance =",0,2); self._entry(p,"tol","1e-6",1,2,8)    # convergence tolerance
        self._run_btn(p, self._run_halley, 3)                    # CALCULATE button
        self._plot_btn(p, self._plot_function, 3)                # PLOT button

    def _run_halley(self):
        try:
            f   = self.entries["f"].get()                        # read function string
            x0  = float(self.entries["x0"].get())               # read initial guess
            tol = float(self.entries["tol"].get())              # read tolerance
            root, steps = method_halley(f, x0, tol)             # run Halley's method (cubic convergence)
            self._show_steps(steps, f"ROOT ≈ {root:.10f}",
                             ["iter","x_n","f(x_n)","x_n+1","error"])  # display iteration table
            self._plot_root(f, x0-2, x0+2, root, steps)         # animated plot with Halley iterates
        except Exception as ex: messagebox.showerror("Error", str(ex))

    def _setup_aitken(self):
        p = self.input_frame                                     # shorthand for the input container
        self._label(p,"g(x) =",0,1); self._entry(p,"g","sin(x) + 0.5",1,1,28)  # iteration function label + entry
        self._label(p,"x₀ =",2,1);   self._entry(p,"x0","2",3,1,8)             # initial guess
        self._label(p,"Tolerance =",0,2); self._entry(p,"tol","1e-6",1,2,8)    # convergence tolerance
        self._run_btn(p, self._run_aitken, 3)                    # CALCULATE button (no Plot — no graph for Aitken's)

    def _run_aitken(self):
        try:
            g   = self.entries["g"].get()                        # read iteration function g(x) string
            x0  = float(self.entries["x0"].get())               # read initial guess
            tol = float(self.entries["tol"].get())              # read tolerance
            root, steps = method_aitken(g, x0, tol)             # run Aitken's Δ² acceleration
            self._show_steps(steps, f"FIXED PT (Aitken) ≈ {root:.10f}",
                             ["iter","x_n","x_n+1","x_acc","error"])  # x_acc = the accelerated estimate
        except Exception as ex: messagebox.showerror("Error", str(ex))

    # ─────── Interpolation UIs ────────────────────────────────

    def _setup_lagrange(self):
        p = self.input_frame                                     # shorthand for the input container
        self._label(p,"x values (comma-sep):",0,1)              # label prompting the user to enter x data
        self._entry(p,"xs","1, 1.8, 3.2",1,1,28)               # entry for x data nodes, default example
        self._label(p,"y values (comma-sep):",0,2)              # label prompting the user to enter y data
        self._entry(p,"ys","1.41, 2.06, 3.15",1,2,28)          # entry for y values at the x nodes
        self._label(p,"Evaluate at x =",0,3)                    # label for the evaluation point
        self._entry(p,"x_eval","2.5",1,3,12)                    # entry for the x value to interpolate at
        self._run_btn(p, self._run_lagrange, 4)                  # CALCULATE button
        self._plot_btn(p, self._plot_interp, 4)                  # PLOT button — animated interpolation graph

    def _run_lagrange(self):
        try:
            xs = [float(v.strip()) for v in self.entries["xs"].get().split(",")]   # parse comma-separated x values
            ys = [float(v.strip()) for v in self.entries["ys"].get().split(",")]   # parse comma-separated y values
            xe = float(self.entries["x_eval"].get())                               # parse evaluation point
            result, basis = lagrange_interpolation(xs, ys, xe)                     # compute Lagrange polynomial at xe
            lines = [f"Lagrange Interpolation at x = {xe}\n",                     # output section heading
                     f"{'i':<4} {'x_i':<12} {'y_i':<12} {'L_i(x)':<16}",        # column headers
                     "-"*48]                                                       # separator line
            for i,(xi,yi,li) in enumerate(zip(xs,ys,basis)):                      # one row per data node
                lines.append(f"{i:<4} {xi:<12.4f} {yi:<12.4f} {li:<16.8f}")     # node index, xi, yi, basis value
            lines += ["─"*48, f"\n  P({xe}) = {result:.10f}"]                    # final interpolated value
            self._write_output("\n".join(lines), f"P({xe}) ≈ {result:.6f}")       # display in log
            self._plot_interp()                                                    # trigger animated interpolation graph
        except Exception as ex: messagebox.showerror("Error", str(ex))

    def _setup_newton_dd(self):
        p = self.input_frame
        self._label(p,"x values (comma-sep):",0,1)          # label for x data input
        self._entry(p,"xs","1, 2, 4, 5",1,1,28)             # x data points, comma-separated
        self._label(p,"y values (comma-sep):",0,2)          # label for y data input
        self._entry(p,"ys","3, 7, 21, 33",1,2,28)           # y data points, comma-separated
        self._label(p,"Evaluate at x =",0,3)                # label for evaluation point
        self._entry(p,"x_eval","3",1,3,12)                  # x value to evaluate the polynomial at
        self._run_btn(p, self._run_newton_dd, 4)             # CALCULATE button
        self._plot_btn(p, self._plot_interp, 4)             # PLOT button — animated interpolation graph

    def _run_newton_dd(self):
        try:
            xs=[float(v.strip()) for v in self.entries["xs"].get().split(",")]   # parse x data from comma-separated string
            ys=[float(v.strip()) for v in self.entries["ys"].get().split(",")]   # parse y data from comma-separated string
            xe=float(self.entries["x_eval"].get())                               # evaluation point
            coeffs,table = newton_divided_differences(xs,ys)                     # build divided-difference table and extract coefficients
            result = newton_dd_eval(xs,coeffs,xe)                               # evaluate Newton polynomial at xe
            lines=["Newton Divided Differences\n",                               # output header
                   f"{'x_i':<10} "+"  ".join([f"Order {k}" for k in range(len(xs))]),  # column headers: Order 0, Order 1, …
                   "-"*60]                                                       # separator line
            for i,row in enumerate(table):                                       # print each row of the divided-difference table
                lines.append(f"{xs[i]:<10.4f} "+"  ".join([f"{v:<14.6f}" for v in row]))  # xi value + row of divided differences
            lines+=["","\nCoefficients:"]+[f"  f[x0..x{k}] = {c:.8f}"          # list the Newton polynomial coefficients
                                            for k,c in enumerate(coeffs)]
            lines.append(f"\n  N({xe}) = {result:.10f}")                        # final interpolated value
            self._write_output("\n".join(lines), f"N({xe}) ≈ {result:.6f}")     # display in output log
            self._plot_interp()                                                  # trigger animated interpolation plot
        except Exception as ex: messagebox.showerror("Error",str(ex))

    def _plot_interp(self):
        """Animated interpolation plot: sweeps the polynomial curve, then drops data points one by one."""
        try:
            self.plot.stop_animation()                                           # cancel any existing animation before starting new one
            xs   = [float(v.strip()) for v in self.entries["xs"].get().split(",")]   # parse x data
            ys_d = [float(v.strip()) for v in self.entries["ys"].get().split(",")]   # parse y data
            xe   = float(self.entries["x_eval"].get())                               # evaluation point

            x_fine  = _linspace(min(xs)-0.5, max(xs)+0.5, 300)                 # 300 fine x points for a smooth curve
            y_fine  = [lagrange_interpolation(xs, ys_d, xv)[0] for xv in x_fine]  # evaluate polynomial at each fine point
            y_at_x  = lagrange_interpolation(xs, ys_d, xe)[0]                  # polynomial value at the user's evaluation point

            title   = "Lagrange / Newton Interpolation"                         # plot title string
            frames  = []                                                         # list of frame-setup callables for animation

            # ── Phase 1: sweep the polynomial curve (20 frames) ───────────────
            for k in range(1, 21):                                              # 20 progressive curve-reveal frames
                end = max(2, int(len(x_fine) * k / 20))                        # end index into x_fine for this frame
                def make_curve(e=end):                                          # closure captures end index
                    def frame():
                        self.plot.clear(title)                                  # wipe canvas
                        self.plot.axhline(0)                                    # draw y=0 axis
                        self.plot.plot(x_fine[:e], y_fine[:e],                 # draw curve up to current end
                                       color=ACCENT1, label="Polynomial")
                    return frame
                frames.append(make_curve())                                     # add this frame to the animation list

            # ── Phase 2: drop data points one by one (one frame per point) ────
            for k in range(1, len(xs)+1):                                       # reveal data points progressively
                def make_pts(end=k):                                            # closure captures how many points to show
                    def frame():
                        self.plot.clear(title)                                  # wipe canvas each frame
                        self.plot.axhline(0)                                    # y=0 axis
                        self.plot.plot(x_fine, y_fine,                         # full polynomial curve
                                       color=ACCENT1, label="Polynomial")
                        self.plot.scatter(xs[:end], ys_d[:end],               # data points revealed so far
                                          color=ACCENT2, r=5, label="Data")
                    return frame
                frames.append(make_pts())                                       # add data-reveal frame

            # ── Phase 3: pulse the evaluation point ───────────────────────────
            for pulse in range(4):                                              # 4 pulse frames: large-small-large-small
                r = 7 if pulse % 2 == 0 else 4                                 # alternating radius for pulse effect
                def make_eval(rv=r):                                            # closure captures radius
                    def frame():
                        self.plot.clear(title)
                        self.plot.axhline(0)
                        self.plot.plot(x_fine, y_fine, color=ACCENT1, label="Polynomial")  # full curve
                        self.plot.scatter(xs, ys_d, color=ACCENT2, r=5, label="Data")      # all data points
                        self.plot.scatter([xe], [y_at_x], color=ACCENT3, r=rv,             # pulsing evaluation marker
                                          label=f"P({xe})≈{y_at_x:.4f}")
                    return frame
                frames.append(make_eval())                                      # add pulse frame

            # ── Phase 4: final static frame ───────────────────────────────────
            def final():
                self.plot.clear(title)
                self.plot.axhline(0)                                            # y=0 axis
                self.plot.plot(x_fine, y_fine, color=ACCENT1, label="Polynomial")  # full polynomial curve
                self.plot.scatter(xs, ys_d, color=ACCENT2, r=5, label="Data")      # all data points
                self.plot.scatter([xe], [y_at_x], color=ACCENT3, r=6,             # evaluation point, final size
                                  label=f"P({xe})≈{y_at_x:.4f}")
            frames.append(final)                                                # add final frame

            self.plot.animate(frames, interval=70)                              # run the animation at 70 ms per frame
        except Exception: pass                                                  # silently ignore errors (e.g. bad input not yet typed)

    # ─────── Integration UIs ──────────────────────────────────

    def _setup_trapz(self):
        p = self.input_frame                                     # shorthand for the input container
        self._label(p,"f(x) =",0,1); self._entry(p,"f","sin(x)",1,1,28)   # integrand function
        self._label(p,"a =",2,1);    self._entry(p,"a","0",3,1,8)         # lower integration limit
        self._label(p,"b =",0,2);    self._entry(p,"b","3.14159",1,2,8)   # upper integration limit
        self._label(p,"n =",2,2);    self._entry(p,"n","10",3,2,8)        # number of sub-intervals
        self._run_btn(p, self._run_trapz, 3)                     # CALCULATE button
        self._plot_btn(p, self._plot_integration, 3)             # PLOT button — animated area fill

    def _run_trapz(self):
        try:
            f = self.entries["f"].get()                          # read integrand function string
            a = float(self.entries["a"].get())                   # read lower limit
            b = float(self.entries["b"].get())                   # read upper limit
            n = int(self.entries["n"].get())                     # read number of sub-intervals
            result, steps = trapezoidal_rule(f, a, b, n)        # compute trapezoidal approximation
            self._show_integration_steps(steps, result, "Trapezoidal Rule")  # display sample table
            sample_xs = [s["x_i"] for s in steps]               # extract x sample positions for the plot
            self._plot_integration_animated(f, a, b, sample_xs) # animated fill — reveals area left to right
        except Exception as ex: messagebox.showerror("Error", str(ex))

    def _setup_simpsons(self):
        p = self.input_frame                                     # shorthand for the input container
        self._label(p,"f(x) =",0,1); self._entry(p,"f","sin(x)",1,1,28)   # integrand function
        self._label(p,"a =",2,1);    self._entry(p,"a","0",3,1,8)         # lower limit
        self._label(p,"b =",0,2);    self._entry(p,"b","3.14159",1,2,8)   # upper limit
        self._label(p,"n (even) =",2,2); self._entry(p,"n","10",3,2,8)   # n must be even (auto-corrected)
        self._run_btn(p, self._run_simpsons, 3)                  # CALCULATE button
        self._plot_btn(p, self._plot_integration, 3)             # PLOT button

    def _run_simpsons(self):
        try:
            f = self.entries["f"].get()                          # read integrand
            a = float(self.entries["a"].get())                   # read lower limit
            b = float(self.entries["b"].get())                   # read upper limit
            n = int(self.entries["n"].get())                     # read n (auto-corrected to even inside the function)
            result, steps = simpsons_rule(f, a, b, n)           # compute Simpson's 1/3 approximation
            self._show_integration_steps(steps, result, "Simpson's 1/3 Rule")  # display table
            sample_xs = [s["x_i"] for s in steps]               # collect sample x positions
            self._plot_integration_animated(f, a, b, sample_xs) # animated fill with sample node overlay
        except Exception as ex: messagebox.showerror("Error", str(ex))

    def _setup_romberg(self):
        p = self.input_frame                                     # shorthand for the input container
        self._label(p,"f(x) =",0,1); self._entry(p,"f","sin(x)",1,1,28)   # integrand function
        self._label(p,"a =",2,1);    self._entry(p,"a","0",3,1,8)         # lower limit
        self._label(p,"b =",0,2);    self._entry(p,"b","3.14159",1,2,8)   # upper limit
        self._label(p,"Order =",2,2); self._entry(p,"order","4",3,2,8)   # number of Romberg refinement levels
        self._run_btn(p, self._run_romberg, 3)                   # CALCULATE button
        self._plot_btn(p, self._plot_integration, 3)             # PLOT button

    def _run_romberg(self):
        try:
            f     = self.entries["f"].get()                      # read integrand
            a     = float(self.entries["a"].get())               # read lower limit
            b     = float(self.entries["b"].get())               # read upper limit
            order = int(self.entries["order"].get())             # read number of refinement levels
            result, R, _ = romberg_integration(f, a, b, order)  # build Romberg table and get best estimate
            lines = ["Romberg Integration Table\n",              # output heading
                     "     " + "  ".join([f"  J={j:<6}" for j in range(order)])]  # column headers J=0, J=1, ...
            for i in range(order):                               # one row per refinement level
                row_str = "  ".join([f"{R[i][j]:<10.6f}" if j <= i else f"{'---':<10}"
                                     for j in range(order)])     # show computed entries; '---' for not-yet-computed
                lines.append(f"I={i}  {row_str}")               # prepend row index label
            lines.append(f"\n  Result = {result:.10f}")         # best estimate (bottom-right of table)
            self._write_output("\n".join(lines), f"∫f dx ≈ {result:.8f}")  # display in log
            self._plot_integration_animated(f, a, b)            # animated fill (no sample nodes for Romberg)
        except Exception as ex: messagebox.showerror("Error", str(ex))

    def _setup_gauss(self):
        p = self.input_frame                                     # shorthand for the input container
        self._label(p,"f(x) =",0,1); self._entry(p,"f","sin(x)",1,1,28)   # integrand function
        self._label(p,"a =",2,1);    self._entry(p,"a","0",3,1,8)         # lower limit
        self._label(p,"b =",0,2);    self._entry(p,"b","3.14159",1,2,8)   # upper limit
        self._label(p,"n (nodes) =",2,2); self._entry(p,"n","5",3,2,8)  # number of Gauss-Legendre nodes
        self._run_btn(p, self._run_gauss, 3)                     # CALCULATE button
        self._plot_btn(p, self._plot_integration, 3)             # PLOT button

    def _run_gauss(self):
        try:
            f = self.entries["f"].get()                          # read integrand
            a = float(self.entries["a"].get())                   # read lower limit
            b = float(self.entries["b"].get())                   # read upper limit
            n = int(self.entries["n"].get())                     # read number of Gauss nodes
            result, nv = gauss_legendre(f, a, b, n)             # compute Gauss-Legendre quadrature
            lines = ["Gauss-Legendre Quadrature\n",              # output heading
                     f"{'i':<4} {'ξ_i':<12} {'t_i':<12} {'f(t_i)':<14} "
                     f"{'w_i':<10} {'w_i·f(t_i)'}",            # column header row
                     "-"*68]                                     # separator line
            for i, v in enumerate(nv):                           # one row per Gauss node
                lines.append(f"{i:<4} {v['node']:<12.6f} {v['t']:<12.6f} "
                             f"{v['f(t)']:<14.6f} {v['weight']:<10.6f} "
                             f"{v['contribution']:.6f}")         # node index, ξ, mapped t, f(t), weight, contribution
            lines.append(f"\n  ∫f dx ≈ {result:.10f}")          # final result
            self._write_output("\n".join(lines), f"∫f dx ≈ {result:.8f}")  # display in log
            sample_xs = [v["t"] for v in nv]                    # extract mapped node positions for overlay on plot
            self._plot_integration_animated(f, a, b, sample_xs) # animated fill + Gauss node markers
        except Exception as ex: messagebox.showerror("Error", str(ex))

    # ─────── Differentiation UI ───────────────────────────────

    def _setup_diff(self):
        p = self.input_frame                                     # shorthand for the input container
        self._label(p,"f(x) =",0,1); self._entry(p,"f","sin(x)",1,1,28)  # function to differentiate
        self._label(p,"x =",2,1);    self._entry(p,"x","1.0",3,1,8)      # point at which to differentiate
        self._label(p,"h =",0,2);    self._entry(p,"h","0.001",1,2,8)    # finite-difference step size
        self._run_btn(p, self._run_diff, 3)                      # CALCULATE button (no Plot — no graph for this method)
        # No plot button — differentiation results are scalar values, not a plottable graph

    def _run_diff(self):
        try:
            f = self.entries["f"].get()                          # read function string
            x = float(self.entries["x"].get())                   # read evaluation point
            h = float(self.entries["h"].get())                   # read step size
            fwd = forward_diff(f, x, h)                         # forward difference: [f(x+h)-f(x)]/h — O(h) accurate
            bwd = backward_diff(f, x, h)                        # backward difference: [f(x)-f(x-h)]/h — O(h) accurate
            ctr = central_diff(f, x, h)                         # central difference: [f(x+h)-f(x-h)]/(2h) — O(h²) accurate
            sec = second_diff(f, x, h)                          # second derivative: [f(x+h)-2f(x)+f(x-h)]/h²
            lines = [f"Numerical Differentiation at x = {x},  h = {h}\n",  # output heading
                     f"  Forward  Difference:   f'(x) ≈ {fwd:.10f}",       # forward diff result
                     f"  Backward Difference:   f'(x) ≈ {bwd:.10f}",       # backward diff result
                     f"  Central  Difference:   f'(x) ≈ {ctr:.10f}",       # central diff result (most accurate)
                     f"  Second   Derivative:  f''(x) ≈ {sec:.10f}"]       # second derivative result
            try:
                h1, h2 = 1e-4, 5e-5                             # two step sizes for Richardson extrapolation
                c1 = (safe_eval(f,x+h1)-safe_eval(f,x-h1))/(2*h1)  # central diff at step h1
                c2 = (safe_eval(f,x+h2)-safe_eval(f,x-h2))/(2*h2)  # central diff at step h2 (half of h1)
                rich = (4*c2 - c1) / 3                          # Richardson extrapolation: eliminates O(h²) error → O(h⁴)
                lines.append(f"\n  Richardson (O(h⁴)):    f'(x) ≈ {rich:.10f}")       # Richardson result
                lines.append(f"  Central vs Richardson  = {abs(ctr-rich):.2e}")       # difference = estimate of remaining error
            except Exception: pass                              # silently skip Richardson if it fails (e.g. bad expression)
            self._write_output("\n".join(lines), f"f'({x}) ≈ {ctr:.8f}  (central)")  # display all results
        except Exception as ex: messagebox.showerror("Error", str(ex))

    # ─────── Partial Derivatives UI ───────────────────────────

    def _setup_partial_deriv(self):
        p = self.input_frame                                     # shorthand for the input container
        self._label(p,"f(x,y) =",0,1); self._entry(p,"f","x**2 + x*y + y**2",1,1,28)  # 2-variable function
        self._label(p,"x =",2,1);      self._entry(p,"x","1.0",3,1,8)   # x-coordinate of evaluation point
        self._label(p,"y =",0,2);      self._entry(p,"y","2.0",1,2,8)   # y-coordinate of evaluation point
        self._label(p,"h =",2,2);      self._entry(p,"h","1e-5",3,2,8)  # finite-difference step size
        self._run_btn(p, self._run_partial_deriv, 3)             # CALCULATE button (no Plot — partial deriv has no graph)

    def _run_partial_deriv(self):
        try:
            f   = self.entries["f"].get()                        # read 2-variable function string
            x   = float(self.entries["x"].get())                 # read x evaluation point
            y   = float(self.entries["y"].get())                 # read y evaluation point
            h   = float(self.entries["h"].get())                 # read finite-difference step size
            dx  = partial_dx(f, x, y, h)                        # ∂f/∂x via central difference in x direction
            dy  = partial_dy(f, x, y, h)                        # ∂f/∂y via central difference in y direction
            dx2 = partial_dx2(f, x, y, h)                       # ∂²f/∂x² via three-point second derivative in x
            dy2 = partial_dy2(f, x, y, h)                       # ∂²f/∂y² via three-point second derivative in y
            dxy = partial_dxdy(f, x, y, h)                      # ∂²f/∂x∂y via four-point mixed partial formula
            grd = gradient_magnitude(f, x, y, h)                # |∇f| = sqrt((∂f/∂x)²+(∂f/∂y)²)
            fval = safe_eval_2d(f, x, y)                        # f(x,y) — direct function value at the point
            lines = [
                f"Partial Derivatives of f(x,y) = {f}",         # output heading with function expression
                f"  at  x = {x},  y = {y},  h = {h}\n",        # evaluation point and step size
                f"  f(x,y)                     =  {fval:.10f}", # function value
                f"\n── First-Order ──────────────────────────────",
                f"  ∂f/∂x                      ≈  {dx:.10f}",  # first partial w.r.t. x
                f"  ∂f/∂y                      ≈  {dy:.10f}",  # first partial w.r.t. y
                f"  |∇f|  (gradient magnitude) ≈  {grd:.10f}", # gradient magnitude
                f"\n── Second-Order ─────────────────────────────",
                f"  ∂²f/∂x²                    ≈  {dx2:.10f}", # pure second partial in x
                f"  ∂²f/∂y²                    ≈  {dy2:.10f}", # pure second partial in y
                f"  ∂²f/(∂x ∂y)                ≈  {dxy:.10f}", # mixed partial derivative
                f"  Laplacian ∇²f              ≈  {dx2+dy2:.10f}",  # Laplacian = ∂²f/∂x² + ∂²f/∂y²
            ]
            self._write_output("\n".join(lines),
                               f"∂f/∂x≈{dx:.6f}  ∂f/∂y≈{dy:.6f}")  # display all results
        except Exception as ex: messagebox.showerror("Error", str(ex))

    # ─────── Double Integration UI ────────────────────────────

    def _setup_double_integral(self):
        p = self.input_frame                                          # shorthand for the input container
        self._label(p,"f(x,y) =",0,1); self._entry(p,"f","x**2 + y**2",1,1,28)  # 2-variable integrand
        self._label(p,"ax =",2,1);     self._entry(p,"ax","0",3,1,8)             # lower x limit
        self._label(p,"bx =",0,2);     self._entry(p,"bx","1",1,2,8)            # upper x limit
        self._label(p,"ay =",2,2);     self._entry(p,"ay","0",3,2,8)            # lower y limit
        self._label(p,"by =",0,3);     self._entry(p,"by","1",1,3,8)            # upper y limit
        self._label(p,"nx =",2,3);     self._entry(p,"nx","10",3,3,8)           # sub-intervals in x direction
        self._label(p,"ny =",0,4);     self._entry(p,"ny","10",1,4,8)           # sub-intervals in y direction
        self._label(p,"Method =",2,4)                                            # label for the method selector
        self._method_var = tk.StringVar(value="Simpson")              # tkinter variable holding the selected method name
        mf = tk.Frame(p, bg=PANEL)                                    # small frame to hold the radio buttons in a row
        mf.grid(row=4, column=3, padx=4, pady=4, sticky="w")          # place it in the input grid
        for txt in ("Simpson","Gauss-Legendre","Trapezoidal"):         # create one radio button per sub-method
            tk.Radiobutton(mf, text=txt, variable=self._method_var, value=txt,
                           bg=PANEL, fg=TEXT_PRI, selectcolor=INPUT_BG,
                           activebackground=PANEL, activeforeground=ACCENT1,
                           font=FONT_SMALL).pack(side="left", padx=6)  # pack side-by-side left to right
        self._run_btn(p, self._run_double_integral, 5)                # CALCULATE button (no Plot — double integral has no 2D canvas graph)

    def _run_double_integral(self):
        try:
            f      = self.entries["f"].get()                          # read 2-variable integrand function string
            ax     = float(self.entries["ax"].get())                  # read lower x limit
            bx     = float(self.entries["bx"].get())                  # read upper x limit
            ay     = float(self.entries["ay"].get())                  # read lower y limit
            by     = float(self.entries["by"].get())                  # read upper y limit
            nx     = int(self.entries["nx"].get())                    # read x sub-interval count
            ny     = int(self.entries["ny"].get())                    # read y sub-interval count
            method = self._method_var.get()                           # read which sub-method was selected via radio buttons

            if method == "Simpson":                                    # user chose Simpson's 1/3 rule in 2D
                result, steps = double_integral_simpson(f, ax, bx, ay, by, nx, ny)
                title = "Double Integral — Simpson's 1/3 Rule (2D)"
            elif method == "Gauss-Legendre":                          # user chose Gauss-Legendre quadrature in 2D
                result, steps = double_integral_gauss(f, ax, bx, ay, by, nx, ny)
                title = "Double Integral — Gauss-Legendre Quadrature (2D)"
            else:                                                      # default: Trapezoidal rule in 2D
                result, steps = double_integral_trapezoidal(f, ax, bx, ay, by, nx, ny)
                title = "Double Integral — Trapezoidal Rule (2D)"

            lines = [                                                  # start building the output text list
                f"{title}",                                            # method title line
                f"  ∬ f(x,y) dy dx  over  x∈[{ax},{bx}]  y∈[{ay},{by}]",  # integration domain
                f"  f(x,y) = {f}",                                    # the function expression
                f"  nx = {nx},  ny = {ny}\n",                         # grid resolution used
            ]

            if method == "Gauss-Legendre":                            # Gauss output: per-node detail table
                lines.append(f"{'k':<5} {'x':<14} {'y':<14} {'f(x,y)':<16} {'w_i·w_j':<14} {'contrib'}")  # column headers
                lines.append("─"*76)                                  # separator
                for s in steps[:25]:                                   # show first 25 nodes (avoids overwhelming output)
                    lines.append(f"{s['k']:<5} {s['x']:<14.6f} {s['y']:<14.6f} "
                                 f"{s['f(x,y)']:<16.6f} {s['w_i*w_j']:<14.6f} {s['contrib']:.8f}")  # node row
                if len(steps) > 25:
                    lines.append(f"  ... ({len(steps)-25} more nodes)")  # note hidden rows
            else:                                                      # Simpson/Trapezoidal output: per-x-strip table
                lines.append(f"{'i':<5} {'x_i':<14} {'row contrib'}")  # column headers
                lines.append("─"*40)                                  # separator
                for s in steps[:20]:                                   # show first 20 strips
                    lines.append(f"{s['i']:<5} {s['x_i']:<14.6f} {s['row_contrib']:.8f}")  # strip index, xi, contribution
                if len(steps) > 20:
                    lines.append(f"  ... ({len(steps)-20} more rows)")  # note hidden rows

            lines.append(f"\n  ∬ f(x,y) dy dx  ≈  {result:.10f}")   # final integral result
            self._write_output("\n".join(lines), f"∬f dy dx ≈ {result:.8f}")  # display in log
        except Exception as ex: messagebox.showerror("Error", str(ex))

    # ─────── Linear Systems UI ────────────────────────────────

    def _setup_gauss_elim(self):
        p = self.input_frame                                          # shorthand for the input container
        self._label(p,"Rows =",0,1)                                   # label for the matrix size entry
        self._entry(p,"n","3",1,1,6)                                  # entry for number of equations (2–6)
        self._label(p,"(change & press Build ↓)",2,1)                 # hint label telling user to click Build
        tk.Button(p, text="  Build Matrix  ", font=FONT_SMALL,        # button to rebuild the grid of Entry widgets
                  bg=BORDER, fg=TEXT_PRI, bd=0, relief="flat",
                  activebackground=HOVER, command=self._build_matrix_inputs
                  ).grid(row=1, column=3, padx=8, pady=4)             # placed to the right of the hint label
        self.matrix_frame = tk.Frame(p, bg=PANEL)                     # frame that will hold the matrix Entry grid
        self.matrix_frame.grid(row=2, column=0, columnspan=4,         # spans all 4 columns below the controls
                               sticky="w", padx=12, pady=4)
        self._build_matrix_inputs()                                    # build the default 3×3 grid immediately
        self._run_btn(p, self._run_gauss_elim, 3)                     # CALCULATE button (no Plot — matrices have no 1D graph)

    def _build_matrix_inputs(self):
        """Destroy the old matrix Entry grid and build a new one sized n×n."""
        for w in self.matrix_frame.winfo_children():                  # remove all old Entry widgets from the matrix frame
            w.destroy()
        try:    n = int(self.entries["n"].get())                      # read the requested matrix size from the 'n' entry
        except: n = 3                                                  # fallback to 3×3 if the entry is blank or invalid
        n = max(2, min(n, 6))                                          # clamp n to the range [2, 6] — no smaller than 2×2, no larger than 6×6
        self.matrix_entries = []                                       # list of lists: matrix_entries[i][j] = Entry for A[i][j]
        self.b_entries      = []                                       # list: b_entries[i] = Entry for b[i] (right-hand side)
        for i in range(n):                                             # loop over each equation row i
            row_e = []                                                 # entries for this row of A
            for j in range(n):                                         # loop over each variable column j
                e = tk.Entry(self.matrix_frame, font=FONT_MONO,        # Entry widget for coefficient A[i][j]
                             bg=INPUT_BG, fg=TEXT_PRI,
                             insertbackground=ACCENT1, bd=1,
                             relief="flat", highlightthickness=1,
                             highlightbackground=BORDER, width=7)
                e.insert(0, "1" if i == j else "0")                   # pre-fill: 1 on diagonal (identity), 0 elsewhere
                e.grid(row=i, column=j, padx=2, pady=2)               # place in the matrix grid at (row=i, col=j)
                row_e.append(e)                                        # collect this entry into the current row list
            self.matrix_entries.append(row_e)                         # store the completed row
            tk.Label(self.matrix_frame, text=" | ", bg=PANEL,         # visual separator between A and b columns
                     fg=TEXT_SEC, font=FONT_BODY
                     ).grid(row=i, column=n)                          # placed in the column immediately after A
            be = tk.Entry(self.matrix_frame, font=FONT_MONO,          # Entry widget for b[i] (right-hand side value)
                          bg=INPUT_BG, fg=ACCENT3,                    # orange text distinguishes b entries from A entries
                          insertbackground=ACCENT1, bd=1,
                          relief="flat", highlightthickness=1,
                          highlightbackground=BORDER, width=7)
            be.insert(0, str(i+1))                                    # pre-fill b[i] with 1, 2, 3, … as a default example
            be.grid(row=i, column=n+1, padx=4, pady=2)               # placed one column to the right of the separator
            self.b_entries.append(be)                                  # store so _run_gauss_elim can read b[i]

    def _run_gauss_elim(self):
        try:
            n = len(self.matrix_entries)                    # number of equations
            # read matrix A from the grid of Entry widgets
            A = [[float(self.matrix_entries[i][j].get()) for j in range(n)]
                 for i in range(n)]
            # read right-hand-side vector b from the orange Entry column
            b = [float(self.b_entries[i].get()) for i in range(n)]

            # keep a copy of the original A and b to print before solving
            A_orig = [row[:] for row in A]
            b_orig = b[:]

            # run Gaussian elimination — now returns solution, snapshots, and swap log
            x_sol, elim_steps, swap_log = gaussian_elimination(A, b)

            # ── build the output text ─────────────────────────
            lines = ["Gaussian Elimination with Partial Pivoting\n"]

            # print the original augmented matrix [A|b] as entered by the user
            lines.append("Original Augmented Matrix [A|b]:")
            for i in range(n):
                row_str = "  [ " + "  ".join([f"{A_orig[i][j]:>8.4f}" for j in range(n)])
                row_str += f"  |  {b_orig[i]:>8.4f} ]"
                lines.append(row_str)

            # print the row-swap / pivot-check log
            lines.append("\nPivot Check & Row Swaps:")
            for msg in swap_log:
                lines.append(msg)

            # print each elimination step snapshot
            lines.append("\nElimination Steps (upper-triangular form after each pass):")
            for step_idx, snap in enumerate(elim_steps):
                lines.append(f"\n  After pass {step_idx+1} (eliminating column {step_idx+1}):")
                for i in range(n):
                    row_str = "    [ " + "  ".join([f"{snap[i][j]:>9.4f}" for j in range(n)]) + " ]"
                    lines.append(row_str)

            # print the final solution
            lines.append("\nSolution:")
            for i, xi in enumerate(x_sol):
                lines.append(f"  x{i+1} = {xi:.10f}")

            # display everything in the scrolled text box
            summary = "  ".join([f"x{i+1}={v:.4f}" for i, v in enumerate(x_sol)])
            self._write_output("\n".join(lines), summary)

        except Exception as ex:
            messagebox.showerror("Error", str(ex))

    # ── Output helpers ────────────────────────────────────────

    def _write_output(self, text, summary=None):
        """Write text to the scrolled output log. If summary is given, prepend a green result banner."""
        self.output.configure(state="normal")               # temporarily enable the widget so we can write to it
        self.output.delete("1.0", "end")                    # clear all previous content (1.0 = line 1, char 0)
        if summary:                                          # only show the banner if a summary string was provided
            self.output.insert("end",                       # append the banner line to the end of the text area
                               f"  ╔═ RESULT: {summary} ═╗\n\n",
                               "result")                    # apply the 'result' tag (green bold font)
        self.output.insert("end", text)                     # append the main iteration log text
        self.output.tag_configure("result",                 # define the 'result' tag styling
                                  foreground=ACCENT2,       # green text colour
                                  font=FONT_RESULT)         # bold monospace font
        self.output.configure(state="disabled")             # re-disable so users cannot type in the log

    def _show_steps(self, steps, summary, cols):
        """Format a list of iteration-step dicts into a fixed-width column table and display it."""
        hdr = "  ".join([f"{c:<14}" for c in cols])        # header row: each column name left-padded to 14 chars
        lines = [hdr, "─" * len(hdr)]                      # start with header + separator line
        for s in steps:                                     # one output row per iteration step
            lines.append("  ".join([                        # join all column values with two-space separator
                f"{s.get(c, ''):<14.8f}"                   # floats: 8 decimal places, 14 chars wide
                if isinstance(s.get(c), float)             # — only if the value is a float
                else f"{str(s.get(c, '')):<14}"            # non-floats (e.g. int iter): convert to string
                for c in cols                              # for every column in the requested order
            ]))
        self._write_output("\n".join(lines), summary)       # send to the log (joins all rows with newlines)

    def _show_integration_steps(self, steps, result, title):
        """Format integration sample-point table and append the final ∫f dx result."""
        lines = [f"{title}\n",                              # section title
                 f"{'i':<6} {'x_i':<14} {'f(x_i)':<14}",  # column header row
                 "─" * 36]                                  # separator line
        for s in steps[:20]:                               # show at most the first 20 sample rows (avoids huge output)
            lines.append(f"{s['i']:<6} {s['x_i']:<14.6f} {s['f(x_i)']:<14.6f}")  # index, x value, f(x) value
        if len(steps) > 20:                                # if there are more rows, note how many were hidden
            lines.append(f"  ... ({len(steps)-20} more rows)")
        lines.append(f"\n  ∫f dx ≈ {result:.10f}")         # final integral result with 10 decimal places
        self._write_output("\n".join(lines), f"∫f dx ≈ {result:.8f}")  # display in log with 8-dp summary banner

    # ── Plotting (pure tkinter CanvasPlot — animated where possible) ─

    # Methods that support plotting (controls whether Plot button appears)
    _PLOTTABLE = {
        "Bisection", "Newton-Raphson", "Secant", "False Position",
        "Halley's", "Trapezoidal", "Simpson's 1/3", "Romberg",
        "Gauss-Legendre", "Lagrange", "Newton Divided Diff",
        "NL Newton-Raphson", "NL Jacobi",
    }

    def _has_plot(self):
        """Return True if the current method supports a graph."""
        return self.current_method in self._PLOTTABLE

    # ── static helpers ─────────────────────────────────────────

    def _plot_function(self):
        """Animated plot of f(x): sweeps the curve from left to right over 20 frames."""
        try:
            self.plot.stop_animation()                          # cancel any existing animation first
            f_key = "f" if "f" in self.entries else "g"        # root methods use 'f'; fixed-point uses 'g'
            f_str = self.entries[f_key].get()                   # read the function string from the entry widget
            xs    = _linspace(-5, 5, 500)                       # 500 evenly-spaced x values from -5 to 5
            ys    = []                                          # will hold the evaluated y values
            for xv in xs:                                       # evaluate f at every x point
                try:    ys.append(safe_eval(f_str, xv))        # successful evaluation — append the result
                except: ys.append(NAN)                         # undefined (e.g. log(0)) — append NaN to break the line

            title  = f"f(x) = {f_str}"                         # plot title showing the function expression
            frames = []                                         # list of frame-setup callables

            # ── sweep phase: reveal curve left-to-right (25 frames) ──────────
            total = len(xs)                                     # total number of sample points
            for k in range(1, 26):                             # 25 frames to draw the full curve
                end = max(2, int(total * k / 25))              # index of last visible point this frame
                def make_f(e=end):                             # closure captures end index
                    def frame():
                        self.plot.clear(title)                 # wipe canvas
                        self.plot.axhline(0)                   # y=0 horizontal axis
                        self.plot.axvline(0)                   # x=0 vertical axis
                        self.plot.plot(xs[:e], ys[:e],         # curve revealed so far
                                       color=ACCENT1)
                    return frame
                frames.append(make_f())                        # add sweep frame

            # ── final frame: complete static view ─────────────────────────────
            def final():
                self.plot.clear(title)
                self.plot.axhline(0)                            # y=0 axis
                self.plot.axvline(0)                            # x=0 axis
                self.plot.plot(xs, ys, color=ACCENT1)          # full curve
            frames.append(final)                               # add final frame

            self.plot.animate(frames, interval=50)             # run animation at 50 ms per frame (fast sweep)
        except Exception: pass                                 # ignore errors silently (e.g. invalid expression)

    def _plot_integration(self):
        """Trigger the animated fill plot when the user presses the PLOT button on integration methods."""
        try:
            self._plot_integration_fill(                              # delegate to the fill helper
                self.entries["f"].get(),                              # read integrand from current entry
                float(self.entries["a"].get()),                       # read lower limit
                float(self.entries["b"].get()))                       # read upper limit
        except Exception: pass                                        # silently ignore if entries aren't ready yet

    def _plot_integration_fill(self, f_str, a, b):
        """Static (non-animated) filled-area plot — used as fallback when no animated version is needed."""
        try:
            self.plot.stop_animation()                                # cancel any running animation before drawing
            xs = _linspace(a, b, 400)                                # 400 evenly-spaced x values from a to b
            ys = []                                                   # will hold f(x) values
            for xv in xs:                                             # evaluate f at each x
                try:    ys.append(safe_eval(f_str, xv))              # successful evaluation
                except: ys.append(NAN)                               # undefined point → NaN breaks the polygon
            self.plot.clear(f"∫ f(x) dx  from {a} to {b}")          # set plot title
            self.plot.axhline(0)                                      # draw y=0 axis line
            self.plot.fill_between(xs, ys, color=ACCENT1)            # shade the area under the curve
            self.plot.plot(xs, ys, color=ACCENT1)                    # draw the curve on top of the fill
            self.plot.draw()                                          # render everything to the canvas
        except Exception: pass

    # ── animated plot helpers ──────────────────────────────────

    def _plot_root(self, f_str, a, b, root, steps=None):
        """
        Animated root-finding plot.
        Phase 1: sweep curve left→right (20 frames).
        Phase 2: show each iteration bracket/estimate as a vertical line (one frame per step).
        Phase 3: pulse the final root marker 5 times (alternating large/small dot).
        Phase 4: hold final frame with root marked.
        """
        try:
            self.plot.stop_animation()                                # cancel any existing animation
            margin  = max(abs(b - a), 1)                             # plot margin: at least 1 unit beyond the bracket
            x_lo    = a - margin * 0.3                               # left edge of the plot window
            x_hi    = b + margin * 0.3                               # right edge of the plot window
            xs_full = _linspace(x_lo, x_hi, 400)                    # 400 sample points across the plot window
            ys_full = []                                              # will hold f(x) values
            for xv in xs_full:                                        # evaluate f at every sample point
                try:    ys_full.append(safe_eval(f_str, xv))         # successful evaluation
                except: ys_full.append(NAN)                          # NaN for undefined points (e.g. log of negative)

            title      = f"Root of f(x) = {f_str}"                  # plot title
            frames     = []                                           # list of frame-setup callables for animation
            total_pts  = len(xs_full)                                # total sample points for sweep calculation
            sweep_steps = 20                                          # number of sweep animation frames

            # ── Phase 1: sweep curve left to right ────────────────────────────
            for k in range(1, sweep_steps + 1):                      # 20 progressive reveal frames
                end = max(2, int(total_pts * k / sweep_steps))       # last point shown this frame
                def make_sweep(e=end):                                # closure captures end index
                    def frame():
                        self.plot.clear(title)                        # wipe canvas
                        self.plot.axhline(0)                          # y=0 axis
                        self.plot.plot(xs_full[:e], ys_full[:e],      # curve up to current end point
                                       color=ACCENT1)
                    return frame
                frames.append(make_sweep())                           # add this sweep frame

            # ── Phase 2: animate each iteration step ──────────────────────────
            if steps:                                                  # steps list was provided (not all methods supply it)
                for s in steps:                                        # one frame per iteration step
                    if "c" in s:                                       # bisection / false-position step has a midpoint 'c'
                        cv = s["c"]                                    # extract the midpoint value
                        def make_iter(c=cv):                           # closure captures midpoint value
                            def frame():
                                self.plot.clear(title)                 # wipe canvas
                                self.plot.axhline(0)                   # y=0 axis
                                self.plot.plot(xs_full, ys_full,       # full curve
                                               color=ACCENT1, label="f(x)")
                                self.plot.axvline(c, color=ACCENT3)    # orange vertical line at midpoint c
                                try:
                                    fc = safe_eval(f_str, c)           # evaluate f at c
                                    self.plot.scatter([c], [fc],       # orange dot at (c, f(c))
                                                      color=ACCENT3, r=4)
                                except Exception: pass
                            return frame
                        frames.append(make_iter())                     # add this iteration frame
                    elif "x_n+1" in s:                                 # Newton / Secant step has an 'x_n+1' estimate
                        xn = s["x_n+1"]                               # extract the new estimate
                        def make_iter(x=xn):                           # closure captures estimate value
                            def frame():
                                self.plot.clear(title)                 # wipe canvas
                                self.plot.axhline(0)                   # y=0 axis
                                self.plot.plot(xs_full, ys_full,       # full curve
                                               color=ACCENT1, label="f(x)")
                                self.plot.axvline(x, color=ACCENT2)    # green vertical line at current estimate
                                try:
                                    fy = safe_eval(f_str, x)           # evaluate f at current estimate
                                    self.plot.scatter([x], [fy],       # green dot at (x, f(x))
                                                      color=ACCENT2, r=4)
                                except Exception: pass
                            return frame
                        frames.append(make_iter())                     # add this iteration frame

            # ── Phase 3: pulse the root marker 5 times ────────────────────────
            for pulse in range(5):                                     # 5 alternating-size pulse frames
                r = 7 if pulse % 2 == 0 else 4                        # large radius on even frames, small on odd
                def make_root(rv=r):                                   # closure captures radius value
                    def frame():
                        self.plot.clear(title)                         # wipe canvas
                        self.plot.axhline(0)                           # y=0 axis
                        self.plot.plot(xs_full, ys_full,               # full curve
                                       color=ACCENT1, label="f(x)")
                        self.plot.scatter([root], [0],                 # root marker at (root, 0)
                                          color=ACCENT3, r=rv,
                                          label=f"root≈{root:.4f}")
                    return frame
                frames.append(make_root())                             # add pulse frame

            # ── Phase 4: final still frame ─────────────────────────────────────
            def final_frame():
                self.plot.clear(title)                                 # wipe canvas
                self.plot.axhline(0)                                   # y=0 axis
                self.plot.plot(xs_full, ys_full,                       # full curve
                               color=ACCENT1, label="f(x)")
                self.plot.scatter([root], [0],                         # root marker at final size r=6
                                  color=ACCENT3, r=6,
                                  label=f"root≈{root:.4f}")
            frames.append(final_frame)                                 # add final frame to list

            self.plot.animate(frames, interval=60)                     # start animation at 60 ms per frame
        except Exception: pass                                         # silently ignore errors

    def _plot_integration_animated(self, f_str, a, b, sample_xs=None):
        """
        Animated integration plot.
        Fills the area under the curve strip-by-strip from left to right over 25 frames.
        If sample_xs is provided, overlays the sample/quadrature nodes as green dots.
        """
        try:
            self.plot.stop_animation()                                # cancel any running animation
            xs_full = _linspace(a, b, 300)                           # 300 evenly-spaced x values across [a,b]
            ys_full = []                                              # will hold f(x) values
            for xv in xs_full:                                        # evaluate f at each x
                try:    ys_full.append(safe_eval(f_str, xv))         # successful evaluation
                except: ys_full.append(NAN)                          # NaN for undefined points

            title  = f"∫ f(x) dx  from {a} to {b}"                  # plot title
            frames = []                                               # list of frame-setup callables
            n_anim = 25                                               # number of animation frames to fill the area

            for k in range(1, n_anim + 1):                           # 25 progressive fill frames
                end = max(2, int(len(xs_full) * k / n_anim))         # last x point included in fill this frame
                def make_frame(e=end):                                # closure captures end index
                    def frame():
                        self.plot.clear(title)                        # wipe canvas
                        self.plot.axhline(0)                          # y=0 axis
                        self.plot.fill_between(xs_full[:e], ys_full[:e],  # shade area revealed so far
                                               color=ACCENT1)
                        self.plot.plot(xs_full, ys_full, color=ACCENT1)   # full curve always visible on top
                        if sample_xs:                                  # if sample/node positions were provided
                            samp_ys = []                               # evaluate f at each sample point
                            for sx in sample_xs:
                                try:    samp_ys.append(safe_eval(f_str, sx))  # f at sample node
                                except: samp_ys.append(0)             # fallback to 0 if undefined
                            self.plot.scatter(sample_xs, samp_ys,     # green dots at each sample/quadrature node
                                              color=ACCENT2, r=3)
                    return frame
                frames.append(make_frame())                           # add this fill frame

            self.plot.animate(frames, interval=60)                    # start animation at 60 ms per frame
        except Exception: pass                                        # silently ignore errors

    def _plot_nl_convergence(self, steps, keys, method_name):
        """
        Animated convergence plot for nonlinear systems.
        For 2-variable systems: animates the path of (x1,x2) iterates toward the solution.
        For 3+ variables: animates the error-vs-iteration curve growing one point at a time.
        """
        try:
            self.plot.stop_animation()                                # cancel any running animation
            iters  = [s["iter"]  for s in steps]                     # list of iteration numbers [1,2,3,...]
            errors = [s["error"] for s in steps]                     # list of corresponding errors
            title  = f"{method_name} — Convergence"                  # base title string
            frames = []                                               # list of frame-setup callables

            if len(keys) == 2:                                        # 2-variable system: show 2D trajectory
                k1, k2    = keys[0], keys[1]                         # names of the two variables (e.g. 'x1', 'x2')
                xs_path   = [s[k1] for s in steps]                   # x1 value at each iteration
                ys_path   = [s[k2] for s in steps]                   # x2 value at each iteration
                for k in range(1, len(steps) + 1):                   # one frame per iteration — grow path by one point
                    def make_traj(end=k):                             # closure captures how many points to show
                        def frame():
                            self.plot.clear(f"{title} — Trajectory ({k1},{k2})")  # plot title with variable names
                            self.plot.axhline(0)                      # y=0 axis
                            self.plot.axvline(0)                      # x=0 axis
                            if end > 1:                               # need at least 2 points to draw a line
                                self.plot.plot(xs_path[:end], ys_path[:end],   # path from start to current point
                                               color=ACCENT1, width=1.5)
                            self.plot.scatter(xs_path[:end], ys_path[:end],    # blue dots at all visited points
                                              color=ACCENT2, r=3)
                            self.plot.scatter([xs_path[end-1]], [ys_path[end-1]],  # orange dot at current point
                                              color=ACCENT3, r=5,
                                              label=f"iter {end}")
                        return frame
                    frames.append(make_traj())                        # add trajectory frame
            else:                                                      # 3+ variables: show error vs iteration
                for k in range(1, len(steps) + 1):                   # one frame per iteration
                    def make_err(end=k):                              # closure captures how many points to show
                        def frame():
                            self.plot.clear(f"{title} — Error vs Iteration")  # plot title
                            self.plot.axhline(0)                      # y=0 axis
                            self.plot.plot(iters[:end], errors[:end], # error curve growing left to right
                                           color=ACCENT1, width=2,
                                           label="error")
                            self.plot.scatter(iters[:end], errors[:end],  # orange dots at each data point
                                              color=ACCENT3, r=4)
                        return frame
                    frames.append(make_err())                         # add error frame

            # ── final still frame: complete error curve ────────────────────────
            def final_f():
                self.plot.clear(f"{title} — Error vs Iteration")      # wipe and set title
                self.plot.axhline(0)                                   # y=0 axis
                self.plot.plot(iters, errors,                          # full error curve
                               color=ACCENT1, width=2, label="error")
                self.plot.scatter(iters, errors, color=ACCENT3, r=4)  # dots at every iteration
            frames.append(final_f)                                     # add final frame

            self.plot.animate(frames, interval=120)                    # start animation at 120 ms per frame
        except Exception: pass                                         # silently ignore errors

    # ── NL Newton-Raphson UI ──────────────────────────────────

    def _setup_nl_newton(self):
        p = self.input_frame                                           # shorthand for the input container
        self._label(p, "Equations f_i = 0", 0, 1)                    # section label — user writes equations = 0
        tk.Label(p, text="(use x1, x2, … as variables)",             # hint label below the section label
                 font=FONT_SMALL, bg=PANEL, fg=TEXT_SEC
                 ).grid(row=1, column=1, sticky="w", padx=4)
        self._label(p, "f1(x1,x2) =", 0, 2)                         # label for first equation
        self._entry(p, "f1", "x1**2 + x2**2 - 4", 1, 2, 30)         # entry for f1 — default: circle equation
        self._label(p, "f2(x1,x2) =", 0, 3)                         # label for second equation
        self._entry(p, "f2", "x1 - x2", 1, 3, 30)                   # entry for f2 — default: line y=x
        self._label(p, "f3 (opt) =", 0, 4)                           # optional third equation
        self._entry(p, "f3", "", 1, 4, 30)                           # entry for f3 — blank = not used
        self._label(p, "x1₀ =", 2, 2); self._entry(p, "x10", "1", 3, 2, 8)   # initial guess for x1
        self._label(p, "x2₀ =", 2, 3); self._entry(p, "x20", "1", 3, 3, 8)   # initial guess for x2
        self._label(p, "x3₀ =", 2, 4); self._entry(p, "x30", "0", 3, 4, 8)   # initial guess for x3 (ignored if f3 blank)
        self._label(p, "Tolerance =", 0, 5); self._entry(p, "tol", "1e-8", 1, 5, 10)   # convergence tolerance
        self._label(p, "Max iter =", 2, 5);  self._entry(p, "max_iter", "50", 3, 5, 8) # maximum iterations allowed
        self._run_btn(p, self._run_nl_newton, 6)                      # CALCULATE button
        self._plot_btn(p, self._trigger_nl_plot, 6)                   # PLOT button — animated convergence/trajectory graph

    def _run_nl_newton(self):
        try:
            exprs, x0, keys = self._read_nl_inputs()                  # read equations and initial guesses from entries
            tol = float(self.entries["tol"].get())                    # read convergence tolerance
            mi  = int(self.entries["max_iter"].get())                 # read max iterations
            sol, steps = nonlinear_newton(exprs, x0, tol, mi)        # run NL Newton-Raphson
            self._show_nl_output("NL Newton-Raphson", sol, steps, keys)  # display iteration table and solution
            self._nl_last = (steps, keys, "NL Newton-Raphson")        # cache result for the Plot button
        except Exception as ex: messagebox.showerror("Error", str(ex))

    # ── NL Jacobi UI ─────────────────────────────────────────

    def _setup_nl_jacobi(self):
        p = self.input_frame                                           # shorthand for the input container
        self._label(p, "Isolation funcs x_i = g_i", 0, 1)           # section label — user writes g_i(x1,x2,…)
        tk.Label(p, text="(rewrite each eq as  x_i = g_i(x1,x2,…))",  # hint showing the required form
                 font=FONT_SMALL, bg=PANEL, fg=TEXT_SEC
                 ).grid(row=1, column=1, sticky="w", padx=4)
        self._label(p, "g1 (x1=) =", 0, 2)                          # label: g1 is the expression x1 is set to
        self._entry(p, "f1", "sqrt(4 - x2**2)", 1, 2, 30)           # entry for g1 — default from circle example
        self._label(p, "g2 (x2=) =", 0, 3)                          # label: g2 is the expression x2 is set to
        self._entry(p, "f2", "x1", 1, 3, 30)                         # entry for g2 — default: x2 = x1 (from line)
        self._label(p, "g3 (opt) =", 0, 4)                           # optional g3 for a 3-variable system
        self._entry(p, "f3", "", 1, 4, 30)                            # entry for g3 — blank = not used
        self._label(p, "x1₀ =", 2, 2); self._entry(p, "x10", "1.5", 3, 2, 8)   # initial guess for x1
        self._label(p, "x2₀ =", 2, 3); self._entry(p, "x20", "1.5", 3, 3, 8)   # initial guess for x2
        self._label(p, "x3₀ =", 2, 4); self._entry(p, "x30", "0",   3, 4, 8)   # initial guess for x3
        self._label(p, "Tolerance =", 0, 5); self._entry(p, "tol", "1e-6", 1, 5, 10)    # convergence tolerance
        self._label(p, "Max iter =", 2, 5);  self._entry(p, "max_iter", "100", 3, 5, 8) # maximum iterations
        self._run_btn(p, self._run_nl_jacobi, 6)                      # CALCULATE button
        self._plot_btn(p, self._trigger_nl_plot, 6)                   # PLOT button — animated convergence/trajectory

    def _run_nl_jacobi(self):
        try:
            exprs, x0, keys = self._read_nl_inputs()                  # read isolation functions and initial guesses
            tol = float(self.entries["tol"].get())                    # read convergence tolerance
            mi  = int(self.entries["max_iter"].get())                 # read max iterations
            sol, steps = nonlinear_jacobi(exprs, x0, tol, mi)        # run NL Jacobi iteration
            self._show_nl_output("NL Jacobi", sol, steps, keys)       # display iteration table and solution
            self._nl_last = (steps, keys, self.current_method)        # cache result for the Plot button
        except Exception as ex: messagebox.showerror("Error", str(ex))

    # ── shared NL helpers ─────────────────────────────────────

    def _read_nl_inputs(self):
        """Read f1,f2,f3 entries and x10,x20,x30 entries; return (exprs, x0_dict, sorted_keys)."""
        exprs = []                                                     # list of equation/isolation expression strings
        x0    = {}                                                     # dict mapping variable name → initial guess value
        for i in range(1, 4):                                         # support up to 3 equations (f1, f2, f3)
            fi = self.entries[f"f{i}"].get().strip()                  # read the i-th equation entry, strip whitespace
            if fi:                                                     # skip blank optional equations (e.g. f3 left empty)
                exprs.append(fi)                                       # add the expression to the list
                xi0_str = self.entries[f"x{i}0"].get().strip()        # read the corresponding initial guess entry
                x0[f"x{i}"] = float(xi0_str) if xi0_str else 0.0     # convert to float, default to 0 if blank
        if len(exprs) < 2:                                             # must have at least 2 equations for a system
            raise ValueError("Please enter at least 2 equations.")
        keys = sorted(x0.keys())                                      # sort variable names: ['x1','x2'] or ['x1','x2','x3']
        return exprs, x0, keys                                        # return expressions, initial dict, and sorted keys

    def _show_nl_output(self, method_name, sol, steps, keys):
        """Format and display nonlinear system iteration table and final solution in the log."""
        cols = ["iter"] + keys + ["error"]                            # column order: iter, x1, x2, …, error
        hdr  = "  ".join([f"{c:<14}" for c in cols])                 # header row with fixed-width column names
        lines = [f"{method_name} — Solution\n", hdr, "─" * len(hdr)]  # heading, header, separator
        for s in steps:                                                # one row per iteration step
            row = []                                                   # build this row's cells
            for c in cols:                                             # for each column
                val = s.get(c, "")                                    # get the value (or empty string if missing)
                row.append(f"{val:<14.8f}" if isinstance(val, float)  # float: 8 decimal places, 14 chars wide
                           else f"{str(val):<14}")                    # non-float (iter number): as string
            lines.append("  ".join(row))                              # join cells and add as a line
        lines.append("\nSolution:")                                    # final solution section heading
        for k in keys:                                                 # print each variable's converged value
            lines.append(f"  {k} = {sol[k]:.10f}")                   # 10 decimal places for the solution
        summary = "  ".join([f"{k}={sol[k]:.5f}" for k in keys])     # compact summary for the green banner
        self._write_output("\n".join(lines), summary)                  # display in log with green result banner

    def _trigger_nl_plot(self):
        """Called by the PLOT button on NL Newton / NL Jacobi — triggers the animated convergence graph."""
        try:
            steps, keys, name = self._nl_last                         # unpack the cached last run result
            self._plot_nl_convergence(steps, keys, name)              # start the animated convergence/trajectory plot
        except Exception:
            messagebox.showinfo("Plot", "Run the calculation first, then press Plot.")  # guide user if no result yet

    # ── override setup methods to add animated plot ────────────

    def _animate_integration(self, f_str=None, sample_xs=None):
        """Trigger animated integration fill from current entries — used as a convenience wrapper."""
        try:
            fs  = f_str or self.entries["f"].get()                    # use provided f_str or read from entry
            a_v = float(self.entries["a"].get())                      # read lower limit from entry
            b_v = float(self.entries["b"].get())                      # read upper limit from entry
            self._plot_integration_animated(fs, a_v, b_v, sample_xs)  # delegate to the animated fill helper
        except Exception: pass                                         # silently ignore if entries aren't ready


# ─────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":                        # only run when the file is executed directly, not when imported
    app = NumericalCalculator()                   # create the root Tk window and build the entire UI
    app.mainloop()                                # start the tkinter event loop — waits for user input until window is closed
