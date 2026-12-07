"""Build the presentation (.pptx) from slides_assets/, for upload to Google Slides.

    .\\venv\\Scripts\\python.exe make_slide_assets.py
    .\\venv\\Scripts\\python.exe build_deck.py

Text supports a tiny markup: _{...} for subscripts and ^{...} for superscripts, and
**...** for bold.  Output: presentation/mpc_solver_tradeoffs.pptx
"""
import os
import re

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ASSETS = "slides_assets"
OUT = "presentation/mpc_solver_tradeoffs.pptx"

FONT = "Arial"
INK = RGBColor(0x1A, 0x1A, 0x1A)
INK_2 = RGBColor(0x5F, 0x5F, 0x5F)
CARD = RGBColor(0xF2, 0xF3, 0xF4)
RULE = RGBColor(0xDD, 0xDD, 0xDD)
DARK = RGBColor(0x1F, 0x23, 0x28)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

AXES = {1: "Warm-starting", 2: "How constrained", 3: "Problem size"}

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(10), Inches(5.625)
BLANK = prs.slide_layouts[6]


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------
TOKEN = re.compile(r"(\*\*.+?\*\*|_\{.+?\}|\^\{.+?\})")


def add_runs(par, text, size, color=INK, bold=False):
    for part in TOKEN.split(text):
        if not part:
            continue
        b, base = bold, 0
        if part.startswith("**"):
            part, b = part[2:-2], True
        elif part.startswith("_{"):
            part, base = part[2:-1], -25000
        elif part.startswith("^{"):
            part, base = part[2:-1], 30000
        run = par.add_run()
        run.text = part
        f = run.font
        f.name, f.size, f.bold, f.color.rgb = FONT, Pt(size), b, color
        if base:
            run._r.get_or_add_rPr().set("baseline", str(base))


def text(slide, x, y, w, h, paras, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space_after=0, line=1.1, margin=0.0):
    """paras: a string (one paragraph) or a list of strings (one per paragraph)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    for i, p in enumerate([paras] if isinstance(paras, str) else paras):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.alignment = align
        par.line_spacing = line
        par.space_after = Pt(space_after)
        add_runs(par, p, size, color, bold)
    return tb


def box(slide, x, y, w, h, fill=CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    return s


def badge(slide, x, y, n, d=0.42, size=15):
    c = box(slide, x, y, d, d, fill=DARK, shape=MSO_SHAPE.OVAL)
    tf = c.text_frame
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", 0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    add_runs(p, str(n), size, WHITE, True)
    return c


def picture(slide, name, x, y, w=None, h=None):
    path = os.path.join(ASSETS, name)
    kw = {}
    if w is not None:
        kw["width"] = Inches(w)
    if h is not None:
        kw["height"] = Inches(h)
    return slide.shapes.add_picture(path, Inches(x), Inches(y), **kw)


def placeholder(slide, x, y, w, h, label):
    b = box(slide, x, y, w, h, radius=0.03)
    tf = b.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    add_runs(p, label, 14, INK_2)
    return b


def new_slide(title=None, axis=None, notes="", dark=False):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = DARK if dark else WHITE
    if axis:
        badge(s, 0.5, 0.3, axis, d=0.3, size=11)
        text(s, 0.9, 0.3, 4, 0.3, AXES[axis], size=13, color=INK_2, anchor=MSO_ANCHOR.MIDDLE)
    if title:
        text(s, 0.5, 0.68, 9, 1.0, title, size=28, bold=True, line=1.0)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def footnote(slide, x, y, w, t, h=0.45):
    text(slide, x, y, w, h, t, size=11, color=INK_2)


def table(slide, x, y, col_w, rows, size=14, row_h=0.42, align=None):
    """Light table: bold header, hairline rules between rows, no fills, no column rules."""
    nr, nc = len(rows), len(rows[0])
    gf = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(sum(col_w)), Inches(row_h * nr))
    tbl = gf.table
    # "No Style, No Grid"
    tbl._tbl.tblPr.find(qn("a:tableStyleId")).text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"
    tbl.first_row = False
    tbl.horz_banding = False
    for j, wd in enumerate(col_w):
        tbl.columns[j].width = Inches(wd)
    for i in range(nr):
        tbl.rows[i].height = Inches(row_h)
        for j in range(nc):
            cell = tbl.cell(i, j)
            cell.fill.background()
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = (align[j] if align else PP_ALIGN.LEFT)
            add_runs(p, rows[i][j], size, INK, bold=(i == 0 or j == 0))
            _rule(cell, bottom=(i < nr - 1), heavy=(i == 0))
    return gf


def _rule(cell, bottom, heavy):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        ln = etree.SubElement(tcPr, qn(tag))
        if tag == "a:lnB" and bottom:
            ln.set("w", str(Emu(Pt(1.25 if heavy else 0.75))))
            sf = etree.SubElement(ln, qn("a:solidFill"))
            etree.SubElement(sf, qn("a:srgbClr")).set("val", "9C9C9C" if heavy else "DDDDDD")
        else:
            ln.set("w", "0")
            etree.SubElement(ln, qn("a:noFill"))


def axis_cards(slide, bodies, verdicts=None, y=1.85, h=3.05):
    for i, (n, label) in enumerate(AXES.items()):
        x = 0.5 + i * 3.1
        box(slide, x, y, 2.8, h)
        badge(slide, x + 0.25, y + 0.25, n)
        text(slide, x + 0.25, y + 0.82, 2.35, 0.4, label, size=18, bold=True)
        yb = y + 1.3
        if verdicts:
            text(slide, x + 0.25, yb, 2.35, 0.35, verdicts[i], size=15, bold=True)
            yb += 0.42
        text(slide, x + 0.25, yb, 2.35, y + h - yb - 0.15, bodies[i], size=15, line=1.12)


# ---------------------------------------------------------------------------------------
# slides
# ---------------------------------------------------------------------------------------
def build():
    # 1. title ------------------------------------------------------------------------------
    s = new_slide(dark=True, notes=(
        "We compared two families of solvers for nonlinear MPC: interior point methods and "
        "sequential quadratic programming. The test case is a cart-pole, and we looked at "
        "three things that matter when MPC runs in real time."))
    text(s, 0.8, 1.45, 8.4, 1.4, ["Interior point vs. SQP", "for nonlinear MPC"], size=36,
         bold=True, color=WHITE, anchor=MSO_ANCHOR.BOTTOM, line=1.0)
    text(s, 0.8, 2.95, 8.4, 0.5, "Warm-starting, early termination and problem size on a cart-pole",
         size=18, color=RGBColor(0xC9, 0xCD, 0xD2))
    text(s, 0.8, 4.15, 8.4, 0.4, "Ryan Alizadeh and Blaine Tubungbanua", size=16, color=WHITE)
    text(s, 0.8, 4.55, 8.4, 0.35, "MECH 540G, University of British Columbia", size=13,
         color=RGBColor(0xA0, 0xA6, 0xAD))

    # 2. motivation --------------------------------------------------------------------------
    s = new_slide("MPC has to solve a new optimization problem every sampling period", notes=(
        "MPC re-solves an optimal control problem at every sampling instant, in our setup every "
        "0.1 seconds, so the solver has a hard deadline. Three properties of these problems "
        "decide which solver suits them. Consecutive problems are almost the same, so the last "
        "solution is a good starting point. The number of constraints sitting at their limits "
        "changes as the system maneuvers. And a longer horizon makes every problem bigger. "
        "Those are the three questions on the right, and the rest of the talk goes through them "
        "one at a time."))
    text(s, 0.5, 1.85, 4.7, 3.2, [
        "The controller solves a new problem every 0.1 s, from a fresh measurement.",
        "Consecutive problems differ only in the measured state, so the previous solution is a "
        "natural starting point.",
        "How many constraints sit at their limits changes as the system moves, and a longer "
        "horizon makes every problem bigger."], size=17, space_after=14, line=1.12)
    text(s, 5.75, 1.85, 3.8, 0.35, "What we compared", size=14, color=INK_2)
    qs = ["How much does the previous solution help?",
          "Does more saturation mean more work?",
          "How does solve time grow with the horizon?"]
    for i, q in enumerate(qs):
        y = 2.3 + i * 0.95
        badge(s, 5.75, y + 0.05, i + 1)
        text(s, 6.35, y, 3.2, 0.35, AXES[i + 1], size=17, bold=True)
        text(s, 6.35, y + 0.36, 3.2, 0.5, q, size=14, color=INK_2)

    # 3. OCP -> NLP ------------------------------------------------------------------------
    s = new_slide("Each MPC step solves a nonlinear program in the stacked inputs and states", notes=(
        "On the left is the optimal control problem: a terminal cost plus stage costs, the "
        "dynamics, and the state and input constraints. Stacking all inputs and predicted states "
        "into one vector z turns it into a standard nonlinear program: an objective, equality "
        "constraints from the dynamics, and inequality constraints from the limits. Both solver "
        "families work on this same NLP."))
    picture(s, "eq_ocp_to_nlp.png", 0.6, 1.95, w=8.8)
    text(s, 0.5, 4.2, 4.3, 0.35, "Decision variables", size=15, bold=True)
    text(s, 0.5, 4.55, 4.3, 0.6, "z stacks every input and predicted state: 100 variables for N = 20.",
         size=15)
    text(s, 5.2, 4.2, 4.3, 0.35, "Receding horizon", size=15, bold=True)
    text(s, 5.2, 4.55, 4.3, 0.6, "Only u_{0} goes to the plant. The problem is solved again from the "
         "next measurement.", size=15)

    # 4. two methods -------------------------------------------------------------------------
    s = new_slide("Interior point and SQP treat the inequality constraints differently", notes=(
        "Both methods are Newton methods on the KKT conditions. The difference is the "
        "complementarity condition. Interior point relaxes it to s times nu equals mu and drives "
        "mu to zero, so the iterates follow the central path and stay strictly inside the "
        "feasible set until the very end. SQP solves a quadratic program at each step, which "
        "imposes complementarity exactly on a linearization, so its iterates land on the active "
        "constraints. These paths come from a real two-variable problem, not a sketch."))
    picture(s, "diagram_two_methods.png", 0.4, 1.75, w=6.3)
    text(s, 6.95, 1.95, 2.6, 0.35, "Interior point", size=16, bold=True)
    text(s, 6.95, 2.3, 2.6, 1.2, "Replaces ν_{i}c_{i}(z) = 0 with s_{i}ν_{i} = μ and lets μ shrink. "
         "Iterates stay strictly inside.", size=14, line=1.12)
    text(s, 6.95, 3.5, 2.6, 0.35, "SQP", size=16, bold=True)
    text(s, 6.95, 3.85, 2.6, 1.2, "Solves a QP from a linearization at each step. Iterates sit on "
         "the active bounds.", size=14, line=1.12)
    footnote(s, 0.5, 5.0, 9, "Toy problem in two variables. The central path and the SQP steps "
             "are computed, not drawn by hand.", h=0.3)

    # 5. test problem -------------------------------------------------------------------------
    s = new_slide("Test problem: keep a cart-pole upright without leaving the track", notes=(
        "The plant is the cart-pole from Spong, with masses, length and gravity normalized to one. "
        "Four states, one input, and forward Euler with a 0.1 second step. With a horizon of 20 "
        "that is 100 decision variables. The animation is the actual closed loop: the input "
        "saturates and the cart rides its 1 meter limit before the pendulum settles. We ran four "
        "solvers: two library ones, IPOPT and OpenSQP, and two we wrote ourselves following the "
        "textbook methods. When they are run to convergence, all four give the same trajectory."))
    gif = picture(s, "cartpole_mpc.gif", 0.45, 2.0, w=5.6, h=2.30)
    gif.crop_top, gif.crop_bottom = 0.155, 0.13   # hide the GIF's own title and small labels
    text(s, 6.15, 1.8, 3.35, 1.5, [
        "4 states, 1 input",
        "Euler steps, h = 0.1 s",
        "Horizon N = 20",
        "|u| ≤ 3 N,  |q_{1}| ≤ 0.5 rad,  |q_{2}| ≤ 1 m"], size=15, space_after=4)
    table(s, 6.15, 3.45, [0.88, 1.4, 1.12], [
        ["", "Interior point", "SQP"],
        ["Library", "IPOPT", "OpenSQP"],
        ["Ours", "IPM", "SQP"]], size=14, row_h=0.4)
    footnote(s, 0.5, 5.0, 9, "Solved to convergence, all four solvers give the same closed loop "
             "(states agree to within 10^{-6}).", h=0.3)

    # 6. expectations -------------------------------------------------------------------------
    s = new_slide("What we expected", notes=(
        "Going in, the theory pointed one way on each question. SQP should make good use of a warm "
        "start, and interior point should not. Active-set methods, which is how SQP usually "
        "solves its QPs, change one constraint per iteration, so their work should grow with the "
        "number of active constraints, while interior point should not care. And since iteration "
        "counts for both methods depend little on the horizon, the cost of each iteration should "
        "decide which one scales better."))
    axis_cards(s, [
        "SQP converges in a few steps from the previous solution. Interior point takes about as "
        "many steps as from scratch.",
        "Active-set work grows with the number of active constraints. Interior point work "
        "should not.",
        "Iteration counts barely change with the horizon, so the cost of each iteration decides "
        "which method is faster."])

    # 7. warm start: why --------------------------------------------------------------------------
    s = new_slide("Interior point methods are held to their barrier schedule, warm start or not",
                  axis=1, notes=(
        "For SQP, the standard local result applies: close to a regular solution the QP picks "
        "the right active set and the iterates converge superlinearly. Interior point is "
        "different. It needs at least one Newton step for every value of mu, and mu shrinks by a "
        "fixed factor each time. With our settings that is 8 iterations no matter where we start. "
        "On top of that, a point close to the solution is close to the boundary, and the "
        "fraction-to-the-boundary rule only allows short steps there."))
    text(s, 0.5, 1.85, 4.5, 3.25, [
        "**SQP.** Close to a regular solution, the QP finds the right active set and the iterates "
        "converge superlinearly (Theorem 1).",
        "**Interior point.** Each value of μ needs at least one Newton step, so reaching the "
        "tolerance takes at least ln(μ_{0}/ε) / ln(1/σ) iterations from any start (Proposition 2).",
        "With μ_{0} = 0.1, σ = 0.2 and ε = 10^{-6}, that is 8 iterations."],
        size=15, space_after=12, line=1.12)
    picture(s, "diagram_mu_schedule.png", 5.45, 1.8, h=3.25)

    # 8. warm start: result -------------------------------------------------------------------------
    s = new_slide("Warm starts cut SQP to 2 iterations and barely helped interior point", axis=1,
                  notes=(
        "Each point is the median over 39 OCPs along the closed loop, with three noise draws each. "
        "The x-axis is how much noise we added to the shifted warm start. Our IPM needs 9 "
        "iterations whether it is warm-started or cold-started, which is what Proposition 2 "
        "predicts. IPOPT goes from 7 to 6. Our SQP needs 2 iterations with a good warm start. In "
        "wall time, our SQP is 2.2 times faster than our IPM with an exact warm start, and the gap "
        "shrinks to 1.5 times as the warm start gets worse. OpenSQP is quasi-Newton, so it loses "
        "its advantage once the noise reaches about 0.1. IPOPT has the lowest wall time because it "
        "is compiled C++, so we only compare wall time between our two Python solvers."))
    picture(s, "fig_warm_start.png", 0.4, 1.75, h=3.35)
    text(s, 6.35, 1.85, 3.15, 0.75, "2.2×", size=44, bold=True)
    text(s, 6.35, 2.6, 3.15, 0.6, "faster: SQP (ours) vs. IPM (ours), exact warm start",
         size=14, color=INK_2)
    text(s, 6.35, 3.35, 3.15, 1.2, [
        "The gap shrinks to 1.5× at σ = 1.",
        "IPM (ours) took 9 iterations warm and 9 cold."], size=15, space_after=8)
    footnote(s, 6.35, 4.5, 3.15, "Medians over 39 OCPs × 3 noise draws. IPOPT is compiled C++, "
             "so wall time is compared only between our two solvers.", h=0.6)

    # 9. how constrained: why --------------------------------------------------------------------
    s = new_slide("Active-set solvers change one constraint at a time; interior point solvers don't",
                  axis=2, notes=(
        "Inside SQP, all of the inequality handling happens in the QP solver, and most SQP codes "
        "use an active-set QP solver. An active-set solver starts with few constraints active and "
        "adds or drops one per iteration, so it should need roughly one iteration for every "
        "constraint that ends up active. An interior point solver doesn't decide which "
        "constraints are active at all. It handles all of them at once through the barrier, so "
        "its iteration count should stay about the same however constrained the problem is. To "
        "test this we compared QP solvers directly, two from each family, on the QP that SQP "
        "solves at each sampling instant. We varied how constrained the problem is by tightening "
        "the input limit from 3 newtons down to 1.25, which makes the input saturate for more of "
        "the horizon."))
    for x, head, body in (
            (0.5, "Active set",
             "Starts with few constraints active and adds or drops one per iteration: about one "
             "iteration per active constraint. Each iteration updates an existing factorization."),
            (5.15, "Interior point",
             "Handles every constraint at once through the barrier. The iteration count follows "
             "the μ schedule, not how many constraints end up active.")):
        box(s, x, 1.85, 4.35, 2.4)
        text(s, x + 0.25, 2.1, 3.85, 0.4, head, size=18, bold=True)
        text(s, x + 0.25, 2.6, 3.85, 1.5, body, size=15, line=1.12)
    text(s, 0.5, 4.5, 9, 0.6, "We compared QP solvers directly, since inside SQP the QP solver "
         "handles every inequality: 3,360 QPs at N = 20, with the input limit tightened from 3 N "
         "to 1.25 N.", size=15)

    # 10. how constrained: result -----------------------------------------------------------------
    s = new_slide("More active constraints meant more active-set iterations, but barely more time",
                  axis=2, notes=(
        "On the left, iterations per QP against the number of active constraints at the "
        "solution. The two active-set solvers grow almost linearly, as expected: DAQP goes from "
        "1 iteration to 21. The two interior point solvers stay between 7 and 10. On the right is "
        "the wall time for the same solves, and here the difference disappears. DAQP is only 11 "
        "percent slower with 20 active constraints than with none, and the interior point "
        "solvers grow by a similar amount. Each active-set iteration is a cheap update of a "
        "factorization it already has, so at this problem size the setup and the first "
        "factorization dominate. The spread between solvers in the same family, about 2 to 5 "
        "times, is much bigger than the effect of the constraints. So the textbook effect is real "
        "in iteration counts, but it doesn't show up in runtime here."))
    picture(s, "fig_constraints.png", 1.0, 1.7, w=8.0)

    # 11. problem size: why --------------------------------------------------------------------------
    s = new_slide("Iteration counts barely depend on N, so the linear algebra should decide",
                  axis=3, notes=(
        "Every iteration of either method factors a KKT matrix, and that matrix grows linearly "
        "with the horizon. We expected iteration counts to stay roughly flat as N grows, so the "
        "question becomes how the factorization is done. A dense factorization grows like N "
        "cubed. One that exploits the banded structure of the OCP, like IPOPT's sparse solver "
        "or a Riccati recursion, grows like N."))
    text(s, 0.5, 1.85, 4.2, 3.2, [
        "Each iteration factors a KKT matrix whose size grows linearly with N.",
        "We expected iteration counts to stay roughly flat as N grows, for both methods.",
        "Speed at long horizons then depends on how that factorization is done."],
        size=16, space_after=14, line=1.12)
    table(s, 5.1, 1.95, [1.3, 1.25, 1.85], [
        ["Linear algebra", "Cost per iteration", "Solvers"],
        ["Dense", "≈ N^{3}", "IPM (ours), SQP (ours), OpenSQP"],
        ["Sparse", "≈ N", "IPOPT"]], size=14, row_h=0.55)

    # 12. problem size: result (placeholder) -----------------------------------------------------------
    s = new_slide("[Problem size result: write the title once the horizon sweep is in]", axis=3,
                  notes=(
        "[Placeholder. Run exp4_horizon.py, then make_slide_assets.py, and drop "
        "slides_assets/fig_horizon.png onto the gray box. Points to make: how iteration counts "
        "change with N, which solver is fastest at long horizons, and that IPOPT's sparse "
        "factorization makes its wall time grow much more slowly than the dense solvers.]"))
    placeholder(s, 0.8, 1.8, 8.4, 2.95, "Placeholder for slides_assets/fig_horizon.png\n"
                "(run exp4_horizon.py, then make_slide_assets.py)")
    footnote(s, 0.5, 4.9, 9, "IPOPT uses sparse linear algebra and the other three are dense, so "
             "compare IPM (ours) with SQP (ours) for the effect of the method itself.", h=0.3)

    # 13. what we found ---------------------------------------------------------------------------
    s = new_slide("What we found", notes=(
        "To sum up. Warm-starting went as expected: SQP uses the previous solution and interior "
        "point mostly does not. For how constrained the problem is, active-set solvers did need "
        "more iterations as more constraints became active, but at this problem size that "
        "barely changed the runtime. [Problem size: fill in once the horizon sweep is done.]"))
    axis_cards(s, [
        "SQP (ours) needed 2 iterations warm and 3 cold. IPM (ours) needed 9 either way.",
        "DAQP went from 1 to 21 iterations but ran only 11% slower.",
        "[Summarize the horizon sweep here.]"],
        verdicts=["As expected", "Iterations, not time", "[Pending]"])

    # backup ---------------------------------------------------------------------------------------
    s = new_slide("Backup: solver settings", notes=(
        "All four solvers use the same exact derivatives from CasADi and the same 1e-6 tolerance "
        "on the KKT residual. We switched off several IPOPT heuristics so that it behaves like the "
        "textbook method in the paper."))
    table(s, 0.5, 1.8, [1.45, 2.35, 2.25, 2.95], [
        ["Solver", "Hessian", "Line search", "Settings"],
        ["IPOPT", "Exact", "Filter", "Monotone μ from 0.1, extra heuristics off"],
        ["IPM (ours)", "Exact, inertia-corrected", "ℓ_{1} merit, backtracking",
         "μ_{0} = 0.1, σ = 0.2, μ_{0} kept for warm starts"],
        ["OpenSQP", "BFGS from exact Hessian", "Augmented Lagrangian", "Tolerance 10^{-8}"],
        ["SQP (ours)", "Exact, inertia-corrected", "ℓ_{1} merit, backtracking",
         "Primal-dual active-set QP, warm-started"]], size=14, row_h=0.55)
    footnote(s, 0.5, 4.9, 9, "All four use exact derivatives from CasADi and a 10^{-6} tolerance "
             "on the KKT residual.", h=0.3)

    s = new_slide("Backup: QP solvers in the constraint experiment", notes=(
        "We used two compiled solvers from each family so that one solver's implementation "
        "doesn't decide the result. Each QP is the one a real-time SQP solves at that sampling "
        "instant: the OCP linearized at the shifted previous solution, with the Gauss-Newton "
        "Hessian so the QP is convex. Every solver starts from scratch, and each QP was timed "
        "three times with the fastest run kept. All four agreed on the solution to within 1e-4 "
        "on at least 3,346 of the 3,360 QPs."))
    table(s, 0.5, 1.8, [1.5, 1.75, 1.35, 4.4], [
        ["Solver", "Family", "Language", "Notes"],
        ["Clarabel", "Interior point", "Rust", "Sparse"],
        ["PIQP", "Interior point", "C++", "Proximal interior point, sparse backend"],
        ["DAQP", "Active set", "C", "Dual active set, starts with no bounds active"],
        ["quadprog", "Active set", "Fortran", "Goldfarb–Idnani dual active set"]],
        size=14, row_h=0.5)
    footnote(s, 0.5, 4.6, 9, "QP at each sampling instant: linearized at the shifted previous "
             "solution, Gauss–Newton Hessian, no warm start. Wall time is the fastest of 3 runs and "
             "includes each solver's setup.", h=0.5)


if __name__ == "__main__":
    build()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    prs.save(OUT)
    print(f"wrote {OUT} ({len(prs.slides)} slides)")
