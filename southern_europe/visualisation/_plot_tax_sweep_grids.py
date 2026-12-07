"""
Ad-hoc driver: paper figures for the "technology_selection" CO2-tax sweep in
main_italy.py's SCENARIOS -- cost-minimizing at carbon_tax = 175/200/250
EUR/t plus the emissions-minimizing run (scenario order and labels:
figure_style.SCENARIOS; which of them are grid panels: MAP_PANEL_SLUGS,
MACC_PANEL_SLUGS).

  network_map_tax_sweep   2x2 maps of the built network. Colour = sector,
                          shape = capture technology, marker area = the
                          emitter's total annual CO2 emissions, line style =
                          transport mode (neutral grey). Scales shared by all
                          four panels. Scenario (CO2 tax) as a title above
                          each map (as in the MACC sweep), KPIs (% of
                          baseline emissions avoided, Mt/yr captured) in a
                          box in each map's upper-right corner; one shared
                          legend.
  macc_tax_sweep          2x2 MACCs, bars coloured by sector, CO2 tax as a
                          dashed line in each tax panel, shared axes.
  capture_by_technology_tax_sweep
                          captured CO2 per capture technology (rows) for each
                          scenario (panels), bars stacked by sector colour --
                          technology is a position, never a colour.

Each map/MACC panel is also saved on its own (..._tax_sweep_<slug>), and
the hourly CO2 received at Eni S.p.A Casalborsetti (just upstream of
storage) is plotted per scenario (inflow_Eni_SpA_Casalborsetti_<slug>).
Every figure is saved as PNG and PDF (figure_style.save_figure), drawn at
final print size (7.2 in wide).

Reuses ccs_chain_plots._draw_ccs_network_on_ax and
ccs_chain_emitter_cost_ranking._draw_macc_on_ax, the same drawing code as
the single-scenario figures, so the panels are consistent with those.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ccs_chain_plots as m
import ccs_chain_emitter_cost_ranking as cr
import figure_style as fs
import _plot_abatement_cost_vs_fraction as abt

OUT_DIR = Path("ccs_chain_results/scenario_comparison")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SCENARIO_NAME = "technology_selection"

# Fixed x-axis extent (Mt/yr) shared by every MACC panel, so bar widths are
# directly comparable across scenarios. Widened automatically if any panel's
# total capture exceeds it. 16.5 (not 16) so the tick at 16 -- the Ravenna
# injection limit -- is drawn inside the frame.
MACC_XMAX_MT = 16.5
# Annual injection limit of the Ravenna storage site (Mt/yr), drawn as a
# thin dotted vertical line in every MACC panel
STORAGE_INJECTION_LIMIT_MT = 16

# network_map_tax_sweep: scenarios (fs.SCENARIOS slugs) shown as the 2x2 map
# panels a-d; every scenario in fs.SCENARIOS still gets its own standalone map
MAP_PANEL_SLUGS = ["tax175", "tax200", "tax250", "emissions_minC"]
# Display-only arc corrections on the network maps, {slug: [(src, via, dst)]}:
# arc src->via is not drawn, its flow is drawn on src->dst and taken off
# via->dst (see _reroute_arc). Emissions-minimizing: Ponte della Priula sends
# 20.6 kt/yr (18.8 t/h peak) to Pederobba, which passes it on to San Lazzaro,
# next to its 703.6 kt/yr direct arc to San Lazzaro -- an artefact of the 1.5%
# MIP gap, with no physical or economic meaning.
# CO2 tax 250: PAIP's 190 kt/yr go PAIP -> Modena-H -> Herambiente, with
# nothing else passing Modena-H; the direct small PAIP -> Herambiente arc
# (50.0 km, enabled) costs 1.95 instead of 2.38 M EUR/yr annualized capex at
# 23.1 t/h -- also an artefact of the MIP gap. Drawn as the direct arc.
MAP_ARC_REROUTES = {
    "tax250": [("TERMOVALORIZZATORE - PAIP", "Modena-H",
                "HERAMBIENTE S.R.L.  - Termovalorizzatore")],
    "emissions_minC": [("STABILIMENTO DI PONTE DELLA PRIULA",
                        "Cementirossi - Cementeria di Pederobba",
                        "Impianto di Termovalorizzazione di San Lazzaro (PD)")],
}
# macc_tax_sweep: scenarios (fs.SCENARIOS slugs) shown as MACC panels a-c;
# panel d is the cost-of-CO2-avoided scatter (_plot_abatement_cost_vs_fraction)
MACC_PANEL_SLUGS = ["tax175", "tax200", "emissions_minC"]
# MACC drawn light behind a panel's own MACC, {panel slug: background}:
#  - emissions-minimizing: same choice set but every waste-to-energy plant
#    forced to calcium looping (a separate scenario, loaded from its h5)
#  - CO2 tax 200: the CO2 tax 250 run (one of the sweep's own panels)
WASTE_CAL_MACC_SCENARIO = ("technology_selection_wasteCaL", "emissions_minC")
BACKGROUND_MACC_ALPHA = 0.3
BACKGROUND_MACC_NOTES = {"emissions_minC": "if only CaL is available for WtE",
                         "tax200": "CO$_2$ tax 250 €/t"}
# Panel title when the background MACC is a scenario of its own (the light
# CO2-tax 250 run behind the 200 one)
BACKGROUND_PANEL_LABELS = {"tax200": "CO$_2$ tax 200 & 250 €/tCO$_2$"}
# MACC bars: width = captured Mt/yr (x axis stays CO2 captured), height =
# chain cost per tonne AVOIDED (see
# ccs_chain_emitter_cost_ranking.add_avoided_columns), consistent with panel
# d's cost of CO2 avoided
MACC_WIDTH_COL = "captured_annual_t"
MACC_HEIGHT_COL = "total_eur_per_t_avoided"

# --- 2x2 map layout (inches) ---
MAP_LEFT_IN, MAP_RIGHT_IN, MAP_COL_GAP_IN = 0.36, 0.04, 0.10
TOP_IN = 0.22         # margin above the top row: room for the scenario titles
ROW_GAP_IN = 0.24     # room for the bottom row's scenario titles
XTICK_IN = 0.17       # longitude tick labels under the bottom row
LEGEND_IN = 1.0


def _load_panel_data():
    """Resolves each scenario to its h5 and pre-loads everything the figures
    need from it, so each h5 is only read once."""
    nodes_gdf = m.gpd.read_file(m.GIS_NODES)
    panels = []
    for letter, (slug, objective, carbon_tax, label) in zip(fs.PANEL_LETTERS, fs.SCENARIOS):
        h5_path = m.find_run_h5(SCENARIO_NAME, objective, carbon_tax=carbon_tax)
        built_arcs = m.attach_route_geometries(m.load_built_arcs(h5_path), nodes_gdf)
        ccs_df = m.load_ccs_status(h5_path)
        macc_df, storage_node = cr.build_emitter_cost_table(h5_path)
        macc_df = cr.add_avoided_columns(macc_df, h5_path)
        summary = m.load_summary(h5_path)
        real_df = m.real_emitters_df(ccs_df)
        panels.append({
            "letter": letter, "label": label, "slug": slug, "carbon_tax": carbon_tax,
            "h5_path": h5_path, "built_arcs": built_arcs, "ccs_df": ccs_df, "real_df": real_df,
            "summary": summary, "macc_df": macc_df, "storage_node": storage_node,
            "captured_mt": real_df["captured_annual"].sum() / 1e6,
            "avoided": m.fraction_avoided(summary["emissions_pos"]),
        })
        print(f"Loaded {label!r} ({SCENARIO_NAME}, {objective}, carbon_tax={carbon_tax}) <- {h5_path}")
    return nodes_gdf, panels


def _panel_title(ax, panel, *, y=1.03):
    """'a  CO2 tax 150 €/t' above a panel: bold letter, plain scenario label."""
    ax.text(0.0, y, panel["letter"], transform=ax.transAxes, ha="left", va="bottom",
            fontsize=fs.PANEL_TITLE_SIZE + 0.5, fontweight="bold", color=fs.INK_PRIMARY)
    # offset in points, so the gap after the letter is the same at any panel width
    ax.annotate(panel["label"], xy=(0.0, y), xycoords="axes fraction", xytext=(8.5, 0),
                textcoords="offset points", ha="left", va="bottom",
                fontsize=fs.PANEL_TITLE_SIZE, color=fs.INK_PRIMARY)


# ============================================================
# Network maps
# ============================================================
def _map_grid_axes():
    """2x2 map axes placed in inches so every panel has the exact
    equal-aspect height of MAP_BOUNDS (no dead space), plus the legend band."""
    lon = m.MAP_BOUNDS["maxx"] - m.MAP_BOUNDS["minx"]
    lat = m.MAP_BOUNDS["maxy"] - m.MAP_BOUNDS["miny"]
    W = fs.FULL_WIDTH_IN
    pw = (W - MAP_LEFT_IN - MAP_RIGHT_IN - MAP_COL_GAP_IN) / 2
    ph = pw * lat / lon
    H = TOP_IN + ph + ROW_GAP_IN + ph + XTICK_IN + LEGEND_IN
    fig = plt.figure(figsize=(W, H))
    axes = np.empty((2, 2), dtype=object)
    for r in range(2):
        top = TOP_IN + r * (ph + ROW_GAP_IN)
        for c in range(2):
            left = MAP_LEFT_IN + c * (pw + MAP_COL_GAP_IN)
            axes[r, c] = fig.add_axes([left / W, 1 - (top + ph) / H, pw / W, ph / H])
    legend_box = (MAP_LEFT_IN / W, 0.0, 1 - (MAP_LEFT_IN + MAP_RIGHT_IN) / W, (LEGEND_IN - 0.08) / H)
    return fig, axes, legend_box


def _map_note(ax, panel, *, size: float = fs.PANEL_TITLE_SIZE, title_inside: bool = True):
    """Note in the map's upper-left corner (outside Italy, plain white):
    bold panel letter + scenario (CO2 tax). The KPIs -- % of baseline
    emissions avoided (fraction_avoided) and Mt/yr captured -- go in a
    black-framed box in the upper-right corner. With title_inside=False
    only the KPI box is drawn (the title goes above the map, _panel_title)."""
    if not title_inside:
        m.kpi_box(ax, panel["avoided"], panel["captured_mt"], fontsize=size - 1.0)
        return
    backing = dict(facecolor=fs.SURFACE, edgecolor="none", pad=0.4, alpha=0.7)
    ax.annotate(panel["letter"], xy=(0, 1), xycoords="axes fraction", xytext=(3.5, -3),
                textcoords="offset points", ha="left", va="top", fontsize=size + 0.5,
                fontweight="bold", color=fs.INK_PRIMARY, zorder=30, bbox=backing)
    ax.annotate(panel["label"], xy=(0, 1), xycoords="axes fraction", xytext=(3.5 + size * 1.25, -3),
                textcoords="offset points", ha="left", va="top", fontsize=size,
                color=fs.INK_PRIMARY, zorder=30, bbox=backing)
    m.kpi_box(ax, panel["avoided"], panel["captured_mt"], fontsize=size - 1.0)


def _reroute_arc(built_arcs: pd.DataFrame, src: str, via: str, dst: str, nodes_gdf) -> pd.DataFrame:
    """Display-only: drops arc src->via and draws its flow on src->dst
    instead, taking the same amount off via->dst. The flow from src and the
    flow into dst stay the same, only the detour through via is removed.
    Shifts both total_flow (t/yr) and peak_flow (t/h, the line width).
    If src->dst was not built, it is added (same network type as src->via,
    on its route geometry); via->dst is dropped if no flow is left on it."""
    arcs = built_arcs.copy()
    pair = lambda a, b: (arcs["from"] == a) & (arcs["to"] == b)
    detour, direct, onward = pair(src, via), pair(src, dst), pair(via, dst)
    if not (detour.sum() == onward.sum() == 1 and direct.sum() <= 1):
        print(f"Warning: reroute {src} -> {via} -> {dst} skipped: arcs not built as expected")
        return built_arcs
    moved = arcs.loc[detour, ["total_flow", "peak_flow"]].iloc[0]
    if not direct.any():
        new_arc = arcs.loc[detour].copy()
        new_arc["to"] = dst
        new_arc[["total_flow", "peak_flow", "size"]] = 0.0
        new_arc = m.attach_route_geometries(new_arc.drop(columns="geometry"), nodes_gdf)
        arcs = pd.concat([arcs, new_arc], ignore_index=True)
        detour, direct, onward = pair(src, via), pair(src, dst), pair(via, dst)
    for col in ("total_flow", "peak_flow"):
        arcs.loc[direct, col] += moved[col]
        arcs.loc[onward, col] -= moved[col]
    arcs.loc[direct, "size"] = arcs.loc[direct, ["size", "peak_flow"]].max(axis=1)
    print(f"Map: {src} -> {via} drawn as part of {src} -> {dst} ({moved['total_flow']:,.0f} t/yr)")
    drop = detour | (onward & (arcs["total_flow"] <= 1e-6 * moved["total_flow"]))
    return arcs[~drop].reset_index(drop=True)


def _map_arcs(panel, nodes_gdf) -> pd.DataFrame:
    """The panel's built arcs as drawn on the maps (MAP_ARC_REROUTES applied)."""
    arcs = panel["built_arcs"]
    for src, via, dst in MAP_ARC_REROUTES.get(panel["slug"], []):
        arcs = _reroute_arc(arcs, src, via, dst, nodes_gdf)
    return arcs


def plot_tax_sweep_maps(nodes_gdf, panels):
    italy = m.gpd.read_file(m.ITALY_SHP)
    panels = [{**p, "built_arcs": _map_arcs(p, nodes_gdf)} for p in panels]
    # shared scales across all panels (grid and standalone maps): line width
    # (peak flow) and marker area (emissions)
    ref = m.reference_capacity(*[p["built_arcs"] for p in panels])
    e_ref = m.emission_reference(*[p["real_df"] for p in panels])

    grid_panels = [{**p, "letter": letter} for letter, slug in zip(fs.PANEL_LETTERS, MAP_PANEL_SLUGS)
                   for p in panels if p["slug"] == slug]
    fig, axes, (lx, ly, lw, lh) = _map_grid_axes()
    for (r, c), panel in zip([(0, 0), (0, 1), (1, 0), (1, 1)], grid_panels):
        ax = axes[r, c]
        m.setup_base_map(ax, italy, lon_labels=(r == 1), lat_labels=(c == 0))
        m._draw_ccs_network_on_ax(ax, panel["built_arcs"], nodes_gdf, panel["ccs_df"], ref,
                                  emission_ref_t=e_ref, s_range=m.EMITTER_S_RANGE_PANEL)
        _map_note(ax, panel, size=fs.PANEL_TITLE_SIZE - 0.5, title_inside=False)
        _panel_title(ax, panel)   # above the map, as in the MACC sweep

    all_real = pd.concat([p["real_df"] for p in grid_panels], ignore_index=True)
    modes = set().union(*[set(p["built_arcs"]["mode"]) for p in panels])
    legend_ax = fig.add_axes([lx, ly, lw, lh])
    legend_ax.axis("off")
    _sweep_legend(legend_ax, all_real, modes, e_ref)
    fs.save_figure(fig, OUT_DIR / "network_map_tax_sweep")
    plt.close(fig)

    # --- one figure per scenario (same scales as the grid) ---
    for panel in panels:
        fig, ax, lax = m.map_figure(legend_in=1.0, top_in=0.04)
        m.setup_base_map(ax, italy)
        m._draw_ccs_network_on_ax(ax, panel["built_arcs"], nodes_gdf, panel["ccs_df"], ref,
                                  emission_ref_t=e_ref, s_range=m.EMITTER_S_RANGE_FULL)
        _map_note(ax, panel, size=fs.PANEL_TITLE_SIZE + 1)
        m.add_map_legend(lax, panel["real_df"], modes=modes, emission_ref_t=e_ref,
                         s_range=m.EMITTER_S_RANGE_FULL)
        fs.save_figure(fig, OUT_DIR / f"network_map_tax_sweep_{panel['slug']}")
        plt.close(fig)


def _sweep_legend(lax, all_real, modes, e_ref):
    """Shared map legend: Sector (3x2) over Capture technology (3x2) on the
    left; Transport over Infrastructure in the middle; marker-size key
    (annual CO2 emissions, same area function as the panels) on the right."""
    sectors = m._present_sectors(all_real)
    fams = m._present_families(all_real)
    has_no = bool((~all_real["ccs_installed"]).any())
    size_keys = fs.size_handles(e_ref, lambda v: m.emitter_area(v, e_ref, m.EMITTER_S_RANGE_PANEL))
    blocks = [
        ("Sector (colour)", fs.sector_handles(sectors), 3, (0.0, 1.0), {}),
        ("Capture technology (shape)", fs.technology_handles(fams, include_no_capture=has_no), 3,
         (0.0, 0.47), {}),
        ("Transport", fs.mode_handles(modes), 1, (0.565, 1.0), {}),
        ("Infrastructure", fs.node_handles(), 1, (0.565, 0.47), {}),
        ("Annual CO$_2$ emissions (size)", size_keys, 1, (0.78, 1.0), {"labelspacing": 0.7}),
    ]
    for title, handles, ncol, (x, y), kw in blocks:
        leg = fs.legend_block(lax, handles, title, loc="upper left", bbox=(x, y), ncol=ncol,
                              bbox_transform=lax.transAxes, columnspacing=0.9, **kw)
        lax.add_artist(leg)


# ============================================================
# MACCs
# ============================================================
def _macc_limits(panels):
    max_capture_mt = max(p["macc_df"][MACC_WIDTH_COL].sum() / 1e6 for p in panels)
    if max_capture_mt > MACC_XMAX_MT:
        print(f"Warning: max capture {max_capture_mt:.2f} Mt/yr exceeds MACC_XMAX_MT={MACC_XMAX_MT}; widening x-axis")
    x_max = max(MACC_XMAX_MT, max_capture_mt)
    # shared y: tallest bar or tax line + 10% headroom, rounded up to 50 €/t
    max_cost = max(max(p["macc_df"][MACC_HEIGHT_COL].max(), p["carbon_tax"] or 0) for p in panels)
    y_max = np.ceil(max_cost * 1.1 / 50) * 50
    return x_max, y_max


def _draw_macc_panel(ax, panel, x_max, y_max):
    """One scenario's MACC on ax: sector-coloured bars, dashed CO2-tax line
    (direct-labelled) in tax panels. Returns the legend handles."""
    handles = cr._draw_macc_on_ax(ax, panel["macc_df"], annotate_fertilizers=False,
                                  width_col=MACC_WIDTH_COL, height_col=MACC_HEIGHT_COL,
                                  carbon_tax=panel["carbon_tax"])
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)
    ax.set_yticks(np.arange(0, y_max + 1, 50))
    ax.axvline(STORAGE_INJECTION_LIMIT_MT, color=fs.INK_SECONDARY, linestyle=(0, (1, 1.5)),
               linewidth=0.7, zorder=4)
    if panel["carbon_tax"] is not None:
        # left end: the cheapest bars sit far below the tax, so the label never
        # collides with a bar (the right end is where bars approach the tax)
        ax.text(x_max * 0.012, panel["carbon_tax"] + y_max * 0.015, "CO$_2$ tax",
                ha="left", va="bottom", fontsize=fs.TICK_SIZE, color=fs.INK_PRIMARY, zorder=6,
                bbox=dict(facecolor=fs.SURFACE, edgecolor="none", pad=0.6))
    return handles


def _draw_background_macc(ax, background, note, y_max):
    """A background scenario's MACC (see BACKGROUND_MACC_NOTES), light and
    behind the panel's own MACC (only where it extends beyond / above the
    main bars is it visible), with `note` pointing at its tail. Bars taller
    than y_max are clipped by the axis limits."""
    df = background["macc_df"]
    cr._draw_macc_on_ax(ax, df, annotate_fertilizers=False, alpha=BACKGROUND_MACC_ALPHA, zorder=2,
                        width_col=MACC_WIDTH_COL, height_col=MACC_HEIGHT_COL)
    if background["carbon_tax"] is not None:
        # the background run's own CO2 tax, as light as its bars
        ax.axhline(background["carbon_tax"], color=fs.INK_PRIMARY, linestyle=(0, (4, 2)), linewidth=0.8,
                   alpha=BACKGROUND_MACC_ALPHA, zorder=2.5)
        # direct label, same place/style as the panel's own tax label, as light as the line
        ax.text(0.012, background["carbon_tax"] + y_max * 0.015, "CO$_2$ tax", transform=ax.get_yaxis_transform(),
                ha="left", va="bottom", fontsize=fs.TICK_SIZE, color=fs.INK_PRIMARY,
                alpha=BACKGROUND_MACC_ALPHA, zorder=2.5)
    plot_df = df.sort_values(MACC_HEIGHT_COL).reset_index(drop=True)
    x_right = plot_df[MACC_WIDTH_COL].cumsum().to_numpy() / 1e6
    note_node, note_sector = background.get("note_node"), background.get("note_sector")
    if note_node is not None:
        # point at the top centre of that emitter's bar
        i = int(plot_df.index[plot_df["node"] == note_node][0])
        x_target = x_right[i] - plot_df[MACC_WIDTH_COL].iloc[i] / 2e6
    elif note_sector is not None:
        # point at the top centre of the last (most expensive) bar of that sector
        i = int(plot_df.index[plot_df["sector"] == note_sector][-1])
        x_target = x_right[i] - plot_df[MACC_WIDTH_COL].iloc[i] / 2e6
    else:
        # point at the part of the curve sticking out to the right of the main MACC
        x_target = x_right[-1] - 0.6
        i = int(np.searchsorted(x_right, x_target))
    y_target = min(plot_df[MACC_HEIGHT_COL].iloc[i], y_max)
    ax.annotate(note,
                xy=(x_target, y_target), xycoords="data",
                xytext=(x_target - 2.0, y_max * 0.94), textcoords="data", ha="right", va="center",
                fontsize=fs.TICK_SIZE, color=fs.INK_SECONDARY, zorder=6,
                arrowprops=dict(arrowstyle="-", color=fs.INK_SECONDARY, lw=0.5, shrinkA=1, shrinkB=1))


def plot_tax_sweep_macc(panels, backgrounds, abatement_res):
    """2x2 grid: a/b/c = MACCs of the panels whose slug is in MACC_PANEL_SLUGS
    (CO2 tax 175 and 200 €/t, emissions-minimizing), each with its
    background MACC (backgrounds, {panel slug: background}) drawn light
    behind it -- the CO2 tax 250 run behind 200, the waste-CaL-only scenario
    behind emissions-minimizing; d = cost of CO2 avoided vs % of baseline
    emissions avoided (_plot_abatement_cost_vs_fraction)."""
    macc_panels = [p for slug in MACC_PANEL_SLUGS for p in panels if p["slug"] == slug]
    # x covers the background MACCs too (they capture more); y only the panels'
    # own MACCs -- the waste-CaL background's last few tiny emitters cost up to
    # ~1,750 €/t and would flatten everything else, so its tail is clipped at the top
    x_max = _macc_limits(macc_panels + list(backgrounds.values()))[0]
    y_max = _macc_limits(macc_panels)[1]
    # keep a background run's tax line (e.g. the grey 250 €/t one behind tax 200)
    # and its label inside the frame, not on it
    bg_tax = max((b["carbon_tax"] or 0) for b in backgrounds.values()) if backgrounds else 0
    y_max = max(y_max, np.ceil(bg_tax * 1.1 / 50) * 50)
    fig, axes = plt.subplots(2, 2, figsize=(fs.FULL_WIDTH_IN, 4.4))
    for letter, ax, panel in zip(fs.PANEL_LETTERS, axes.flat, macc_panels):
        if panel["slug"] in backgrounds:
            _draw_background_macc(ax, backgrounds[panel["slug"]], BACKGROUND_MACC_NOTES[panel["slug"]], y_max)
        _draw_macc_panel(ax, panel, x_max, y_max)
        _panel_title(ax, {**panel, "letter": letter,
                          "label": BACKGROUND_PANEL_LABELS.get(panel["slug"], panel["label"])})
        ax.set_xlabel(fs.CAPTURED_LABEL)
    # injection-limit label once, in panel a, where nothing is drawn right of
    # the bars
    axes[0, 0].text(STORAGE_INJECTION_LIMIT_MT - 0.15, y_max * 0.03, "Ravenna injection limit",
                    rotation=90, ha="right", va="bottom", fontsize=fs.TICK_SIZE - 0.5,
                    color=fs.INK_SECONDARY, zorder=6,
                    bbox=dict(facecolor=fs.SURFACE, edgecolor="none", pad=0.4))
    axes[0, 0].set_xlabel("")
    axes[0, 0].tick_params(labelbottom=False)   # shares its x-axis with c below
    axes[0, 1].tick_params(labelleft=False)     # shares its y-axis with a
    for ax in axes[:, 0]:
        ax.set_ylabel(fs.COST_LABEL)

    ax_d = axes[1, 1]
    abt.draw_abatement_on_ax(ax_d, abatement_res)
    _panel_title(ax_d, {"letter": fs.PANEL_LETTERS[3], "label": "Cost of CO$_2$ avoided per scenario"})

    all_macc = pd.concat([p["macc_df"] for p in macc_panels + list(backgrounds.values())], ignore_index=True)
    # no CO2-tax entry: the tax lines are direct-labelled in the panels
    handles = cr.sector_patch_handles(all_macc)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.0), ncol=len(handles),
               frameon=False, handlelength=1.3, handletextpad=0.45, columnspacing=1.1)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.95, bottom=0.17, hspace=0.42, wspace=0.28)
    fs.save_figure(fig, OUT_DIR / "macc_tax_sweep")
    plt.close(fig)

    # --- one figure per scenario, same shared axis limits as the grid ---
    for panel in panels:
        fig, ax = plt.subplots(figsize=(fs.FULL_WIDTH_IN, 2.9))
        if panel["slug"] in backgrounds:
            _draw_background_macc(ax, backgrounds[panel["slug"]], BACKGROUND_MACC_NOTES[panel["slug"]], y_max)
        handles = _draw_macc_panel(ax, panel, x_max, y_max)
        _panel_title(ax, {**panel, "label": BACKGROUND_PANEL_LABELS.get(panel["slug"], panel["label"])}
                     if panel["slug"] in backgrounds else panel)
        ax.set_xlabel(fs.CAPTURED_LABEL)
        ax.set_ylabel(fs.COST_LABEL)
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False,
                  title="Sector", alignment="left")
        fig.tight_layout()
        fs.save_figure(fig, OUT_DIR / f"macc_tax_sweep_{panel['slug']}")
        plt.close(fig)


# ============================================================
# Captured CO2 by capture technology
# ============================================================
def capture_by_technology_table(panels) -> pd.DataFrame:
    """Mt/yr captured per (scenario, capture technology, sector), from every
    capture-classified technology row of load_ccs_status -- its own family
    and its own captured tonnes, so the totals reconcile exactly with the
    maps' real_emitters_df sums (see _real_emitter_rows' docstring)."""
    rows = []
    for p in panels:
        df = p["ccs_df"]
        if df.empty:
            continue
        for _, r in df.iterrows():
            rows.append({"scenario": p["slug"], "family": r["family"],
                         "sector": m._row_sector(r), "captured_mt": r["captured_annual"] / 1e6})
    out = pd.DataFrame(rows).groupby(["scenario", "family", "sector"], as_index=False)["captured_mt"].sum()
    for p in panels:  # sanity: same total as the maps
        tot = out.loc[out["scenario"] == p["slug"], "captured_mt"].sum()
        assert abs(tot - p["captured_mt"]) < 1e-6, (p["slug"], tot, p["captured_mt"])
    return out


def plot_capture_by_technology(panels):
    table = capture_by_technology_table(panels)
    table.to_csv(OUT_DIR / "capture_by_technology_tax_sweep.csv", index=False)
    print(f"Saved: {OUT_DIR / 'capture_by_technology_tax_sweep.csv'}")

    families = list(fs.FAMILY_ORDER)
    y = np.arange(len(families))[::-1]
    totals = table.groupby(["scenario", "family"])["captured_mt"].sum()
    x_max = np.ceil(totals.max() * 1.22 / 2) * 2

    fig, axes = plt.subplots(1, len(panels), figsize=(fs.FULL_WIDTH_IN, 2.05), sharey=True)
    for ax, panel in zip(axes, panels):
        sub = table[table["scenario"] == panel["slug"]]
        left = np.zeros(len(families))
        for sector in fs.SECTOR_ORDER:
            vals = np.array([sub.loc[(sub["family"] == f) & (sub["sector"] == sector), "captured_mt"].sum()
                             for f in families])
            if vals.sum() <= 0:
                continue
            ax.barh(y, vals, left=left, height=0.62, color=fs.SECTOR_COLORS[sector],
                    edgecolor=fs.SURFACE, linewidth=0.4, zorder=3)
            left += vals
        for yi, tot in zip(y, left):
            if tot > 0:
                ax.text(tot + x_max * 0.02, yi, f"{tot:.1f}" if tot >= 0.05 else "<0.1", va="center",
                        ha="left", fontsize=fs.TICK_SIZE, color=fs.INK_PRIMARY)
        ax.set_xlim(0, x_max)
        cr.style_value_axes(ax, grid_axis="x")
        ax.tick_params(axis="y", length=0)
        _panel_title(ax, panel, y=1.04)

    # technology labels with the same shape glyph as the maps (shape only)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([fs.FAMILY_SHORT_LABELS[f] for f in families])
    axes[0].tick_params(axis="y", pad=11)
    for yi, f in zip(y, families):
        axes[0].scatter(-0.075, yi, marker=fs.FAMILY_MARKERS[f], s=16 * fs.FAMILY_MARKER_SCALE[f],
                        facecolors=fs.TECH_GLYPH_FACE, edgecolors=fs.MARK_EDGE, linewidths=0.6,
                        transform=axes[0].get_yaxis_transform(), clip_on=False, zorder=5)
    axes[0].set_ylim(-0.6, len(families) - 0.4)
    fig.supxlabel("CO$_2$ captured (Mt/y)", fontsize=fs.LABEL_SIZE, y=0.125)
    fig.legend(handles=fs.sector_handles(set(table["sector"]), kind="patch"), loc="lower center",
               bbox_to_anchor=(0.56, 0.0), ncol=6, frameon=False, handlelength=1.2, handletextpad=0.4,
               columnspacing=1.0)
    fig.subplots_adjust(left=0.17, right=0.985, top=0.88, bottom=0.27, wspace=0.12)
    fs.save_figure(fig, OUT_DIR / "capture_by_technology_tax_sweep")
    plt.close(fig)


# ============================================================
# Hourly CO2 received upstream of storage, per scenario
# ============================================================
INFLOW_NODE = "Eni S.p.A Casalborsetti"


def plot_inflow_per_scenario(panels, node_name: str = INFLOW_NODE):
    """ccs_chain_plots.plot_node_inflow for each scenario, written to
    OUT_DIR as inflow_<node>_<slug>.{png,pdf}."""
    saved = (m.OUT_DIR, m.FIG_TAG)
    try:
        m.OUT_DIR = OUT_DIR
        for panel in panels:
            m.FIG_TAG = panel["slug"]
            m.plot_node_inflow(panel["h5_path"], node_name=node_name)
    finally:
        m.OUT_DIR, m.FIG_TAG = saved


def _load_background_maccs(panels):
    """{panel slug: MACC data drawn light behind that panel's MACC} (see
    BACKGROUND_MACC_NOTES)."""
    scenario_name, objective = WASTE_CAL_MACC_SCENARIO
    h5_path = m.find_run_h5(scenario_name, objective)
    macc_df, _ = cr.build_emitter_cost_table(h5_path)
    macc_df = cr.add_avoided_columns(macc_df, h5_path)
    print(f"Loaded background MACC ({scenario_name}, {objective}) <- {h5_path}")
    tax250 = next(p for p in panels if p["slug"] == "tax250")
    return {"emissions_minC": {"macc_df": macc_df, "carbon_tax": None,
                               "note_node": "TERMOVALORIZZATORE DI BRESCIA"},
            "tax200": {"macc_df": tax250["macc_df"], "carbon_tax": tax250["carbon_tax"],
                       "note_sector": "Waste"}}


def main():
    nodes_gdf, panels = _load_panel_data()
    plot_tax_sweep_maps(nodes_gdf, panels)
    plot_tax_sweep_macc(panels, _load_background_maccs(panels), abt.collect())
    plot_capture_by_technology(panels)
    plot_inflow_per_scenario(panels)


if __name__ == "__main__":
    main()
