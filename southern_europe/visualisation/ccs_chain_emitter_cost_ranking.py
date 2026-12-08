"""
Ranks every CO2-capturing emitter (technology, really - see below) in a solved
main_italy.py case study by its total levelized cost per tonne of CO2
(capture + transport + storage), and plots it as a horizontal ranking bar
chart.

One row per genuinely distinct real-world emitter, not per (node, technology)
row main_italy.py's design exposes - a node can host more than one real
emitter (e.g. "Piacenza" genuinely runs both a CementEmitter and a
WasteToEnergyEmitter, confirmed against node_metrics_paper.xlsx's per-node
sector list), but a node offering more than one CANDIDATE capture technology
for the SAME plant (e.g. every cement node's MEA-retrofit vs CementHybridCCS
choice) is one emitter, not two - see _keep_real_emitters, which MERGES
(sums captured tonnes and cost, never drops either candidate's numbers) the
candidates per real sector into one bar. Rows are labelled "<node> (<sector>)"
when a node has more than one real emitter.

Capture cost is each technology's own capture cost (capex + opex + its own
electricity/heat draw, attributed via that technology's own consumption
series x the node's import price - exact, since it uses only that
technology's own operation dataset, not the node's total import) divided by
its own annual captured CO2. This deliberately excludes any electricity/heat
also drawn at that node by a network passing through it (pipeline
compression/pumping power) - that portion is transport cost, see below.

FertilizerSMREmitter (FertilizersSMR sector, family "direct_capture" - see
classify_capture_family in ccs_chain_plots.py) has no separate CCS retrofit
component at all: it directly outputs CO2captured as one of its own base
output carriers. Its capture cost is therefore its own capex_tot/opex_* (the
whole technology, same convention as CementHybridCCS/WasteCaL_CCS) plus its
own electricity input draw (its only input carrier - see
ELEC_INPUT_KEY_BY_FAMILY) - both read via the same per-technology operation
dataset as every other family, so pipeline compression power at its node is
excluded exactly the same way (it is a separate node-level
network_consumption/compressor_input entry, never part of any technology's
own operation dataset).

Storage cost is the single storage site's total annual cost (capex + opex +
its own electricity/heat draw, net of any network-consumption draw at that
node - see transport, below) divided by total annual tonnes stored - a flat
€/t added to every emitter, since storage is a shared, non-allocable
resource.

Temporary storage cost (constant_injection scenarios only - the temporary CO2
buffer storage main_italy.py adds at a scenario's "temporary_storage_nodes")
is that storage's annual capex + fixed opex, allocated to each emitter by its
share of the system's total annual captured CO2:
    temporary storage cost x (emitter's annual captured CO2) / (total annual captured CO2)
divided by the emitter's own annual captured tonnes. Like storage, this ends
up as one flat €/t across emitters. It is reported in its own
temporary_storage_eur_per_t column (only present for these runs) and
included in total_eur_per_t.

Transport cost is allocated by CAPACITY SHARE, not by flow share: for every
arc on an emitter's path to the storage node, the emitter pays
    arc's annual cost x (emitter's own max captured CO2, t/h) / (arc's built size, t/h)
i.e. a 15 t/h emitter on a 150 t/h pipeline pays 10% of that arc's annual
cost; on a 15 t/h pipeline it pays 100%. An arc's annual cost is its
capex + opex, PLUS the electricity/heat cost of the network flowing along it
- pipeline pumping/compression power is a per-arc send/receive consumption
(operation/networks/.../consumption_send<carrier> and
consumption_receive<carrier>, priced at the sending/receiving node's own
import price - see genericNetworks/fluid.py's _define_energyconsumption_arc)
that would otherwise fall through the cracks: it isn't any technology's own
draw (excluded from capture above) and, except at the storage node, isn't
counted in any node-level total this module reads either. This is summed
over every arc on the emitter's path (not just the first arc out of its
node) and then divided by the emitter's own annual captured tonnes. Two
emitters with identical paths and capture technology therefore end up with
different €/t if one runs at a lower load factor (same nameplate share of
the pipeline cost, spread over fewer actual tonnes) - which is the point: a
poorly-utilized reservation costs more per tonne, same as an oversized
capture unit does.

Every arc's raw shares (across all the emitters that cross it) are then
renormalized to sum to at most 100% - see the "renormalized per arc" block in
build_emitter_cost_table. Raw min(1, own_peak/arc_size) shares are each
emitter's claim in isolation; on a trunk arc built smaller than the SUM of
its users' peaks (the normal case, since real peaks rarely coincide and
that's exactly why sharing a pipeline is worthwhile), those raw claims sum
to well over 100% of the arc's actual cost - e.g. the final trunk into the
storage node is typically shared by dozens of emitters whose raw claims can
sum to 150-180%. Left unnormalized, every emitter on such an arc is charged
as if it had that arc mostly to itself, and the arc's cost gets collected
more than once over across its users. Arcs used by only one emitter, or
whose raw claims already sum under 100%, are unaffected (normalization
factor is 1).

Output:
  - emitter_cost_ranking.png  (ranked stacked-bar chart)
  - emitter_cost_ranking.csv  (per-emitter table backing the chart)
"""

import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

import figure_style as fs
from ccs_chain_plots import (
    classify_capture_family,
    captured_co2_operation_key,
    FAMILY_LABELS,
    ELEC_INPUT_KEY_BY_FAMILY,
    HEAT_INPUT_KEY_BY_FAMILY,
    INK_PRIMARY,
    INK_SECONDARY,
    GRIDLINE,
    SURFACE,
    STAGE_COLORS_NEUTRAL,
    save_figure,
    is_temporary_storage,
    _load_node_sectors,
    sector_display_label,
    load_baseline_emissions_by_emitter,
)

# ============================================================
# Paths
# ============================================================
# Point this at whichever solved case study you want to rank. Defaults to the
# most recently solved "mea" scenario run under Results_CCSchainOptimization/.
RESULTS_H5 = Path(
    "../Results_CCSchainOptimization/mea/20260820183756_emissions_minC_mea-1/optimization_results.h5"
)
OUT_DIR = Path(__file__).resolve().parent

# Appended to every figure/table file name, e.g. the scenario's run key set by
# the _run_* drivers, so the files stay unique once copied out of their
# scenario folder (e.g. into the paper)
FIG_TAG = ""


def out_path(name: str, ext: str = "png") -> Path:
    """OUT_DIR/<name>_<FIG_TAG>.<ext> (no suffix while FIG_TAG is empty)."""
    return OUT_DIR / f"{name}{'_' + FIG_TAG if FIG_TAG else ''}.{ext}"

# Chain stages are not sectors -> neutral greys (colour is reserved for sector)
STAGE_COLORS = dict(STAGE_COLORS_NEUTRAL)

SECTOR_ORDER = ["Cement", "Waste", "Refining", "Lime", "FertilizersCombustion", "FertilizersSMR", "Other"]
# Sector colours come from figure_style.SECTOR_COLORS -- the same colours as
# every map. FertilizersCombustion and FertilizersSMR are two technologies at
# the SAME physical fertilizer complex (Ferrara) -> one colour ("Fertilizers");
# per-bar annotations (FERTILIZER_BAR_NOTE) carry the SMR-vs-not distinction.
SECTOR_COLORS = {s: fs.sector_color(s) for s in SECTOR_ORDER}
# Legend label: the two fertilizer sectors share one "Fertilizers" entry.
SECTOR_LEGEND_LABEL = {s: fs.sector_label(s) for s in SECTOR_ORDER}
# Per-bar annotation clarifying WHICH fertilizer technology a bar is, since
# color no longer does (see above) -- keyed by the `sector` column value.
FERTILIZER_BAR_NOTE = {
    "FertilizersSMR": "SMR only",
    "FertilizersCombustion": "Non-SMR emissions",
}

# (capacity_factor is still exported in the CSV; it is no longer drawn on the MACC)


def _sector_from_tech(tech_name: str) -> str:
    t = tech_name.lower()
    if "cement" in t:
        return "Cement"
    if "waste" in t:
        return "Waste"
    if "refin" in t:
        return "Refining"
    if "lime" in t:
        return "Lime"
    # Check "smr" before the generic "fertilizer" substring -- both
    # FertilizerCombustionEmitter and FertilizerSMREmitter contain
    # "fertilizer", so SMR must be matched first to not fall through.
    if "smr" in t:
        return "FertilizersSMR"
    if "fertilizer" in t:
        return "FertilizersCombustion"
    return "Other"


def _merge_candidate_group(group: list[tuple[str, dict]]) -> tuple[str, dict]:
    """
    Merges one real emitter's candidate-technology entries (see
    _keep_real_emitters) into a single MACC bar: captured_annual_t and
    max_captured_t_h are SUMMED (every candidate's reported tonnes are real
    in the solved instance -- see _keep_real_emitters), capture_eur_per_t is
    re-derived as the tonnage-weighted average (total capture cost / total
    captured tonnes), and family/sector/tech are taken from whichever
    candidate captured the most (the dominant one, for labeling/coloring).
    Summing max_captured_t_h is an upper-bound approximation when a plant's
    two technologies don't peak in the same hour (they still draw on the
    same outgoing pipeline, so a shared, conservative capacity-share number
    is preferable to picking just one candidate's peak) -- consistent with
    the rest of this module's transport allocation already being a
    capacity-share approximation, not an exact hourly one.
    """
    tech, info = max(group, key=lambda ti: ti[1]["captured_annual_t"])
    if len(group) == 1:
        return tech, info
    total_captured = sum(i["captured_annual_t"] for _, i in group)
    total_cost = sum(i["capture_eur_per_t"] * i["captured_annual_t"] for _, i in group)
    merged = dict(info)
    merged["captured_annual_t"] = total_captured
    merged["max_captured_t_h"] = sum(i["max_captured_t_h"] for _, i in group)
    merged["capture_eur_per_t"] = total_cost / total_captured if total_captured > 0 else 0.0
    return tech, merged


def _keep_real_emitters(capture_rows: dict) -> dict:
    """
    Collapses capture_rows (keyed by (node, tech), one entry per candidate
    capture technology) down to one entry per genuinely distinct real-world
    emitter, using node_metrics_paper.xlsx as ground truth for how many
    physically separate plants share a node -- the same rule
    ccs_chain_plots.py's _real_emitter_rows applies to the network map.

    main_italy.py wires up EVERY capture technology a sector COULD use as a
    candidate at each node (e.g. a cement plant gets both the MEA-retrofit
    path and CementHybridCCS) so the optimizer can pick between them -- they
    are not two separate plants, just two capture routes for the one plant,
    and only node_metrics_paper.xlsx's per-node sector count tells you which
    nodes (Ferrara, Piacenza) genuinely DO host more than one plant.

    IMPORTANT: candidates are MERGED (see _merge_candidate_group), never
    dropped. Dropping the non-dominant candidate's numbers was tried (on the
    theory that its non-negligible captured_annual_t is just a main_italy.py
    formulation bug, piecewise capex nonzero at size=0) and it silently
    undercounted total system capture: summing every technology's own
    captured_annual across the whole scenario reconciles exactly against the
    model's own summary/emissions_pos (total_emissions - captured ==
    emissions_pos, to rounding); keeping only the dominant candidate did not
    -- it undercounted by ~2.4 Mt/yr on the 2026-09-14 technology_selection
    rerun. So regardless of whether the dual-technology split is itself a
    modeling bug, the tonnes each candidate reports captured are real in the
    solved instance and this MACC's total captured tonnage must match them.
    """
    node_sectors = _load_node_sectors()
    by_node: dict[str, list[tuple[str, dict]]] = {}
    for (node, tech), info in capture_rows.items():
        by_node.setdefault(node, []).append((tech, info))

    kept = {}
    for node, techs in by_node.items():
        sectors = node_sectors.get(node)
        if not sectors or len(sectors) <= 1:
            groups = {"_single_": techs}
        else:
            groups = {}
            for tech, info in techs:
                groups.setdefault(info["sector"], []).append((tech, info))
        for group in groups.values():
            tech, info = _merge_candidate_group(group)
            kept[(node, tech)] = info
    return kept


# ============================================================
# Data loading / cost allocation
# ============================================================
def build_emitter_cost_table(h5_path: Path) -> tuple[pd.DataFrame, str]:
    """
    Returns (df, storage_node). df has one row per (node, technology) with
    CCS actually running (annual captured CO2 > 0), columns: node, tech,
    sector, family, captured_annual_t, max_captured_t_h, capture_eur_per_t,
    transport_eur_per_t, storage_eur_per_t, total_eur_per_t - sorted
    descending by total_eur_per_t.
    """
    with h5py.File(h5_path, "r") as f:
        seq = f["k_means_specs"]["period1"]["sequence"][()]
        eb = f["operation"]["energy_balance"]["period1"]

        def expand(dataset):
            """Clustered-typical-days series -> true annual total. HDF5 only
            stores the representative-day hours; every per-timestep series
            (flows, emissions, imports) has to be re-expanded to the full
            8760h year via k_means_specs/sequence before summing, or totals
            come out far too low (off by the day-expansion factor)."""
            return float(dataset[()][seq - 1].sum())

        def node_carrier_cost(node_name, carrier):
            if node_name not in eb or carrier not in eb[node_name]:
                return 0.0
            imp = eb[node_name][carrier]["import"][()][seq - 1]
            price = eb[node_name][carrier]["import_price"][()][seq - 1]
            return float((imp * price).sum())

        def network_consumption_cost(node_name, carrier):
            """EUR/year of `carrier` import at this node drawn by a network
            passing through it, not by any technology - see module
            docstring. Only relevant here at the storage node (the only node
            whose electricity/heat cost is read via the node-level total,
            node_carrier_cost, rather than per-technology); it must be
            carved out of that total since it is accounted for instead via
            arc_energy_cost below, on whichever arc actually carries it."""
            if node_name not in eb or carrier not in eb[node_name]:
                return 0.0
            g = eb[node_name][carrier]
            price = g["import_price"][()][seq - 1]
            total = 0.0
            for key in ("network_consumption", "compressor_input"):
                if key in g:
                    total += float((g[key][()][seq - 1] * price).sum())
            return total

        def arc_energy_cost(ntype, arc_name, from_node, to_node):
            """EUR/year this specific arc cost in electricity/heat to move
            CO2 along it (e.g. pipeline compression power) - the per-arc
            send/receive consumption from genericNetworks/fluid.py, priced
            at the sending/receiving node's own import price. This is the
            network-consumption counterpart of tech_carrier_cost above: it
            isolates the network's own draw from everything else importing
            at that node."""
            g = net_op[ntype][arc_name]
            total = 0.0
            for carrier in ("electricity", "heat"):
                send_key, receive_key = f"consumption_send{carrier}", f"consumption_receive{carrier}"
                if send_key in g and from_node in eb and carrier in eb[from_node]:
                    price = eb[from_node][carrier]["import_price"][()]
                    total += float((g[send_key][()] * price)[seq - 1].sum())
                if receive_key in g and to_node in eb and carrier in eb[to_node]:
                    price = eb[to_node][carrier]["import_price"][()]
                    total += float((g[receive_key][()] * price)[seq - 1].sum())
            return total

        def tech_carrier_cost(node_name, tech_name, op_keys, key, carrier):
            """Same node-level import price, but only this technology's own
            consumption - exact, not an approximation, since the node-level
            import is just the sum of every technology's own draw there."""
            if key is None or key not in op_keys or node_name not in eb or carrier not in eb[node_name]:
                return 0.0
            consumption = op_tech[node_name][tech_name][key][()]
            price = eb[node_name][carrier]["import_price"][()]
            return float((consumption * price)[seq - 1].sum())

        nodes = f["design"]["nodes"]["period1"]
        op_tech = f["operation"]["technology_operation"]["period1"]

        storage_node, storage_tech = None, None
        for node_name in nodes.keys():
            for tech in nodes[node_name].keys():
                if "PermanentStorage" in tech:
                    storage_node, storage_tech = node_name, tech
        if storage_node is None:
            raise RuntimeError("No PermanentStorage technology found in design/nodes")

        # ---- per-(node, technology) capture cost, captured tonnes, and peak rate ----
        capture_rows = {}
        for node_name in nodes.keys():
            for tech in nodes[node_name].keys():
                g = nodes[node_name][tech]
                op_keys = list(op_tech[node_name][tech].keys())
                family = classify_capture_family(g, op_keys)
                if family is None:
                    continue
                captured_key = captured_co2_operation_key(op_keys)
                if captured_key is None:
                    continue
                captured_series = op_tech[node_name][tech][captured_key][()]
                captured_annual = expand(op_tech[node_name][tech][captured_key])
                if captured_annual <= 1e-6:
                    continue  # CCS technology present in the design but not actually run
                max_captured_t_h = float(np.max(captured_series))

                if family == "mea_retrofit":
                    capex = float(g["capex_ccs"][()][0])
                    opex_fixed = float(g["opex_fixed_ccs"][()][0])
                    opex_variable = float(g["opex_variable_ccs"][()][0])
                else:
                    capex = float(g["capex_tot"][()][0])
                    opex_fixed = float(g["opex_fixed"][()][0])
                    opex_variable = float(g["opex_variable"][()][0])

                elec_cost = tech_carrier_cost(
                    node_name, tech, op_keys, ELEC_INPUT_KEY_BY_FAMILY[family], "electricity"
                )
                heat_cost = tech_carrier_cost(
                    node_name, tech, op_keys, HEAT_INPUT_KEY_BY_FAMILY[family], "heat"
                )

                capture_cost = capex + opex_fixed + opex_variable + elec_cost + heat_cost
                capture_rows[(node_name, tech)] = {
                    "family": family,
                    "sector": _sector_from_tech(tech),
                    "captured_annual_t": captured_annual,
                    "max_captured_t_h": max_captured_t_h,
                    "capture_eur_per_t": capture_cost / captured_annual,
                }

        capture_rows = _keep_real_emitters(capture_rows)

        # ---- temporary storage cost (constant_injection scenarios only) ----
        # capex + fixed opex of the temporary CO2 buffer storage, allocated to
        # each emitter by its share of the total annual captured CO2 - see
        # module docstring. None when the run has no temporary storage.
        temp_storage_cost = None
        for node_name in nodes.keys():
            for tech in nodes[node_name].keys():
                if is_temporary_storage(tech):
                    g = nodes[node_name][tech]
                    temp_storage_cost = (
                        (temp_storage_cost or 0.0)
                        + float(g["capex_tot"][()][0])
                        + float(g["opex_fixed"][()][0])
                    )
        total_captured_t = sum(cap["captured_annual_t"] for cap in capture_rows.values())

        # ---- storage cost: one flat €/t added to every emitter ----
        # node_carrier_cost is storage_node's FULL electricity/heat import,
        # which (unlike the per-technology draws above) may also include a
        # network's own consumption at that node (e.g. an arriving pipeline's
        # receive-side pumping power) - that portion is carved out here and
        # picked up instead by arc_energy_cost on the incoming arc, below.
        g_store = nodes[storage_node][storage_tech]
        storage_cost = (
            float(g_store["capex_tot"][()][0])
            + float(g_store["opex_fixed"][()][0])
            + float(g_store["opex_variable"][()][0])
            + node_carrier_cost(storage_node, "electricity")
            - network_consumption_cost(storage_node, "electricity")
            + node_carrier_cost(storage_node, "heat")
            - network_consumption_cost(storage_node, "heat")
        )
        total_stored_t = expand(op_tech[storage_node][storage_tech]["CO2captured_input"])
        storage_eur_per_t = storage_cost / total_stored_t

        # ---- built arcs: annual cost, true annual flow, and built size (t/h) ----
        # design/networks/.../total_flow is NOT annual - it's the raw
        # unweighted sum over the clustered representative hours (same
        # pitfall as emissions_pos, see ccs_chain_plots.py load_ccs_status).
        # Re-derive the real annual flow from operation/networks/.../flow -
        # used here only to pick each node's dominant downstream arc, not for
        # cost allocation itself (that's by capacity share, see module docstring).
        net_design = f["design"]["networks"]["period1"]
        net_op = f["operation"]["networks"]["period1"]
        edge_rows = []
        for ntype in net_design.keys():
            for arc_name in net_design[ntype].keys():
                gd = net_design[ntype][arc_name]
                size = float(gd["size"][()])
                if size <= 0:
                    continue
                of = gd["opex_fixed"][()]
                ov = gd["opex_variable"][()]
                opex_fixed = float(of[0]) if hasattr(of, "__len__") else float(of)
                opex_variable = float(ov[0]) if hasattr(ov, "__len__") else float(ov)
                from_node = gd["fromNode"][()].decode()
                to_node = gd["toNode"][()].decode()
                annual_cost = (
                    float(gd["capex"][()])
                    + opex_fixed
                    + opex_variable
                    + arc_energy_cost(ntype, arc_name, from_node, to_node)
                )

                annual_flow = expand(net_op[ntype][arc_name]["flow"])
                if annual_flow <= 0:
                    continue

                edge_rows.append(
                    {
                        "from": from_node,
                        "to": to_node,
                        "cost": annual_cost,
                        "flow": annual_flow,
                        "size": size,
                    }
                )

        # collapse parallel arcs on the same physical corridor (e.g. a route
        # built as two pipeline size classes at once) into one cost/size pool
        # - "the pipeline's size" for capacity-share purposes is the whole
        # corridor's combined built capacity, however many classes make it up
        combined = (
            pd.DataFrame(edge_rows)
            .groupby(["from", "to"], as_index=False)[["cost", "flow", "size"]]
            .sum()
        )
        out_edges: dict[str, list[tuple[str, float, float, float]]] = {}
        for _, r in combined.iterrows():
            out_edges.setdefault(r["from"], []).append((r["to"], r["cost"], r["flow"], r["size"]))

        # ---- deterministic path to storage: dominant (highest-flow) arc out
        # of every node. Real branching (a node's flow genuinely split across
        # more than one built corridor) is rare in this network - it's
        # essentially a tree converging on the storage node - but flag it
        # if a secondary arc carries more than 1% of the dominant one, since
        # the capacity-share allocation below only follows the dominant arc.
        path_cache: dict[str, list[tuple[str, str, float, float]] | None] = {}

        def path_to_storage(start_node):
            """
            Walks the dominant (highest-flow) outgoing arc from node to node
            until reaching storage_node, backtracking to the next-best arc
            whenever the dominant choice would revisit an ancestor.

            A plain greedy walk (always take the single dominant arc, raise
            if that ever revisits a node) works for the sparse,
            near-tree-shaped networks the cost-minimizing scenarios build,
            but the emissions_minC scenarios build a much denser network
            (~4x the arcs) where two adjacent nodes can each have the OTHER
            as their own dominant destination (e.g. Cementirossi <-> Ponte
            della Priula, each sending its own larger share to the other) --
            a genuine 2-cycle in the "always follow the biggest arc" graph,
            even though the underlying built network as a whole is still
            acyclic overall (CO2 does reach storage somewhere). Backtracking
            to the next-largest arc at the point of a would-be cycle finds
            that real route instead of just giving up.
            """
            if start_node in path_cache:
                return path_cache[start_node]

            def dfs(node, visited):
                if node == storage_node:
                    return []
                if node in path_cache:
                    return path_cache[node]
                if node in visited:
                    return None
                edges_out = out_edges.get(node)
                if not edges_out:
                    return None
                edges_out = sorted(edges_out, key=lambda e: e[2], reverse=True)
                flow = edges_out[0][2]
                if len(edges_out) > 1 and edges_out[1][2] > 0.01 * flow:
                    print(
                        f"Warning: '{node}' splits flow across multiple built arcs "
                        f"(dominant {flow:,.0f} t/yr -> '{edges_out[0][0]}', secondary "
                        f"{edges_out[1][2]:,.0f} t/yr -> '{edges_out[1][0]}'); only the "
                        f"dominant arc is used for capacity-share allocation downstream."
                    )
                next_visited = visited | {node}
                for i, (to_node, cost, flow, size) in enumerate(edges_out):
                    sub = dfs(to_node, next_visited)
                    if sub is None:
                        continue
                    if i > 0:
                        print(
                            f"Note: '{node}'’s dominant arc (-> '{edges_out[0][0]}') "
                            f"leads into a cycle; using its next-best built arc "
                            f"(-> '{to_node}') for the path to storage instead."
                        )
                    return [(node, to_node, cost, size)] + sub
                return None

            path = dfs(start_node, set())
            path_cache[start_node] = path
            return path

        # ---- capacity-share allocation, renormalized per arc ----
        # min(1, own_peak / arc_size) is each emitter's *raw* claim on an arc
        # it shares with every other emitter whose path also crosses it. On a
        # trunk arc built smaller than the SUM of its users' individual peaks
        # (the normal case -- that's the whole point of sharing a pipeline:
        # peaks rarely coincide, so the arc doesn't need to be sized for all
        # of them at once), those raw claims sum to well over 100% of the
        # arc's actual annual cost - e.g. the final trunk into the storage
        # node here is shared by 44 emitters whose raw claims sum to ~159% of
        # its cost. Without renormalizing, every emitter on an oversubscribed
        # arc is charged as if it had that arc mostly to itself, and the
        # arc's cost gets collected more than once over across its users.
        # Fix: scale every arc's raw claims down by whatever factor brings
        # their sum back to <=100% (arcs used by only one emitter, or whose
        # raw claims already sum under 100%, are untouched - factor is 1).
        paths_by_node: dict[str, list[tuple[str, str, float, float]]] = {}
        skipped_nodes: set[str] = set()
        for node_name, tech in capture_rows.keys():
            path = [] if node_name == storage_node else path_to_storage(node_name)
            if path is None:
                skipped_nodes.add(node_name)
                continue
            paths_by_node[node_name] = path

        arc_raw_share_sum: dict[tuple[str, str], float] = {}
        for (node_name, tech), cap in capture_rows.items():
            path = paths_by_node.get(node_name)
            if path is None:
                continue
            for from_node, to_node, _, arc_size_t_h in path:
                raw_share = min(1.0, cap["max_captured_t_h"] / arc_size_t_h) if arc_size_t_h > 0 else 0.0
                key = (from_node, to_node)
                arc_raw_share_sum[key] = arc_raw_share_sum.get(key, 0.0) + raw_share
        arc_norm_factor = {arc: 1.0 / total if total > 1.0 else 1.0 for arc, total in arc_raw_share_sum.items()}

        rows = []
        for (node_name, tech), cap in capture_rows.items():
            if node_name in skipped_nodes:
                print(f"Warning: '{node_name}' ({tech}) captures CO2 but has no built path to '{storage_node}' - excluded")
                continue
            path = paths_by_node[node_name]

            transport_cost_eur = 0.0
            for from_node, to_node, arc_cost, arc_size_t_h in path:
                share = min(1.0, cap["max_captured_t_h"] / arc_size_t_h) if arc_size_t_h > 0 else 0.0
                share *= arc_norm_factor[(from_node, to_node)]
                transport_cost_eur += arc_cost * share
            transport_eur_per_t = transport_cost_eur / cap["captured_annual_t"]

            if temp_storage_cost is not None:
                temp_storage_share = cap["captured_annual_t"] / total_captured_t
                temp_storage_eur_per_t = temp_storage_cost * temp_storage_share / cap["captured_annual_t"]
            else:
                temp_storage_eur_per_t = 0.0

            row = {
                "node": node_name,
                "tech": tech,
                "sector": cap["sector"],
                "family": FAMILY_LABELS.get(cap["family"], cap["family"]),
                "captured_annual_t": cap["captured_annual_t"],
                "max_captured_t_h": cap["max_captured_t_h"],
                "capacity_factor": cap["captured_annual_t"] / (cap["max_captured_t_h"] * 8760),
                "capture_eur_per_t": cap["capture_eur_per_t"],
                "transport_eur_per_t": transport_eur_per_t,
                "storage_eur_per_t": storage_eur_per_t,
                "total_eur_per_t": (
                    cap["capture_eur_per_t"] + transport_eur_per_t + storage_eur_per_t
                    + temp_storage_eur_per_t
                ),
            }
            # column only exists for runs with a temporary storage (see
            # has_temporary_storage), so other scenarios' CSVs are unchanged
            if temp_storage_cost is not None:
                row["temporary_storage_eur_per_t"] = temp_storage_eur_per_t
            rows.append(row)

        df = pd.DataFrame(rows).sort_values("total_eur_per_t", ascending=False).reset_index(drop=True)
        return df, storage_node


def emitted_by_emitter(h5_path: Path) -> dict:
    """{(node, sector): annual CO2 still emitted (t/yr)} for every emitter in
    the run -- emissions_pos summed over EVERY technology of the sector at
    the node (all capture candidates), storage excluded."""
    with h5py.File(h5_path, "r") as f:
        seq = f["k_means_specs"]["period1"]["sequence"][()]
        op = f["operation"]["technology_operation"]["period1"]
        emitted = {}
        for node_name in op.keys():
            for tech in op[node_name].keys():
                if "emissions_pos" not in op[node_name][tech] or "Storage" in tech:
                    continue
                key = (node_name.strip(), _sector_from_tech(tech))
                emitted[key] = emitted.get(key, 0.0) + float(op[node_name][tech]["emissions_pos"][()][seq - 1].sum())
    return emitted


def add_avoided_columns(df: pd.DataFrame, h5_path: Path) -> pd.DataFrame:
    """
    Adds per-emitter avoided CO2 and cost per tonne avoided to a
    build_emitter_cost_table frame:
      - baseline_t:       the emitter's emissions before capture, from the
                          source data (ccs_chain_plots.load_baseline_emissions_by_emitter,
                          the same baseline as fraction_avoided)
      - emitted_t:        CO2 the emitter still emits in this run -- annual
                          emissions_pos summed over EVERY technology of the
                          emitter's sector at its node (all capture candidates)
      - avoided_annual_t: baseline_t - emitted_t
      - total_eur_per_t_avoided: total_eur_per_t x captured / avoided, i.e.
                          the same total chain cost per tonne avoided.
      - <stage>_eur_per_t_avoided: each stage column (storage, temporary
                          storage, transport, capture) scaled the same way,
                          so the stages still sum to total_eur_per_t_avoided.
    Captured and avoided differ when a capture technology makes extra CO2:
    WasteCaL_CCS burns RDF in the calciner (0.336 t RDF x 1.649 tCO2/t RDF =
    0.554 t extra CO2 per t captured, so ~0.45 t avoided per t captured), and
    CementHybridCCS emits more per tonne of clinker than the CementEmitter
    reference.
    """
    baseline = load_baseline_emissions_by_emitter()
    base_lookup = {(n, s): e for n, s, e in baseline[["node_name", "node_type", "annual_emission"]].itertuples(index=False)}
    emitted = emitted_by_emitter(h5_path)

    out = df.copy()
    keys = list(zip(out["node"].str.strip(), out["sector"]))
    missing = [k for k in keys if k not in base_lookup]
    if missing:
        raise KeyError(f"No baseline emissions for emitter(s) {missing}")
    out["baseline_t"] = [base_lookup[k] for k in keys]
    out["emitted_t"] = [emitted.get(k, 0.0) for k in keys]
    out["avoided_annual_t"] = out["baseline_t"] - out["emitted_t"]
    scale = out["captured_annual_t"] / out["avoided_annual_t"]
    out["total_eur_per_t_avoided"] = out["total_eur_per_t"] * scale
    for col in STAGE_EUR_PER_T_COLS:
        if col in out.columns:
            out[col.replace("_per_t", "_per_t_avoided")] = out[col] * scale
    return out


STAGE_EUR_PER_T_COLS = ("storage_eur_per_t", "temporary_storage_eur_per_t", "transport_eur_per_t", "capture_eur_per_t")


def has_temporary_storage(df: pd.DataFrame) -> bool:
    """True for constant_injection runs, whose total_eur_per_t includes the
    temporary storage cost (see build_emitter_cost_table)."""
    return "temporary_storage_eur_per_t" in df.columns


def cost_axis_label(df: pd.DataFrame) -> str:
    """Axis label listing the cost stages summed into total_eur_per_t."""
    if has_temporary_storage(df):
        return "€/tCO$_2$ avoided (storage + temp. storage + transport + capture)"
    return "€/tCO$_2$ avoided (storage + transport + capture)"


# ============================================================
# Plot
# ============================================================
def plot_emitter_cost_ranking(df: pd.DataFrame, storage_node: str, h5_path: Path):
    """Ranked stacked-bar chart of each emitter's chain cost per tonne
    AVOIDED (add_avoided_columns), split by stage -- the same bar heights as
    plot_macc, so the two figures rank emitters identically."""
    if "total_eur_per_t_avoided" not in df.columns:
        df = add_avoided_columns(df, h5_path)
    n = len(df)
    plot_df = df.sort_values("total_eur_per_t_avoided")  # highest cost at the top of the chart

    node_counts = df["node"].value_counts()
    show_family = df["family"].nunique() > 1

    def make_label(row):
        parts = []
        if node_counts[row["node"]] > 1:
            # FertilizersCombustion/FertilizersSMR share a sector color on
            # the MACC chart (see SECTOR_COLORS) - use the same clarifying
            # note here instead of the raw sector name, so a node's two
            # rows read as distinguishable without re-deriving it.
            parts.append(FERTILIZER_BAR_NOTE.get(row["sector"], sector_display_label(row["sector"])))
        if show_family:
            parts.append(row["family"])
        return f"{row['node']} ({', '.join(parts)})" if parts else row["node"]

    labels = plot_df.apply(make_label, axis=1)

    fig, ax = plt.subplots(figsize=(11, max(6, 0.32 * n)))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    y = np.arange(n)
    left = np.zeros(n)
    stage_cols = [("Storage", "storage_eur_per_t_avoided")]
    if has_temporary_storage(df):
        stage_cols.append(("Temporary storage", "temporary_storage_eur_per_t_avoided"))
    stage_cols += [("Transport", "transport_eur_per_t_avoided"), ("Capture", "capture_eur_per_t_avoided")]
    for stage, col in stage_cols:
        vals = plot_df[col].to_numpy()
        ax.barh(y, vals, left=left, color=STAGE_COLORS[stage], label=stage, height=0.68, zorder=3,
                edgecolor=SURFACE, linewidth=0.6)
        left += vals

    for i, total in enumerate(plot_df["total_eur_per_t_avoided"]):
        ax.text(total + left.max() * 0.01, i, f"{total:,.0f}", va="center", fontsize=8.5, color=INK_PRIMARY)

    # Extra right-hand padding guarantees a bar-free column (no bar ever
    # reaches past left.max()) to anchor the legend/KPI box in, regardless of
    # how the cost distribution happens to look for this particular run.
    ax.set_xlim(0, left.max() * 1.35)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_ylim(-0.6, n - 0.4)

    ax.set_xlabel(cost_axis_label(df), fontsize=11)
    ax.set_title(
        f"Emitter cost ranking — cost of CO$_2$ avoided (€/tCO$_2$) to {storage_node}",
        fontsize=14, weight="bold", color=INK_PRIMARY,
    )

    style_value_axes(ax)
    # Both sit in the guaranteed bar-free right-hand padding column (see
    # set_xlim above), stacked vertically - safe regardless of which bar
    # happens to be longest for this particular run.
    ax.legend(
        loc="upper right", bbox_to_anchor=(0.99, 0.98), frameon=True,
        fontsize=10, framealpha=0.95, edgecolor=GRIDLINE,
    )

    # avoided-weighted average = total chain cost / total CO2 avoided
    weighted_avg = np.average(df["total_eur_per_t_avoided"], weights=df["avoided_annual_t"])
    kpi_text = (
        f"{n} emitters with CCS running\n"
        f"{df['captured_annual_t'].sum():,.0f} t/y captured\n"
        f"{df['avoided_annual_t'].sum():,.0f} t/y avoided\n"
        f"Avoided-weighted average: €{weighted_avg:,.0f}/t avoided"
    )
    ax.text(
        # bottom-right: the bars are sorted cheapest-at-the-bottom, so the
        # shortest bars sit under the box
        0.99, 0.01, kpi_text, transform=ax.transAxes, fontsize=10, color=INK_PRIMARY,
        va="bottom", ha="right",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor=GRIDLINE, alpha=0.92),
    )

    fig.tight_layout()
    save_figure(fig, out_path("emitter_cost_ranking"))
    plt.close(fig)


def sector_patch_handles(df: pd.DataFrame) -> list:
    """Sector colour key for the sectors present in df (fertilizer
    sub-sectors share one entry), in canonical figure_style order."""
    return fs.sector_handles(set(df["sector"]), kind="patch")


def _draw_macc_on_ax(ax, df: pd.DataFrame, *, annotate_fertilizers: bool = True,
                     carbon_tax: float | None = None, alpha: float = 1.0, zorder: float = 3,
                     width_col: str = "captured_annual_t", height_col: str = "total_eur_per_t"):
    """
    Draws the MACC bars (+ optional per-bar fertilizer callouts and CO2-tax
    reference line) onto an existing ax -- the shared core of plot_macc and
    the tax-sweep panels.

    Bars: sorted by ascending total €/t, width = annual captured Mt, height =
    levelized €/t, colour = sector (figure_style.SECTOR_COLORS -- the same
    colours as the maps), separated by a thin white gap.

    :param annotate_fertilizers: set False in a multi-panel grid where the
        fertilizer callout arrows would collide.
    :param carbon_tax: if given, drawn as a dashed horizontal line (€/t).
    :param alpha, zorder: bar transparency/stacking, e.g. to draw a second,
        lighter MACC behind the main one.
    :param width_col, height_col: bar width (t/yr) and height (€/t) columns --
        the default is per tonne captured; pass "avoided_annual_t" and
        "total_eur_per_t_avoided" (see add_avoided_columns) for per tonne avoided.
    :return: legend handles (sector patches present in df, + the tax line).
    """
    plot_df = df.sort_values(height_col).reset_index(drop=True)
    captured_mt = (plot_df[width_col] / 1e6).to_numpy()
    left = np.concatenate([[0.0], np.cumsum(captured_mt)[:-1]])
    heights = plot_df[height_col].to_numpy()

    ax.bar(left, heights, width=captured_mt, align="edge",
           color=[SECTOR_COLORS[s] for s in plot_df["sector"]],
           edgecolor=SURFACE, linewidth=0.3, alpha=alpha, zorder=zorder)

    legend_handles = sector_patch_handles(plot_df)
    if carbon_tax is not None:
        ax.axhline(carbon_tax, color=INK_PRIMARY, linestyle=(0, (4, 2)), linewidth=0.8, zorder=5)
        legend_handles.append(plt.Line2D([0], [0], color=INK_PRIMARY, linestyle=(0, (4, 2)), linewidth=0.8,
                                         label="CO$_2$ tax"))

    y_top = heights.max()
    if annotate_fertilizers:
        # per-bar callouts: which fertilizer technology a bar is, since colour
        # alone does not distinguish FertilizersCombustion from FertilizersSMR
        notes = {
            i: [FERTILIZER_BAR_NOTE[plot_df.loc[i, "sector"]]]
            for i in plot_df.index if plot_df.loc[i, "sector"] in FERTILIZER_BAR_NOTE
        }
        note_idx = sorted(notes, key=lambda i: left[i])
        x_total = left[-1] + captured_mt[-1]
        text_x = max(x_total * 0.035, captured_mt[note_idx].max() / 2 if len(note_idx) else 0)
        for rank, i in enumerate(note_idx):
            ax.annotate(
                "\n".join(notes[i]),
                xy=(left[i] + captured_mt[i] / 2, heights[i]), xycoords="data",
                xytext=(text_x, y_top * 1.10 + rank * y_top * 0.09), textcoords="data",
                ha="left", va="bottom", fontsize=fs.TICK_SIZE, color=INK_PRIMARY,
                arrowprops=dict(arrowstyle="-|>", color=INK_SECONDARY, lw=0.6, mutation_scale=6,
                                connectionstyle="arc3,rad=0.15"),
                zorder=6,
            )
        ax.set_ylim(0, y_top * (1.16 + max(0, len(note_idx) - 1) * 0.09))
    else:
        ax.set_ylim(0, y_top * 1.1)

    ax.set_xlim(0, left[-1] + captured_mt[-1])
    style_value_axes(ax)
    return legend_handles


def style_value_axes(ax, grid_axis: str = "y"):
    """Axes for value charts (MACCs, bar charts): full black box frame, no
    grid -- same frame as the hourly figures (ccs_chain_plots.style_timeseries_axes).
    grid_axis is kept for existing callers and ignored."""
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(0.8)
    ax.tick_params(axis="both", colors="black", width=0.8)
    ax.grid(False)
    ax.set_axisbelow(True)


def plot_macc(df: pd.DataFrame, storage_node: str, h5_path: Path, carbon_tax: float | None = None):
    """
    MACC-style (marginal abatement cost curve) view of the per-emitter
    costs: bars sorted left-to-right by ascending total €/t AVOIDED, bar
    WIDTH = that emitter's annual captured tonnes, bar HEIGHT = levelized
    chain cost per tonne avoided (add_avoided_columns -- same convention as
    the tax-sweep MACC panels in _plot_tax_sweep_grids.py), colour = sector
    (same colours as the maps). Optional CO2-tax line.
    """
    if "total_eur_per_t_avoided" not in df.columns:
        df = add_avoided_columns(df, h5_path)
    fig, ax = plt.subplots(figsize=(fs.FULL_WIDTH_IN, 3.4))
    legend_handles = _draw_macc_on_ax(ax, df, carbon_tax=carbon_tax,
                                      width_col="captured_annual_t", height_col="total_eur_per_t_avoided")
    ax.set_xlabel(fs.CAPTURED_LABEL)
    ax.set_ylabel(fs.COST_LABEL)
    ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False,
              title="Sector", alignment="left")
    fig.tight_layout()
    save_figure(fig, out_path("emitter_macc"))
    plt.close(fig)


def main():
    df, storage_node = build_emitter_cost_table(RESULTS_H5)
    df = add_avoided_columns(df, RESULTS_H5)

    out_csv = out_path("emitter_cost_ranking", "csv")
    df.to_csv(out_csv, index=False)
    print(f"Saved: {out_csv} ({len(df)} emitters)")

    plot_emitter_cost_ranking(df, storage_node, RESULTS_H5)
    plot_macc(df, storage_node, RESULTS_H5)


if __name__ == "__main__":
    main()
