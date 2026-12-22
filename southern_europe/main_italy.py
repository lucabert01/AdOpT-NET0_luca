import adopt_net0 as adopt
import json
from pathlib import Path
import os
import re
import pandas as pd
import numpy as np
import pyomo.environ as pyo
from pyomo import gdp
from data_process.utilities.defined_functions import (
    calculate_annual_emission_values,
    calculate_emitter_capacities,
    assign_carriers_to_nodes,
    assign_mea_technology,
    assign_ccs_technologies_debug,
    update_network_distance_matrix_debug,
    update_network_connection_matrix,
    update_network_size_max_arcs,
    load_climate_data_from_api_robust,
    update_carrier_data,
    process_gamma_sheets_to_csv,
    copy_technology_data_custom,
    update_emitter_ccs_references,
    load_sector_reference_values,
    update_cement_hybrid_ccs_capacities,
    update_wastecal_ccs_capacities,
    free_cement_hybrid_ccs_sizing,
    convert_network_data_indices_to_names,
    apply_carbon_pricing_to_all_nodes,
    compute_opex_var_arcs,
    update_capex_gamma2_per_arc,
    load_pipeline_class_connection_matrix,
    PIPELINE_SIZE_CLASSES,
    ALWAYS_NEW_TECHNOLOGIES,
)

# All data/result paths below are relative to this script's folder, so the script
# runs the same no matter which working directory it is started from. abspath
# rather than Path.resolve(): resolve() expands mapped network drives to their
# full UNC path, which can push the case-study paths over Windows' 260-character
# limit.
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# The progress messages contain emoji. When the output is redirected to a log file
# (e.g. an unattended run on the server), Windows Python writes it in the console
# code page (cp1252), which cannot encode them and raises UnicodeEncodeError.
import sys
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


#----- Scenario parameterization (shared across all runs) -----#
ref_year = 2024
discount_rate = 0.08 # default
co2_intensity_electricity = 0 # default (kg CO2/kWh)
cop_hp = 2.6 # default
levelized_capex_hp = 12.7 #computed from DanishEnergyAgency large HP excess heat
electricity_import_limit = 1000 # default
heat_import_limit = 3000 # default
wasteIn_import_limit = 1000 # default
max_transport_capacity = 2000  # default ceiling for truck/railway/generic networks (t/h)
# Per-arc capacity ceiling for the pipeline size classes - MUST match each
# class's calibrated kg/s range (converted to t/h, x3.6) in
# data_process/updated_network/pipeline_capex_per_arc_calculator.py::
# SIZE_CLASS_MASSFLOW_RANGES_KG_S, and the size_max in italy_data/networks/
# CO2_Pipeline_{small,medium,large}.json. Since size_max_defined_per_arc=1 in
# those JSONs, this is the ONLY thing that actually bounds a built arc's size
# - leaving it at the flat max_transport_capacity would let e.g. a 'small'
# pipe get built far outside its calibrated range, using extrapolated (wrong)
# economics.
pipeline_size_class_max_capacity_t_h = {
    "CO2_Pipeline_small": 97.2,
    "CO2_Pipeline_medium": 450.0,
    "CO2_Pipeline_large": 2000.0,
}
# Pipeline routes that may never be built, as (node_name, node_name) pairs from the
# 'nodes' sheet of node_metrics_file. Each pair is removed in both directions from
# the 'pipeline' sheet right after it is read, before the per-size-class
# connection matrices are derived from it, so it applies to all three pipeline
# size classes. Truck and railway connections are not affected.
EXCLUDED_PIPELINE_ROUTES = [
    ("MONSELICE cement plant", "Ravenna"),
    ("MONSELICE cement plant", "Eni S.p.A Casalborsetti"),
    ("Impianto di Termovalorizzazione di San Lazzaro (PD)", "Ravenna"),
    ("Impianto di Termovalorizzazione di San Lazzaro (PD)", "Eni S.p.A Casalborsetti"),
    ("FRULLO ENERGIA AMBIENTE S.R.L.", "Ravenna"),
    ("FRULLO ENERGIA AMBIENTE S.R.L.", "Eni S.p.A Casalborsetti"),
]
# Pipeline arcs that are not in routes_distances_pipeline.shp (e.g. Monselice ->
# Ferrara) are added to the pipeline data by
# data_process/updated_network/add_pipeline_arcs.py.
# Minimum capacity (t/h) of pipeline arcs, as {(from node_name, to node_name): t/h}.
# The sum of the sizes of the small, medium and large pipeline on the arc must reach
# it (see enforce_minimum_pipeline_capacity). The values are the capacity of a
# pipe of the given outer diameter under this work's gas-phase assumptions (40 bar
# node pressure, segments down to 15 bar, at most 20 m/s, 15 degC, booster stations
# at least 40 km apart), computed by data_process/updated_network/
# add_pipeline_arcs.py::gas_pipeline_capacity_kg_s. Both arcs are added to the
# pipeline data by that script.
MINIMUM_PIPELINE_CAPACITY_T_H = {
    ("Ferrara", "Eni S.p.A Casalborsetti"): 1399.1,  # 36 inch, 65.1 km
    ("Italcementi di Rezzato", "Ferrara"): 759.2,  # 26 inch, 120.8 km
}
default_carbon_tax = 250  # euro per tonne CO2 -- used by any scenario in SCENARIOS
                           # that doesn't set its own "carbon_tax" (see run_scenario)
enable_carbon_pricing = True
nr_DD_days = 10
node_metrics_suffix = "paper"  # base case with truck connections at the cutoff of 150kt/y
node_metrics_file = f"node_metrics_{node_metrics_suffix}.xlsx"

# Refining/Other/Lime/Fertilizers stay at their baseline technology in every
# scenario -- only cement/waste vary (see SCENARIOS below). Lime and
# FertilizersCombustion can only use the generic bolt-on MEA retrofit (no
# CaL/Oxy variant exists for them), and FertilizersSMR needs no capture unit at
# all -- FertilizerSMREmitter.json directly produces CO2captured as an output,
# with no Performance.ccs block (see assign_mea_technology's skip for this sector).
tech_for_refining = ["RefineryEmitter"]
tech_for_other = ["UnspecifiedEmitter"]
tech_for_lime = ["LimeEmitter"]
tech_for_fertilizers_combustion = ["FertilizerCombustionEmitter"]
tech_for_fertilizers_smr = ["FertilizerSMREmitter"]

# If True, each sector's technology is modeled as "existing"(this requires
# exactly one technology selected per sector). If False, ALL technologies selected for a sector are modeled
# as "new"
tech_as_existing = True

# Used just for the conversion from emissions to actual product demand -- fixed,
# independent of which technology is actually selected per scenario (see
# load_sector_reference_values' docstring).
REFERENCE_EMITTER_TECHNOLOGIES = {
    "Cement": ["CementEmitter"],
    "Waste": ["WasteToEnergyEmitter"],
    "Refining": ["RefineryEmitter"],
    "Other": ["UnspecifiedEmitter"],
    "Lime": ["LimeEmitter"],
    "FertilizersCombustion": ["FertilizerCombustionEmitter"],
    "FertilizersSMR": ["FertilizerSMREmitter"],
}

#----- Multi-run scenario matrix -----#
# Each entry's "name" becomes the results folder
# (Results_CCSchainOptimization/<name>); the case-study working folder is per case
# (Italy_CaseStudy/{carbon_tax}_{cost|em}_{name}, see run_scenario).
#
# NOTE: entries below are matched by FILENAME (via find_technology_file), not by the
# JSON's own "tec_type" field -- for CementHybridCCS those happen to be the same
# string, but WasteCaL_CCS.json's tec_type is "WasteToEnergyCaLCCS" while its filename
# (and therefore what must go here) is "WasteCaL_CCS".
#
# Listing MORE THAN ONE technology for a sector here means a genuine CHOICE, not a
# separate run per option: with tech_as_existing=True, the sector's one baseline
# (non-ALWAYS_NEW_TECHNOLOGIES) technology is still assigned "existing" as usual,
# while every ALWAYS_NEW_TECHNOLOGIES alternative (CementHybridCCS/WasteCaL_CCS) is
# assigned "new" and left to compete on cost against it -- see
# assign_ccs_technologies_debug and the tech_as_existing validation below. For
# CementHybridCCS specifically, choice-scenario runs also need
# free_cement_hybrid_ccs_sizing() instead of update_cement_hybrid_ccs_capacities()
# (see that function's docstring for why) -- handled automatically below based on
# whether "CementHybridCCS" is the sector's ONLY selected technology or one of several.
# Optional "warmstart" key per scenario:
#   - a key of WARMSTART_DESIGNS (below): first solves the model with that
#     technology design fixed, then solves the full model starting from that
#     solution (see solve_warmstart_design).
#   - a case name "tax{carbon_tax}_{objective}_{scenario_name}": starts from the
#     variable values saved by the latest finished run of that case (see
#     load_warmstart_values), so the source scenario must come earlier in this list.
#     For emissions_minC this applies to the first (emission-minimizing) solve; the
#     second (cost-minimizing) solve starts from the first one's solution.
# Optional "warmstart_design_only" key (with a case-name "warmstart"): only the
# design is taken from that run -- technology installation and sizes, transport
# arc installation and sizes (WARMSTART_DESIGN_VARIABLES) -- while the operation is
# left to Gurobi to complete. Meant for a source run whose operation does not fit
# this scenario (e.g. c_inj's constant injection constraint).
# Optional "warmstart_cost_stage" key (emissions_minC with a case-name "warmstart"):
# the second, cost-minimizing solve also starts from that run's values, instead of
# from the first (emission-minimizing) solve's solution (see start_cost_stage_from).
# Optional "gurobi_parameters" key: extra Gurobi parameters for this scenario only,
# added on top of gurobi_extra_parameters below.
WARMSTART_MEA_OXYFUEL_DESIGN = "mea_oxyfuel_design"
WARMSTART_CAL_MEA_DESIGN = "cal_mea_design"

SCENARIOS = [
    # Baseline choice: cement picks between the existing MEA-retrofit route and a
    # new oxyfuel-hybrid plant; waste picks between the existing MEA-retrofit route
    # and a new calcium-looping unit. All other sectors stay at their fixed baseline
    # (MEA retrofit where applicable). Cost-minimizing, run at three increasing
    # CO2 tax levels to trace how the cement/waste technology split shifts as
    # carbon pricing tightens.
    #
    # Rerun with an 8% discount rate everywhere (2026-11-26): each case warm starts
    # from the design of its own latest finished run (the 10% runs, since a run only
    # saves its values once it has finished solving; see load_warmstart_values).
    # Only the design is taken over: the old cost variables were computed at 10%
    # and the pipeline gammas changed, so the old full solution no longer matches the
    # cost constraints. The design itself stays feasible.
    {"name": "technology_selection",
     "tech_for_cement": ["CementEmitter", "CementHybridCCS"],
     "tech_for_waste": ["WasteToEnergyEmitter", "WasteCaL_CCS"],
     "objective": "costs",
     "carbon_tax": 175,
     # Rerun 2026-12-22 with the corrected CaL capex (about 25% lower) and the
     # updated CementHybridCCS opex (oxy 7.7%, MEA 1.7%) and lifetime (20 y):
     # design only, since the source run's cost variables were computed with
     # the old costs and no longer satisfy the cost constraints.
     "warmstart": "tax175_costs_technology_selection",
     "warmstart_design_only": True},
    {"name": "technology_selection",
     "tech_for_cement": ["CementEmitter", "CementHybridCCS"],
     "tech_for_waste": ["WasteToEnergyEmitter", "WasteCaL_CCS"],
     "objective": "costs",
     "carbon_tax": 200,
     "warmstart": "tax200_costs_technology_selection",
     "warmstart_design_only": True},
    {"name": "technology_selection",
     "tech_for_cement": ["CementEmitter", "CementHybridCCS"],
     "tech_for_waste": ["WasteToEnergyEmitter", "WasteCaL_CCS"],
     "objective": "costs",
     "carbon_tax": 250,
     "warmstart": "tax250_costs_technology_selection",
     "warmstart_design_only": True},
    # Same choice set, minimizing emissions directly -- the upper bound the cost
    # sweep above approaches as carbon_tax rises. carbon_tax doesn't affect an
    # emissions-only objective, so this one run at the default level stands in
    # for the whole sweep (no need to repeat it per tax level).
    {"name": "technology_selection",
     "tech_for_cement": ["CementEmitter", "CementHybridCCS"],
     "tech_for_waste": ["WasteToEnergyEmitter", "WasteCaL_CCS"],
     "objective": "emissions_minC",
     "warmstart": "tax250_emissions_minC_technology_selection",
     "warmstart_design_only": True},
    # Same cement choice, but waste has no MEA-retrofit option: each waste plant
    # either keeps running its existing WasteToEnergyEmitter UNABATED (its MEA
    # retrofit is disabled via "ccs_retrofit_disabled", see disable_ccs_retrofit) or
    # processes its waste in a new calcium-looping plant. Without the unabated
    # option, CaL was forced at every waste plant even where it captured very little
    # because the transport infrastructure was saturated. Emissions-minimizing only
    # (no cost/tax sweep requested for this variant).
    {"name": "technology_selection_wasteCaL",
     "tech_for_cement": ["CementEmitter", "CementHybridCCS"],
     "tech_for_waste": ["WasteToEnergyEmitter", "WasteCaL_CCS"],
     "ccs_retrofit_disabled": ["WasteToEnergyEmitter"],
     "objective": "emissions_minC",
     # The cost stage starts from the source run too: in the 2026-12-01 run the
     # start handed over from the emission-minimizing solve was rejected
     # (constraint violated by 4.6e-5), so the cost stage began without an
     # incumbent. Design only since the 2026-12-22 rerun (new CaL capex and
     # CementHybridCCS opex/lifetime, see tax175 above).
     "warmstart": "tax250_emissions_minC_technology_selection_wasteCaL",
     "warmstart_design_only": True,
     "warmstart_cost_stage": True},
    # Same choice set as technology_selection, but the permanent storage sink must
    # inject at a near-constant rate (between 85% resp. 95% and 100% of its
    # injection capacity in every hour), with a temporary CO2 buffer storage
    # offered at the Casalborsetti hub to absorb the mismatch between capture and
    # injection. Both at a CO2 tax of 200 EUR/t.
    # c_inj (85% minimum) starts from the design of its own previous run.
    {"name": "c_inj",
     "tech_for_cement": ["CementEmitter", "CementHybridCCS"],
     "tech_for_waste": ["WasteToEnergyEmitter", "WasteCaL_CCS"],
     "objective": "costs",
     "carbon_tax": 200,
     "injection_rate_tolerance": 0.15,
     "temporary_storage_nodes": ["Eni S.p.A Casalborsetti"],
     "warmstart": "tax200_costs_c_inj",
     "warmstart_design_only": True},
    # c_inj_min95 (95% minimum): starts from the design of its own 2026-12-01 run
    # (time limit, 2.19% gap). Rerun 2026-12-07: the 2026-12-05 rerun from that
    # run's full solution had its MIP start rejected (constraint violated by 34)
    # and was then killed before finishing, so it saved no solution; with the
    # design only, Gurobi completes the operation itself (as in the 2026-12-01
    # run, which got its start accepted that way). The killed run's folder has no
    # variable values file, so the 2026-12-01 run is still the latest source.
    {"name": "c_inj_min95",
     "tech_for_cement": ["CementEmitter", "CementHybridCCS"],
     "tech_for_waste": ["WasteToEnergyEmitter", "WasteCaL_CCS"],
     "objective": "costs",
     "carbon_tax": 200,
     "injection_rate_tolerance": 0.05,
     "temporary_storage_nodes": ["Eni S.p.A Casalborsetti"],
     "warmstart": "tax200_costs_c_inj_min95",
     "warmstart_design_only": True},
]

# SCENARIOS entries to run when the script is started without command-line
# arguments (e.g. with the IDE's Run button). Each item is either a scenario "name"
# (runs every entry with that name) or a case name
# "tax{carbon_tax}_{objective}_{name}" (runs only that one entry, see scenario_case_name).
# Set to None to run all of SCENARIOS. Command-line arguments
# (`python main_italy.py <name or case name> ...`) override it.
# Order of execution always follows SCENARIOS (c_inj before c_inj_min95, which
# warm starts from it).
RUN_SCENARIOS = None

# Technology (filename under italy_data/technologies/) used for the temporary CO2
# buffer storage added at a scenario's "temporary_storage_nodes"
TEMPORARY_STORAGE_TECHNOLOGY = "TemporaryStorage_CO2"
# Permanent storage sink technology, whose copied JSON gets the constant injection
# rate settings for scenarios that set "injection_rate_tolerance"
PERMANENT_STORAGE_TECHNOLOGY = "PermanentStorage_CO2_simple"

# Further Gurobi parameters passed straight to the solver for every scenario (any
# name from the Gurobi parameter documentation), e.g. {"Symmetry": 2, "DegenMoves": 0}
gurobi_extra_parameters = {}
# Number of Gurobi threads, from the GUROBI_THREADS environment variable (set by
# run_parallel.sh when several cases run at once on the server). Unset: Gurobi's
# default (up to 32 threads on the 40-core server).
if os.environ.get("GUROBI_THREADS"):
    gurobi_extra_parameters["Threads"] = int(os.environ["GUROBI_THREADS"])

# Technology designs a scenario's fixed-design warm start can use (see
# fix_warmstart_design): capture route for cement ("oxyfuel" hybrid or "mea"
# retrofit) and waste ("mea" retrofit or "cal" calcium looping), and the waste
# nodes that get no capture at all. Every other emitter gets its MEA retrofit.
WARMSTART_DESIGNS = {
    WARMSTART_MEA_OXYFUEL_DESIGN: {
        "cement": "oxyfuel",
        "waste": "mea",
        "no_capture_nodes": [
            "Impianto di Termovalorizzazione Rifiuti di Trieste",
            "TERMOVALORIZZATORE DI BOLZANO",
            "TERMOVALORIZZATORE COMO",
        ],
    },
    WARMSTART_CAL_MEA_DESIGN: {
        "cement": "mea",
        "waste": "cal",
        "no_capture_nodes": [],
    },
}
# Time limit (hours) of the fixed-design solve that builds that warm start
WARMSTART_DESIGN_TIME_LIMIT_H = 2
# File in each result folder holding all variable values of the final solution,
# read back by load_warmstart_values
VARIABLE_VALUES_FILE = "variable_values.pkl.gz"
# Variables taken from the source run by a "warmstart_design_only" warm start:
# technology sizes (incl. the CCS/MEA/CaL capture units), the CCS and transport
# arc installation binaries, and the cement route choice. The storage injection
# capacity is left out: with a constant injection rate it sets the minimum
# injection in every hour, so a source run's value (e.g. the full 1826.4 t/h of
# an unconstrained run) can make the start infeasible.
WARMSTART_DESIGN_VARIABLES = re.compile(
    r"\.(var_size\w*"
    r"|dis_installation\w*\[\d+\]\.binary_indicator_var)$"
    r"|^var_cement_route\["
)

#----- Import data-----#
path_data_case_study = Path("./italy_data")

path_files_technologies = path_data_case_study / "technologies"
path_files_networks = path_data_case_study / "networks"
path_files_node_flux = path_data_case_study / "geographical_feature"
path_files_electricity = path_data_case_study / "electricity_metrics"
path_files_network_capex = path_data_case_study / "network_capex_metrics"

#----- Reference emission factors per sector (t CO2 emitted / t product output) -----#
# emission_profile_emitters.xlsx holds hourly CO2 EMISSION rates (t CO2/h) for every
# emitter. These factors convert that into each sector's real PRODUCT output rate.
# Computed once -- independent of scenario, see REFERENCE_EMITTER_TECHNOLOGIES above.
print("\nLoading sector emission factors from emitter technology JSONs...")
sector_emission_factor = load_sector_reference_values(
    path_files_technologies, REFERENCE_EMITTER_TECHNOLOGIES, ("Performance", "emission_factor")
)
# Fertilizers sectors: hardcode emission_factor = 1 (t CO2 == t product) rather than
# auto-reading it from the source JSONs above. FertilizerCombustionEmitter.json's own
# Performance.emission_factor happens to already be 1, but FertilizerSMREmitter.json's
# is 0 -- that field there means something different (it's a CONV3 input-sized
# conversion tech with no separate "process emissions" term, since all its CO2 is
# already accounted for as its own CO2captured output), so it must not be auto-read as
# this sector's t-CO2-per-t-product conversion factor.
sector_emission_factor["FertilizersCombustion"] = 1.0
sector_emission_factor["FertilizersSMR"] = 1.0

#----- Flue-gas CO2 concentration per sector -----#
# Used to size the generic MEA CCS size range (assign_mea_technology). Also computed
# once, independent of scenario.
print("Loading sector CO2 concentrations from emitter technology JSONs...")
co2_concentration_by_type = load_sector_reference_values(
    path_files_technologies, REFERENCE_EMITTER_TECHNOLOGIES, ("Performance", "ccs", "co2_concentration")
)


def enforce_single_cement_technology(m: "adopt.ModelHub", period: str = "period1") -> list:
    """
    Forces mutual exclusivity, per node, between the two cement capture
    routes the "technology_selection" scenarios offer as candidates:
    CementEmitter_existing's MEA retrofit (var_size_ccs) and a newly-built
    CementHybridCCS plant (var_size).

    Without this, the optimizer routinely splits one node's clinker demand
    across BOTH simultaneously -- e.g. 40% via the existing plant with its
    own MEA retrofit installed and independently capturing ~90% of that
    share, 60% via a separately-built oxyfuel-hybrid plant capturing ~90% of
    its own share -- i.e. two fully capitalized, independently operating CCS
    systems at one physical site. That was confirmed present at every single
    cement node in the 2026-09-14 technology_selection rerun (see session
    notes), not a rounding artifact: shares ranged 20/80 to 68/32, and each
    side's own capture ratio matched MEA/oxyfuel's normal design rate.

    Deliberately does NOT force CementEmitter_existing's own clinker output
    to zero under the hybrid route -- var_size_ccs is the MEA retrofit's own
    capture capacity, a variable distinct from the host plant's base clinker
    capacity (which is a fixed existing-asset parameter, not a decision
    variable here -- see technology.py's _define_size: existing=1 and
    decommission="impossible" together fix it). So the existing plant may
    still produce clinker without capturing it under y=0; only having a
    SEPARATE, simultaneously-active CCS installation on top of the new
    hybrid plant is what this rules out.

    Implemented as an external, standard-Pyomo big-M exclusivity constraint
    added directly to the live model (ModelHub.model is a plain dict of
    pyomo.ConcreteModel objects) between construct_balances() and solve() --
    no changes to adopt_net0 itself. Auto-detects which nodes actually offer
    both technologies (only "technology_selection"/"technology_selection_
    wasteCaL" do), so it is a no-op (returns []) for every other scenario in
    SCENARIOS and is safe to call unconditionally.

    :param m: a ModelHub with construct_model() and construct_balances()
        already called (but not yet solve()).
    :param period: investment period name to apply this to.
    :return: list of node names the constraint was actually applied to.
    """
    model = m.model[m.info_solving_algorithms["aggregation_model"]]
    b_period = model.periods[period]

    dual_nodes = [
        node for node in b_period.node_blocks
        if "CementEmitter_existing" in b_period.node_blocks[node].tech_blocks_active
        and "CementHybridCCS" in b_period.node_blocks[node].tech_blocks_active
    ]
    if not dual_nodes:
        return []

    model.set_cement_dual_nodes = pyo.Set(initialize=dual_nodes)
    model.var_cement_route = pyo.Var(model.set_cement_dual_nodes, domain=pyo.Binary)

    def _mea_limit(m_, node):
        b_tec = b_period.node_blocks[node].tech_blocks_active["CementEmitter_existing"]
        return b_tec.var_size_ccs <= b_tec.para_size_max_ccs * m_.var_cement_route[node]

    def _hybrid_limit(m_, node):
        b_tec = b_period.node_blocks[node].tech_blocks_active["CementHybridCCS"]
        return b_tec.var_size <= b_tec.para_size_max * (1 - m_.var_cement_route[node])

    model.const_cement_mea_exclusive = pyo.Constraint(
        model.set_cement_dual_nodes, rule=_mea_limit
    )
    model.const_cement_hybrid_exclusive = pyo.Constraint(
        model.set_cement_dual_nodes, rule=_hybrid_limit
    )
    return dual_nodes


def enforce_minimum_pipeline_capacity(m: "adopt.ModelHub", min_capacities: dict,
                                      period: str = "period1") -> list:
    """
    For each (node_from, node_to) arc in min_capacities, the summed size of all
    pipeline size classes (CO2_Pipeline_small/medium/large) on that arc must be at
    least the given capacity in t/h. A size above 0 already forces the class's
    installation binary to 1 (dis_installation), so the arc is built.

    Added to the live model between construct_balances() and solve(), like
    enforce_single_cement_technology.

    :param m: a ModelHub with construct_model() and construct_balances() called
    :param dict min_capacities: {(node_from, node_to): minimum capacity in t/h}
    :param period: investment period name
    :return: list of (node_from, node_to, capacity, size classes) applied
    """
    if not min_capacities:
        return []
    model = m.model[m.info_solving_algorithms["aggregation_model"]]
    b_period = model.periods[period]
    pipelines = [f"CO2_Pipeline_{size_class}" for size_class in PIPELINE_SIZE_CLASSES]

    model.const_minimum_pipeline_capacity = pyo.ConstraintList()
    applied = []
    for (node_from, node_to), capacity in min_capacities.items():
        arcs = {
            netw: b_period.network_block[netw].arc_block[node_from, node_to]
            for netw in pipelines
            if netw in b_period.network_block
            and (node_from, node_to) in b_period.network_block[netw].set_arcs
        }
        if not arcs:
            raise ValueError(
                f"Minimum pipeline capacity: no pipeline arc {node_from} -> {node_to} in "
                f"the model (run data_process/updated_network/add_pipeline_arcs.py)"
            )
        max_capacity = sum(pyo.value(arc.para_size_max) for arc in arcs.values())
        if max_capacity < capacity:
            raise ValueError(
                f"Minimum pipeline capacity {capacity} t/h on {node_from} -> {node_to} "
                f"exceeds the summed size_max of its pipeline classes ({max_capacity} t/h)"
            )
        model.const_minimum_pipeline_capacity.add(
            sum(arc.var_size for arc in arcs.values()) >= capacity
        )
        applied.append((node_from, node_to, capacity, list(arcs)))
    return applied


def remove_pipeline_routes(network_pipeline: pd.DataFrame, network_location: pd.DataFrame,
                           routes: list) -> pd.DataFrame:
    """
    Sets the pipeline distance of each (node_name, node_name) pair in routes to 0, in
    both directions. network_pipeline is the node_id-indexed 'pipeline' sheet
    (0 = no connection, >0 = distance), network_location the 'nodes' sheet
    (node_id index, stripped node_name). The connection matrices of the three
    pipeline size classes are built from this matrix, and adopt_net0 only creates
    an arc where the connection matrix is 1, so a zeroed route can never be built.
    """
    name_to_id = {name: node_id for node_id, name in network_location["node_name"].items()}
    network_pipeline = network_pipeline.copy()
    for name_a, name_b in routes:
        missing = [name for name in (name_a, name_b) if name not in name_to_id]
        if missing:
            raise ValueError(f"Excluded pipeline route {name_a} - {name_b}: node(s) "
                             f"{missing} not found in {node_metrics_file}")
        id_a, id_b = name_to_id[name_a], name_to_id[name_b]
        was_connected = network_pipeline.at[id_a, id_b] > 0 or network_pipeline.at[id_b, id_a] > 0
        network_pipeline.at[id_a, id_b] = 0
        network_pipeline.at[id_b, id_a] = 0
        print(f"  Pipeline route removed: {name_a} <-> {name_b}"
              f"{'' if was_connected else ' (was not connected)'}")
    return network_pipeline


def check_pipeline_capex(network_pipeline: pd.DataFrame, path_network_capex: Path):
    """
    Raises if a pipeline arc of the node_id-indexed 'pipeline' sheet has no capex
    (gamma1 and gamma2 both 0) in a size class's
    gamma_defined_per_arc_pipeline_{size}.xlsx: it would be free to build. This
    happens e.g. when pipeline_capex_per_arc_calculator.py is rerun after
    add_pipeline_arcs.py without running add_pipeline_arcs.py again.
    """
    arcs = [(a, b) for a in network_pipeline.index for b in network_pipeline.columns
            if network_pipeline.at[a, b] > 0]
    for size_class in PIPELINE_SIZE_CLASSES:
        gamma_file = path_network_capex / f"gamma_defined_per_arc_pipeline_{size_class}.xlsx"
        gamma1 = pd.read_excel(gamma_file, sheet_name="gamma1", index_col=0)
        gamma2 = pd.read_excel(gamma_file, sheet_name="gamma2", index_col=0)
        free = [(a, b) for a, b in arcs if gamma1.at[a, b] <= 0 and gamma2.at[a, b] <= 0]
        if free:
            raise ValueError(f"Pipeline arcs without capex in {gamma_file} (node_id from -> to): "
                             f"{free}. Run data_process/updated_network/add_pipeline_arcs.py.")


def add_new_technology_to_nodes(input_data_path: Path, tech_name: str, nodes: list,
                                 period: str = "period1"):
    """
    Appends tech_name to the "new" technologies of each node in nodes, by editing
    that node's Technologies.json (as written by assign_ccs_technologies_debug).
    Must be called before copy_technology_data_custom, which then copies the
    technology's JSON into the node's technology_data folder.
    """
    for node in nodes:
        tech_file_path = input_data_path / period / "node_data" / node / "Technologies.json"
        if not tech_file_path.exists():
            raise FileNotFoundError(f"Technologies.json not found for node '{node}': {tech_file_path}")
        with open(tech_file_path, "r") as f:
            technologies_at_node = json.load(f)
        if tech_name not in technologies_at_node["new"]:
            technologies_at_node["new"].append(tech_name)
        with open(tech_file_path, "w") as f:
            json.dump(technologies_at_node, f, indent=4)
        print(f"  Added {tech_name} as new technology at {node}")


def set_constant_injection(input_data_path: Path, injection_rate_tolerance: float,
                            period: str = "period1"):
    """
    Enables the Sink constant injection rate constraint (injection between
    (1 - tolerance) * injection capacity and the injection capacity in every
    timestep) in every node's copy of the permanent storage JSON. Edits the
    case-study copies only, so the source JSON in italy_data stays unchanged.
    """
    tech_files = list((input_data_path / period / "node_data").glob(
        f"*/technology_data/{PERMANENT_STORAGE_TECHNOLOGY}.json"
    ))
    if not tech_files:
        raise FileNotFoundError(f"No {PERMANENT_STORAGE_TECHNOLOGY}.json found under {input_data_path}")
    for tech_file in tech_files:
        with open(tech_file, "r") as f:
            tec_data = json.load(f)
        tec_data["Flexibility"]["injection_rate_is_constant"] = 1
        tec_data["Flexibility"]["injection_rate_tolerance"] = injection_rate_tolerance
        with open(tech_file, "w") as f:
            json.dump(tec_data, f, indent=4)
        print(f"  Constant injection (tolerance {injection_rate_tolerance}) set in {tech_file}")


def disable_ccs_retrofit(input_data_path: Path, tech_names: list, period: str = "period1"):
    """
    Disables the generic MEA retrofit (Performance.ccs.possible = 0) in every node's
    copy of the given technologies' JSONs, so they can only run unabated. Must be
    called after update_emitter_ccs_references, which sets possible = 1. Edits the
    case-study copies only, so the source JSONs in italy_data stay unchanged.
    """
    for tech_name in tech_names:
        tech_files = list((input_data_path / period / "node_data").glob(
            f"*/technology_data/{tech_name}.json"
        ))
        if not tech_files:
            raise FileNotFoundError(f"No {tech_name}.json found under {input_data_path}")
        for tech_file in tech_files:
            with open(tech_file, "r") as f:
                tec_data = json.load(f)
            if "ccs" not in tec_data.get("Performance", {}):
                continue
            tec_data["Performance"]["ccs"]["possible"] = 0
            with open(tech_file, "w") as f:
                json.dump(tec_data, f, indent=2)
        print(f"  CCS retrofit disabled for {tech_name} at {len(tech_files)} node(s)")


def _all_variables(model):
    """All variables of the model, including the GDP indicator binaries on Disjuncts."""
    return model.component_data_objects(pyo.Var, descend_into=(pyo.Block, gdp.Disjunct))


def fix_warmstart_design(m: "adopt.ModelHub", design: dict, period: str = "period1") -> list:
    """
    Fixes the technology design of a WARMSTART_DESIGNS entry:

    - design["cement"] == "oxyfuel": every CementHybridCCS is built at the clinker
      capacity of the node's existing cement plant, without MEA retrofit on the
      existing plant (var_cement_route = 0 in enforce_single_cement_technology)
    - design["cement"] == "mea": MEA retrofit on the existing cement plant, no
      CementHybridCCS (var_cement_route = 1)
    - design["waste"] == "mea": MEA retrofit on every existing waste plant, no
      WasteCaL_CCS capture unit (var_size_cal = 0)
    - design["waste"] == "cal": WasteCaL_CCS capture unit at full capture capacity
      (waste throughput x capture factor) at every waste plant, no MEA retrofit
    - every other existing emitter with a CCS option gets its MEA retrofit
    - waste plants in design["no_capture_nodes"] get no capture unit at all

    Network design and operation stay free. Variables are only fixed if they are
    not already fixed, and returned so the caller can unfix them afterwards.

    :param m: a ModelHub with construct_model(), construct_balances() and
        enforce_single_cement_technology() already called
    :param dict design: WARMSTART_DESIGNS entry
    :param str period: investment period name
    :return: list of the variables this function fixed
    """
    model = m.model[m.info_solving_algorithms["aggregation_model"]]
    b_period = model.periods[period]
    no_capture_nodes = design["no_capture_nodes"]

    missing = set(no_capture_nodes) - set(b_period.node_blocks)
    if missing:
        raise ValueError(f"Warm-start no_capture_nodes not in the model: {sorted(missing)}")

    fixed = []

    def _fix(var, value):
        if not var.fixed:
            var.fix(value)
            fixed.append(var)

    def _fix_mea(b_tec, installed):
        _fix(b_tec.dis_installation_ccs[1].binary_indicator_var, 1 if installed else 0)
        _fix(b_tec.dis_installation_ccs[0].binary_indicator_var, 0 if installed else 1)

    counts = {"MEA": 0, "no capture": 0, "oxyfuel": 0, "CaL": 0}
    for node in b_period.node_blocks:
        tech_blocks = b_period.node_blocks[node].tech_blocks_active
        no_capture = node in no_capture_nodes
        for tec in tech_blocks:
            b_tec = tech_blocks[tec]
            if tec == "CementHybridCCS":
                if design["cement"] == "oxyfuel":
                    clinker_capacity = pyo.value(tech_blocks["CementEmitter_existing"].var_size)
                    _fix(b_tec.var_size, min(clinker_capacity, pyo.value(b_tec.para_size_max)))
                    counts["oxyfuel"] += 1
                else:
                    _fix(b_tec.var_size, 0)
            elif tec == "WasteCaL_CCS":
                if design["waste"] == "cal" and not no_capture:
                    tec_data = m.data.technology_data[period][node][tec]
                    capture_factor = b_tec.var_size_cal.ub / pyo.value(b_tec.para_size_max)
                    size_cal = tec_data.performance_data["prod_capacity_wte"] * capture_factor
                    _fix(b_tec.var_size_cal, min(size_cal, b_tec.var_size_cal.ub,
                                                 max(tec_data.economics["bp_x_capex_cal"])))
                    counts["CaL"] += 1
                else:
                    _fix(b_tec.var_size_cal, 0)
                    if no_capture:
                        counts["no capture"] += 1
            elif b_tec.find_component("dis_installation_ccs") is not None:
                if tec == "CementEmitter_existing" and "CementHybridCCS" in tech_blocks:
                    installed = design["cement"] == "mea"
                elif tec.startswith("WasteToEnergyEmitter"):
                    installed = design["waste"] == "mea" and not no_capture
                    if no_capture:
                        counts["no capture"] += 1
                else:
                    installed = True
                _fix_mea(b_tec, installed)
                if installed:
                    counts["MEA"] += 1

    if model.find_component("var_cement_route") is not None:
        for node in model.set_cement_dual_nodes:
            _fix(model.var_cement_route[node], 1 if design["cement"] == "mea" else 0)

    print(f"  Warm-start design: MEA retrofit at {counts['MEA']} emitters, oxyfuel "
          f"hybrid at {counts['oxyfuel']} cement plants, CaL at {counts['CaL']} waste "
          f"plants, no capture at {counts['no capture']} waste plants "
          f"({len(fixed)} variables fixed)")
    return fixed


def solve_warmstart_design(m: "adopt.ModelHub", design_name: str):
    """
    Solves the model with the WARMSTART_DESIGNS[design_name] technology design fixed
    (fix_warmstart_design), for at most WARMSTART_DESIGN_TIME_LIMIT_H hours, then
    unfixes it again. The solution stays loaded in the Pyomo variables, so the
    following m.solve() hands it to Gurobi as a complete (and therefore feasible)
    MIP start. The fixed-design run is written as its own result folder, with
    "_ws" appended to the case name (kept short: the longer "_warmstart_design"
    pushed technology_selection_wasteCaL's h5 path on the network drive past
    Windows' 260-character limit, so writing the results failed).

    For emissions_minC, the fixed-design run only minimizes emissions
    (emissions_net): that is the solve the start is meant for, and the following
    cost-minimizing solve starts from the emission-minimizing one anyway.

    :param m: a ModelHub ready to solve (enforce_single_cement_technology applied)
    :param str design_name: key of WARMSTART_DESIGNS
    """
    print(f"\nBuilding warm start: solving with the '{design_name}' design fixed "
          f"(time limit {WARMSTART_DESIGN_TIME_LIMIT_H} h)")
    fixed = fix_warmstart_design(m, WARMSTART_DESIGNS[design_name])

    config = m.data.model_config
    original = {
        "timelim": config["solveroptions"]["timelim"]["value"],
        "case_name": config["reporting"]["case_name"]["value"],
        "objective": config["optimization"]["objective"]["value"],
    }
    config["solveroptions"]["timelim"]["value"] = WARMSTART_DESIGN_TIME_LIMIT_H
    config["reporting"]["case_name"]["value"] = f"{original['case_name']}_ws"
    if original["objective"] == "emissions_minC":
        config["optimization"]["objective"]["value"] = "emissions_net"
    try:
        m.solve()
    finally:
        config["solveroptions"]["timelim"]["value"] = original["timelim"]
        config["reporting"]["case_name"]["value"] = original["case_name"]
        config["optimization"]["objective"]["value"] = original["objective"]
        for var in fixed:
            var.unfix()


def start_cost_stage_from(m: "adopt.ModelHub", source_case: str, design_only: bool = False):
    """
    For objective emissions_minC, ModelHub._optimize_costs_minE first minimizes
    emissions, then minimizes cost under the resulting emission limit, starting from
    the first solve's solution. This makes the cost solve start from source_case's
    saved values instead (load_warmstart_values), loaded right before it.

    Wraps the ModelHub instance's _optimize_cost, which _optimize_costs_minE calls
    for its second solve only.

    :param m: a ModelHub ready to solve
    :param str source_case: case name of the run to start from
    :param bool design_only: only load the design variables
    """
    optimize_cost = m._optimize_cost

    def optimize_cost_from_source():
        print(f"\nCost-minimizing solve: starting from the saved run of '{source_case}'")
        load_warmstart_values(m, source_case, design_only=design_only)
        return optimize_cost()

    m._optimize_cost = optimize_cost_from_source


def save_variable_values(m: "adopt.ModelHub"):
    """
    Saves all variable values of the last solution to VARIABLE_VALUES_FILE in that
    solve's result folder, so later scenarios can warm start from it.
    """
    model = m.model[m.info_solving_algorithms["aggregation_model"]]
    values = {var.name: var.value for var in _all_variables(model) if var.value is not None}
    if not values:
        print("  No solution values to save for warm starts")
        return
    path = Path(m.last_solve_info["result_folder_path"]) / VARIABLE_VALUES_FILE
    pd.Series(values).to_pickle(path)
    print(f"  Saved {len(values)} variable values for warm starts to {path}")


def load_warmstart_values(m: "adopt.ModelHub", source_case: str,
                          design_only: bool = False) -> bool:
    """
    Loads the variable values saved by the latest finished run of source_case
    ("tax{carbon_tax}_{objective}_{scenario_name}") into the model, matched by
    variable name; Pyomo then passes them to Gurobi as MIP start. Variables that do
    not exist in the source run stay empty, and Gurobi tries to complete the start.

    :param m: a ModelHub ready to solve
    :param str source_case: case name of the run to start from
    :param bool design_only: only load the design variables
        (WARMSTART_DESIGN_VARIABLES), not the operation
    :return: True if values were loaded, False if no saved run was found
    """
    candidates = sorted(
        Path("Results_CCSchainOptimization").glob(f"*/*_{source_case}-*/{VARIABLE_VALUES_FILE}"),
        key=lambda path: path.parent.name,  # folder names start with the run's timestamp
    )
    if not candidates:
        print(f"  No saved run of '{source_case}' found -- solving without warm start")
        return False
    source = candidates[-1]
    values = pd.read_pickle(source).to_dict()
    if design_only:
        values = {name: value for name, value in values.items()
                  if WARMSTART_DESIGN_VARIABLES.search(name)}

    model = m.model[m.info_solving_algorithms["aggregation_model"]]
    n_vars, n_set = 0, 0
    for var in _all_variables(model):
        if var.fixed:
            continue
        n_vars += 1
        value = values.get(var.name)
        if value is not None:
            var.set_value(value, skip_validation=True)
            n_set += 1
    print(f"\nWarm start from {source}{' (design only)' if design_only else ''}: "
          f"{n_set}/{n_vars} variables set")
    return True


def run_scenario(scenario_name: str, tech_for_cement: list, tech_for_waste: list,
                  objective: str = "costs", carbon_tax: int = None,
                  flatten_profiles: bool = False, nr_dd_days: int = None,
                  injection_rate_tolerance: float = None,
                  temporary_storage_nodes: list = None,
                  warmstart: str = None, warmstart_design_only: bool = False,
                  gurobi_parameters: dict = None, ccs_retrofit_disabled: list = None,
                  warmstart_cost_stage: bool = False):
    """
    Runs the full CCS-chain data-preparation + optimization pipeline for one
    emitter-technology scenario (a choice of cement and waste technology).

    Writes its case-study input data to Italy_CaseStudy/<short case name>/ and its
    results to Results_CCSchainOptimization/<scenario_name>/, so multiple scenarios
    can be run back to back without overwriting each other. Several scenarios may
    share the same scenario_name but differ in objective and/or carbon_tax (see
    SCENARIOS) -- their results still land in the same
    Results_CCSchainOptimization/<scenario_name>/ folder but stay distinguishable
    since case_name embeds both the objective and the carbon_tax level in every
    result sub-folder's timestamp prefix.

    :param str scenario_name: folder-safe name identifying this scenario
    :param list tech_for_cement: technology name(s) to use for the Cement sector
        (e.g. ["CementEmitter"] or ["CementHybridCCS"])
    :param list tech_for_waste: technology name(s) to use for the Waste sector,
        matched by FILENAME under italy_data/technologies/Emitter/, not by the JSON's
        own "tec_type" (e.g. ["WasteToEnergyEmitter"] or ["WasteCaL_CCS"] -- the
        latter's tec_type is "WasteToEnergyCaLCCS", a different string from its
        filename)
    :param str objective: AdOpT-NET0 optimization objective, "costs" or
        "emissions_minC".
    :param int carbon_tax: euro per tonne CO2 to apply to this scenario. Defaults
        to the module-level default_carbon_tax if not given.
    :param bool flatten_profiles: if True, replace every hourly demand and
        electricity/heat price profile with its own annual average (see
        update_carrier_data's docstring) to remove hourly variance while preserving
        annual totals.
    :param int nr_dd_days: overrides the module-level nr_DD_days for this scenario's
        number of typical/design days, if given.
    :param float injection_rate_tolerance: if given, the permanent storage sink must
        inject between (1 - injection_rate_tolerance) * injection capacity and the
        injection capacity in every timestep (see set_constant_injection).
    :param list temporary_storage_nodes: node names at which the temporary CO2
        buffer storage (TEMPORARY_STORAGE_TECHNOLOGY) is offered as a new technology.
    :param str warmstart: a key of WARMSTART_DESIGNS, or the case name of an
        earlier run to start from (see the "warmstart" key described above SCENARIOS).
    :param bool warmstart_design_only: with a case-name warmstart, only start from
        that run's design (see load_warmstart_values).
    :param dict gurobi_parameters: extra Gurobi parameters for this scenario, added
        on top of gurobi_extra_parameters.
    :param list ccs_retrofit_disabled: technology names (e.g. ["WasteToEnergyEmitter"])
        whose MEA retrofit is disabled, so they can only run unabated (see
        disable_ccs_retrofit).
    :param bool warmstart_cost_stage: for emissions_minC with a case-name warmstart,
        also start the cost-minimizing solve from that run (see start_cost_stage_from).
    """
    if carbon_tax is None:
        carbon_tax = default_carbon_tax

    print("\n" + "=" * 80)
    print(f"SCENARIO: {scenario_name}  (cement={tech_for_cement}, waste={tech_for_waste}, "
          f"objective={objective}, carbon_tax={carbon_tax})")
    print("=" * 80)

    technology_selection = {
        "Cement": tech_for_cement,
        "Waste": tech_for_waste,
        "Refining": tech_for_refining,
        "Other": tech_for_other,
        "Lime": tech_for_lime,
        "FertilizersCombustion": tech_for_fertilizers_combustion,
        "FertilizersSMR": tech_for_fertilizers_smr,
    }

    if tech_as_existing:
        for sector, techs in technology_selection.items():
            # At most one NON-ALWAYS_NEW technology per sector -- that's the one
            # that would be assigned "existing" (a node's 'existing' plant can't
            # be two technologies at once). Any number of ALWAYS_NEW_TECHNOLOGIES
            # (CementHybridCCS/WasteCaL_CCS) may additionally be listed alongside
            # it -- they're always assigned "new" regardless of tech_as_existing
            # (see assign_ccs_technologies_debug), so offering one as a genuine
            # cost-competing alternative to the sector's existing baseline is fine.
            baseline_candidates = [t for t in techs if t not in ALWAYS_NEW_TECHNOLOGIES]
            if len(baseline_candidates) > 1:
                raise ValueError(
                    f"tech_as_existing=True requires at most one non-ALWAYS_NEW_TECHNOLOGIES "
                    f"technology per sector (a node's 'existing' plant can't be two "
                    f"technologies at once), but '{sector}' has {len(baseline_candidates)}: "
                    f"{baseline_candidates}. Trim it to one, or set tech_as_existing=False."
                )

    #----- Create folder for results -----#
    result_path = f"./Results_CCSchainOptimization/{scenario_name}"
    Path(result_path).mkdir(parents=True, exist_ok=True)
    # Create input data path and optimisation templates
    # One folder per case (not per scenario name): the tax levels and objectives of
    # one scenario name can then run in parallel without overwriting each other's
    # input data. The name is shortened (e.g. "250_em_techsel_wasteCaL") because the
    # node/technology file paths inside it are up to 111 characters long, and on the
    # server's network share the full case name pushed them past Windows' 260
    # character path limit.
    short_objective = {"costs": "cost", "emissions_minC": "em"}.get(objective, objective)
    short_name = scenario_name.replace("technology_selection", "techsel")
    input_data_path = Path("Italy_CaseStudy") / f"{carbon_tax}_{short_objective}_{short_name}"
    input_data_path.mkdir(parents=True, exist_ok=True)
    adopt.create_optimization_templates(input_data_path)

    network_location = pd.read_excel(path_files_node_flux/node_metrics_file, index_col=0, sheet_name='nodes') # nodes
    network_emission_flux = pd.read_excel(path_files_node_flux/node_metrics_file, index_col=0, sheet_name='nodes') # annual emission fluxes
    network_pipeline = pd.read_excel(path_files_node_flux/node_metrics_file, index_col=0, sheet_name='pipeline') # pipeline connection and distance
    network_truck = pd.read_excel(path_files_node_flux/node_metrics_file, index_col=0, sheet_name='truck') # truck connection and distance
    network_railway = pd.read_excel(path_files_node_flux/node_metrics_file, index_col=0, sheet_name='railway') # train connection and distance

    electricity_price = pd.read_csv(path_files_electricity/"electricity_prices_hourly_2024.csv")
    electricity_price = electricity_price.drop(index=range(1416, 1440)).reset_index(drop=True) #2024 is leap year


    network_location['node_type'] = network_location['node_type'].str.strip()
    network_emission_flux['node_type'] = network_emission_flux['node_type'].str.strip()
    # Some node_metrics_paper.xlsx entries carry stray leading/trailing whitespace in
    # node_name (e.g. "Unicalce Val Brembilla Lime " with a trailing space) -- strip it
    # here too, otherwise it silently breaks the "{node_type} - {node_name}" lookup key
    # used against emission_profile_emitters.xlsx (create_syntetic_profiles.py strips
    # node_name before building that same key, so an unstripped name here would never
    # match).
    network_location['node_name'] = network_location['node_name'].str.strip()
    network_emission_flux['node_name'] = network_emission_flux['node_name'].str.strip()

    node_names = network_location['node_name'].unique().tolist()

    # Remove the excluded pipeline routes before the size-class matrices are
    # derived from network_pipeline (see "Add networks" below)
    network_pipeline = remove_pipeline_routes(network_pipeline, network_location,
                                              EXCLUDED_PIPELINE_ROUTES)
    check_pipeline_capex(network_pipeline, path_files_network_capex)

    # Print all node names to spot any remaining issues
    print("All node names after stripping:")
    for i, name in enumerate(node_names):
        print(f"  [{i}] repr: {repr(name)}")  # repr() reveals hidden spaces/chars

    #----- Calculate annual emission values -----#
    # Calculate the actual annual emission values using the specified formula logic
    network_emission_flux = calculate_annual_emission_values(network_emission_flux, path_files_node_flux)

    #----- Calculate emitter capacities -----#
    # Calculate initial capacities for emitter technologies based on annual emissions and emission factors
    # Using tonnes/hour units (appropriate for emitters that produce physical products)
    print("Calculating emitter capacities based on annual emissions and emission factors...")
    network_emission_flux = calculate_emitter_capacities(network_emission_flux, sector_emission_factor)

    #----- Update topology json with carriers assignment -----#
    # Assign carriers to nodes based on their types
    assign_carriers_to_nodes(input_data_path, network_location, network_emission_flux,
                              technology_selection)

    adopt.create_input_data_folder_template(input_data_path)

    # Update configmodel json
    with open(input_data_path / "ConfigModel.json", "r") as json_file:
        configuration = json.load(json_file)
    configuration["optimization"]["objective"]["value"] = objective # set optimization objective
    configuration["solveroptions"]["mipgap"]["value"] = 0.015 # set MILP gap
    configuration["solveroptions"]["timelim"]["value"] = 100 # set solver time limit (hours)
    configuration["solveroptions"]["gurobi_extra_parameters"] = {
        "description": "Further Gurobi parameters passed to the solver as is.",
        "value": {**gurobi_extra_parameters, **(gurobi_parameters or {})},
    }
    configuration['optimization']['typicaldays']['N']['value'] = nr_dd_days if nr_dd_days is not None else nr_DD_days
    configuration['optimization']['typicaldays']['method']['value'] = 1  # cluster demand/balances too (see IIS diagnosis: method 2 forced identical clinker output across hours mapped to the same typical day despite differing demand)
    configuration['reporting']['save_summary_path']['value'] = result_path
    configuration['reporting']['save_path']['value'] = result_path
    # tax{carbon_tax} prefixed BEFORE "{objective}_{scenario_name}" (rather than
    # appended after) so existing glob patterns like ccs_chain_plots.find_run_h5's
    # "*_{objective}_{scenario_name}-*" still match -- they only require that
    # suffix to appear somewhere in the folder name, not that it start there.
    configuration['reporting']['case_name']['value'] = f"tax{carbon_tax}_{objective}_{scenario_name}"

    with open(input_data_path / "ConfigModel.json", "w") as json_file:
        json.dump(configuration, json_file, indent=4)

    #----- Define node locations -----#
    node_location = pd.read_csv(input_data_path / "NodeLocations.csv", sep=';', index_col=0, header=0)

    for node in node_names:
        node_row = network_location[network_location['node_name'] == node]
        if not node_row.empty:
            node_location.at[node, 'lon'] = node_row['longitude'].values[0]
            node_location.at[node, 'lat'] = node_row['latitude'].values[0]
            node_location.at[node, 'alt'] = node_row['altitude'].values[0]
        else:
            print(f"Warning: Node {node} not found in network_location dataframe")

    node_location = node_location.reset_index()
    node_location.to_csv(input_data_path / "NodeLocations.csv", sep=';', index=False)

    #----- Add technologies for nodes -----#
    # Assign MEA technology to network_emission_flux (now using calculated annual_emission values)
    network_emission_flux = assign_mea_technology(network_emission_flux, path_data_case_study, co2_concentration_by_type)

    # Then assign CCS technologies, passing both DataFrames
    # Note: This now uses the calculated capacities from calculate_emitter_capacities()
    assign_ccs_technologies_debug(network_location, network_emission_flux, path_data_case_study, input_data_path,
                                   technology_selection, tech_as_existing)

    if temporary_storage_nodes:
        add_new_technology_to_nodes(input_data_path, TEMPORARY_STORAGE_TECHNOLOGY, temporary_storage_nodes)


    # ===== DEBUG 1: After assign_ccs_technologies() =====
    print("\nDEBUG: Checking Technologies.json files after assignment...")

    # Check a few key nodes to see what's in their Technologies.json files
    debug_nodes = ["Piacenza", "LOMELLINA ENERGIA", "Eni S.p.A Casalborsetti "]  # Mix of emitter and storage nodes

    for node in debug_nodes:
        tech_file_path = input_data_path / "period1" / "node_data" / node / "Technologies.json"
        if tech_file_path.exists():
            with open(tech_file_path, "r") as f:
                tech_data = json.load(f)
            print(f"  {node}:")
            print(f"    existing: {tech_data.get('existing', 'NOT_FOUND')}")
            print(f"    existing types: {[type(v).__name__ for v in tech_data.get('existing', {}).values()]}")
            print(f"    new: {tech_data.get('new', 'NOT_FOUND')}")
            print(f"    new type: {type(tech_data.get('new', 'NOT_FOUND')).__name__}")

            # Check if there are any binary/bytes objects
            for section, data in tech_data.items():
                if isinstance(data, dict):
                    for key, value in data.items():
                        if isinstance(value, bytes):
                            print(f"    FOUND BYTES: {section}.{key} = {value}")
                elif isinstance(data, list):
                    for i, item in enumerate(data):
                        if isinstance(item, bytes):
                            print(f"    FOUND BYTES: {section}[{i}] = {item}")
        else:
            print(f"  {node}: Technologies.json not found")

    # Copy over technology files using our custom function -- each copied JSON already
    # carries its own real Performance.emission_factor / ccs.co2_concentration, since
    # those are read (not overwritten) from the source templates; see
    # sector_emission_factor / co2_concentration_by_type above.
    copy_technology_data_custom(input_data_path, path_files_technologies, network_emission_flux)

    if injection_rate_tolerance is not None:
        set_constant_injection(input_data_path, injection_rate_tolerance)

    # Update CCS references in emitter technologies to match determined MEA sizes
    update_emitter_ccs_references(input_data_path, network_emission_flux, technology_selection, co2_concentration_by_type)

    if ccs_retrofit_disabled:
        disable_ccs_retrofit(input_data_path, ccs_retrofit_disabled)

    # CementHybridCCS.json's fixed clinker capacity (Performance.size_is_fixed == 1,
    # pinning its capex to a real, unavoidable investment) is only correct when it's
    # the sector's SOLE technology -- a genuine one-vs-another choice needs its
    # capex tied to a free decision variable instead, so the optimizer can pick zero
    # CementHybridCCS capacity where the baseline route is cheaper (see
    # free_cement_hybrid_ccs_sizing's docstring). No-op (for either call) unless
    # "CementHybridCCS" is in tech_for_cement.
    if "CementHybridCCS" in tech_for_cement:
        if len(tech_for_cement) == 1:
            update_cement_hybrid_ccs_capacities(input_data_path, network_emission_flux)
        else:
            free_cement_hybrid_ccs_sizing(input_data_path)

    # WasteCaL_CCS's fixed waste-processing capacity stays correct even when offered
    # as a choice alongside another Waste technology -- its own capex is already tied
    # to the free var_size_cal decision variable regardless of size_is_fixed (that
    # flag there only pins the cost-free waste-processing throughput, not the
    # CO2-capture capacity that actually drives cost) -- see
    # free_cement_hybrid_ccs_sizing's docstring for the contrast with CementHybridCCS.
    # No-op unless "WasteCaL_CCS" is in tech_for_waste.
    update_wastecal_ccs_capacities(input_data_path, network_emission_flux)

    #----- Add networks -----#
    # Three pipeline "size class" network technologies instead of one
    # CO2_Pipeline - each has its own JSON (italy_data/networks/
    # CO2_Pipeline_{small,medium,large}.json) and its own gamma1/gamma2 CSVs
    # (from gamma_defined_per_arc_pipeline_{small,medium,large}.xlsx below),
    # but they all reuse the same physical pipeline connectivity/distance
    # matrix (see the 'pipeline' data key mappings in defined_functions.py).
    new_network_types = ["CO2_Pipeline_small", "CO2_Pipeline_medium", "CO2_Pipeline_large", "CO2Truck", "CO2Railway"]

    with open(input_data_path / "period1" / "Networks.json", "r") as json_file:
        networks = json.load(json_file)
    networks["new"] = new_network_types

    with open(input_data_path / "period1" / "Networks.json", "w") as json_file:
        json.dump(networks, json_file, indent=4)

    # Since there are no existing networks, simply remove all template from the network folder
    os.remove(input_data_path / "period1" / "network_topology" / "existing" / "connection.csv")
    os.remove(input_data_path / "period1" / "network_topology" / "existing" / "distance.csv")
    os.remove(input_data_path / "period1" / "network_topology" / "existing" / "size.csv")

    # Make folders for the new networks
    for network_type in new_network_types:
        os.makedirs(input_data_path / "period1" / "network_topology" / "new" / network_type, exist_ok=True)

    # Prepare network data dictionary for the updated functions
    # Each matrix contains values where: 0 = no connection, >0 = connected with distance value
    network_data_dict = {
        'pipeline': network_pipeline,
        'truck': network_truck,
        'railway': network_railway
    }

    #----- Apply per-pipeline-size-class connection overrides -----#
    # Curated via italy_data/geographical_feature/network_connections_dashboard.py
    # (Pipeline size classes tab) - lets
    # you remove specific arcs from an individual pipeline size class (e.g.
    # never build 'large' on an arc that only ever carries a small emitter's
    # flow), instead of every class sharing the exact same flat connectivity.
    # A no-op per class until an override is actually saved for it (falls
    # back to the shared 'pipeline' connectivity).
    pipeline_class_connections_path = path_files_network_capex / "pipeline_size_class_connections.xlsx"
    for size_class in PIPELINE_SIZE_CLASSES:
        network_data_dict[f"pipeline_{size_class}"] = load_pipeline_class_connection_matrix(
            pipeline_class_connections_path, size_class, network_pipeline
        )

    print("\nConverting network data indices to match topology...")
    network_data_dict = convert_network_data_indices_to_names(network_data_dict, network_location)


    # Distance matrices (use actual values from network data)
    update_network_distance_matrix_debug(input_data_path, network_data_dict, new_network_types)

    # Connection matrices (convert >0 to 1, keep 0 as 0)
    update_network_connection_matrix(input_data_path, network_data_dict)

    # Max size arc (all networks) - using predefined size_max value, with the
    # three pipeline size classes capped at their own calibrated ceiling
    print(f"Network sizing: default = {max_transport_capacity} t/h, "
          f"pipeline size classes = {pipeline_size_class_max_capacity_t_h}")
    update_network_size_max_arcs(input_data_path, network_data_dict, max_transport_capacity,
                                  per_network_type_capacity=pipeline_size_class_max_capacity_t_h)

    # ===== DEBUG 2: After network matrix generation =====
    print("\nDEBUG: Checking network matrices after generation...")

    # Check the generated CSV files for each network type
    for network_type in new_network_types:
        print(f"  Network: {network_type}")

        # Check distance matrix
        distance_path = input_data_path / "period1" / "network_topology" / "new" / network_type / "distance.csv"
        if distance_path.exists():
            try:
                distance_df = pd.read_csv(distance_path, sep=";", index_col=0)
                print(f"    Distance matrix shape: {distance_df.shape}")
                print(f"    Distance matrix dtypes: {distance_df.dtypes.unique()}")
                print(f"    Distance matrix sample values: {distance_df.iloc[0, 0]} (type: {type(distance_df.iloc[0, 0])})")

                # Check for any string/object values
                object_cols = distance_df.select_dtypes(include=['object']).columns
                if len(object_cols) > 0:
                    print(f"    Object columns in distance: {object_cols.tolist()}")
                    for col in object_cols:
                        print(f"      Sample values in {col}: {distance_df[col].head(3).tolist()}")
            except Exception as e:
                print(f"    Error reading distance matrix: {e}")

        # Check connection matrix
        connection_path = input_data_path / "period1" / "network_topology" / "new" / network_type / "connection.csv"
        if connection_path.exists():
            try:
                connection_df = pd.read_csv(connection_path, sep=";", index_col=0)
                print(f"    Connection matrix shape: {connection_df.shape}")
                print(f"    Connection matrix dtypes: {connection_df.dtypes.unique()}")
                print(f"    Connection matrix unique values: {connection_df.values.flatten()[:10]}")
            except Exception as e:
                print(f"    Error reading connection matrix: {e}")

        # Check size_max_arcs matrix
        size_max_path = input_data_path / "period1" / "network_topology" / "new" / network_type / "size_max_arcs.csv"
        if size_max_path.exists():
            try:
                size_max_df = pd.read_csv(size_max_path, sep=";", index_col=0)
                print(f"    Size max matrix shape: {size_max_df.shape}")
                print(f"    Size max matrix dtypes: {size_max_df.dtypes.unique()}")
                print(f"    Size max matrix sample values: {size_max_df.iloc[0, 0]} (type: {type(size_max_df.iloc[0, 0])})")
            except Exception as e:
                print(f"    Error reading size_max matrix: {e}")

    # Delete the templates
    os.remove(input_data_path / "period1" / "network_topology" / "new" / "distance.csv")
    os.remove(input_data_path / "period1" / "network_topology" / "new" / "connection.csv")
    os.remove(input_data_path / "period1" / "network_topology" / "new" / "size_max_arcs.csv")

    # Copy network data and change costs
    adopt.copy_network_data(input_data_path, path_files_networks)

    #----- Process gamma sheets from gamma_defined_per_arc_pipeline_{size}.xlsx -----#
    # Process gamma sheets and save as CSV files in each pipeline size class's network folder
    gamma_pipeline_small_per_arc = process_gamma_sheets_to_csv(
        path_files_network_capex,
        input_data_path,
        network_location,
        transport_mode="pipeline_small"
    )
    gamma_pipeline_medium_per_arc = process_gamma_sheets_to_csv(
        path_files_network_capex,
        input_data_path,
        network_location,
        transport_mode="pipeline_medium"
    )
    gamma_pipeline_large_per_arc = process_gamma_sheets_to_csv(
        path_files_network_capex,
        input_data_path,
        network_location,
        transport_mode="pipeline_large"
    )

    compute_opex_var_arcs(
        path_node_metrics=path_files_node_flux / node_metrics_file,
        path_output_root=input_data_path / "period1" / "network_topology" / "new",
        discount_rate=discount_rate,
        target_year=ref_year,
    )

    #----- Update truck/railway gamma2 (capex, per arc) with the capacity-based
    #      cost model from CostsFun_Share (Oeuvray et al. 2024), escalated from
    #      their EUR_2021 basis to EUR_{ref_year} -----#
    update_capex_gamma2_per_arc(
        path_node_metrics=path_files_node_flux / node_metrics_file,
        path_output_root=input_data_path / "period1" / "network_topology" / "new",
        path_network_data=input_data_path / "period1" / "network_data",
        discount_rate=discount_rate,
        target_year=ref_year,
    )

    #----- Update carrier data with pricing, emission factors, and demands -----#
    print("Updating carrier data with hourly demand profiles...")
    update_carrier_data(
        input_data_path,
        electricity_price,
        network_emission_flux,
        path_files_technologies,
        node_names,
        co2_intensity_electricity,
        cop_hp,
        levelized_capex_hp,
        path_files_node_flux,
        electricity_import_limit,
        heat_import_limit,
        sector_emission_factor=sector_emission_factor,
        wasteIn_import_limit=wasteIn_import_limit,
        flatten_profiles=flatten_profiles,
    )

    # ----- Apply Carbon Pricing -----#
    if enable_carbon_pricing and carbon_tax > 0:
        print(f"\n" + "=" * 60)
        print(f"APPLYING CARBON PRICING: €{carbon_tax}/tonne CO2")
        print(f"=" * 60)

        # Apply carbon pricing to all nodes
        carbon_pricing_success = apply_carbon_pricing_to_all_nodes(
            input_data_path,
            carbon_tax,
            node_names
        )

        if carbon_pricing_success:
            print(f"Carbon pricing successfully applied to all {len(node_names)} nodes")
        else:
            print(f"Some nodes failed carbon pricing application")
    else:
        print(f"\nCarbon pricing disabled (carbon_tax={carbon_tax}, enabled={enable_carbon_pricing})")

    #----- Define climate data -----#
    load_climate_data_from_api_robust(input_data_path)

    #----- Build and solve optimization problem -----#
    print("Building and solving optimization problem...")

    # ===== DEBUG 3: Before optimization =====
    print("\nDEBUG: Final checks before optimization...")

    # Check topology consistency
    with open(input_data_path / "Topology.json", "r") as f:
        topology = json.load(f)

    print(f"  Topology:")
    print(f"    Nodes ({len(topology['nodes'])}): {topology['nodes']}")
    print(f"    Carriers ({len(topology['carriers'])}): {topology['carriers']}")
    print(f"    Investment periods: {topology['investment_periods']}")

    # Check if all nodes have proper directory structure
    missing_files = []
    for node in topology["nodes"]:
        node_dir = input_data_path / "period1" / "node_data" / node
        if not node_dir.exists():
            missing_files.append(f"{node}/directory")
            continue

        # Check required files
        required_files = ["Technologies.json", "ClimateData.csv", "CarbonCost.csv"]
        for req_file in required_files:
            if not (node_dir / req_file).exists():
                missing_files.append(f"{node}/{req_file}")

        # Check carrier data directory
        carrier_dir = node_dir / "carrier_data"
        if not carrier_dir.exists():
            missing_files.append(f"{node}/carrier_data/directory")
        else:
            for carrier in topology["carriers"]:
                carrier_file = carrier_dir / f"{carrier}.csv"
                if not carrier_file.exists():
                    missing_files.append(f"{node}/carrier_data/{carrier}.csv")

    if missing_files:
        print(f"  Missing files/directories: {missing_files[:10]}...")  # Show first 10
    else:
        print(f"  All required files present")

    m = adopt.ModelHub()
    m.read_data(input_data_path, start_period=0, end_period=8759)
    m.construct_model()
    m.construct_balances()
    dual_cement_nodes = enforce_single_cement_technology(m)
    if dual_cement_nodes:
        print(
            f"  Enforced cement MEA-retrofit / oxyfuel-hybrid exclusivity at "
            f"{len(dual_cement_nodes)} node(s): {dual_cement_nodes}"
        )
    for node_from, node_to, capacity, size_classes in enforce_minimum_pipeline_capacity(
            m, MINIMUM_PIPELINE_CAPACITY_T_H):
        print(f"  Minimum pipeline capacity {node_from} -> {node_to}: {capacity} t/h "
              f"(sum of {size_classes})")
    if warmstart in WARMSTART_DESIGNS:
        solve_warmstart_design(m, warmstart)
    elif warmstart:
        load_warmstart_values(m, warmstart, design_only=warmstart_design_only)
        if warmstart_cost_stage and objective == "emissions_minC":
            start_cost_stage_from(m, warmstart, design_only=warmstart_design_only)
    m.solve()
    save_variable_values(m)


if __name__ == "__main__":
    import sys

    def scenario_case_name(s):
        tax = s.get("carbon_tax", default_carbon_tax)
        return f"tax{tax}_{s.get('objective', 'costs')}_{s['name']}"

    # Optional CLI filter: `python main_italy.py technology_selection [other ...]`
    # runs only the named scenario(s); each argument is a scenario name or a case
    # name (see RUN_SCENARIOS). Without arguments, RUN_SCENARIOS is used (or the
    # full SCENARIOS list if RUN_SCENARIOS is None).
    requested_names = sys.argv[1:] or RUN_SCENARIOS
    scenarios_to_run = (
        [s for s in SCENARIOS
         if s["name"] in requested_names or scenario_case_name(s) in requested_names]
        if requested_names else SCENARIOS
    )
    if requested_names:
        known = ({s["name"] for s in SCENARIOS}
                 | {scenario_case_name(s) for s in SCENARIOS})
        missing = set(requested_names) - known
        if missing:
            raise ValueError(f"Unknown scenario name(s): {sorted(missing)}. "
                              f"Available: {sorted(known)}")
    print("### Scenarios to run:\n  "
          + "\n  ".join(scenario_case_name(s) for s in scenarios_to_run), flush=True)

    # A failing scenario (data error, solver crash, ...) is logged and skipped so
    # an unattended batch run still gets through the remaining scenarios; the
    # script exits non-zero at the end if any of them failed.
    import traceback

    failed = []
    for i, scenario in enumerate(scenarios_to_run, start=1):
        label = (f"{scenario['name']} / {scenario.get('objective', 'costs')} / "
                 f"tax {scenario.get('carbon_tax', default_carbon_tax)}")
        print(f"\n### Scenario {i}/{len(scenarios_to_run)}: {label}", flush=True)
        try:
            run_scenario(
                scenario["name"],
                scenario["tech_for_cement"],
                scenario["tech_for_waste"],
                objective=scenario.get("objective", "costs"),
                carbon_tax=scenario.get("carbon_tax"),
                flatten_profiles=scenario.get("flatten_profiles", False),
                nr_dd_days=scenario.get("nr_dd_days"),
                injection_rate_tolerance=scenario.get("injection_rate_tolerance"),
                temporary_storage_nodes=scenario.get("temporary_storage_nodes"),
                warmstart=scenario.get("warmstart"),
                warmstart_design_only=scenario.get("warmstart_design_only", False),
                gurobi_parameters=scenario.get("gurobi_parameters"),
                ccs_retrofit_disabled=scenario.get("ccs_retrofit_disabled"),
                warmstart_cost_stage=scenario.get("warmstart_cost_stage", False),
            )
        except Exception:
            traceback.print_exc()
            failed.append(label)
            print(f"### Scenario FAILED: {label} -- continuing with the next one", flush=True)

    print(f"\n### Finished: {len(scenarios_to_run) - len(failed)}/{len(scenarios_to_run)} scenarios succeeded")
    if failed:
        print("### Failed scenarios:\n  " + "\n  ".join(failed))
        sys.exit(1)
