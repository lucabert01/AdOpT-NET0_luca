import adopt_net0 as adopt
import json
import pandas as pd
from pathlib import Path
import numpy as np
import os
import parallel_cases

# Technology selection (MEA vs oxyfuel, with the option of a small MEA) with a lower fixed opex of oxyfuel.
# Same cases as main_cement.py (carbon tax vs average electricity price), but the fixed opex of oxyfuel + CPU
# (opex_fixed_oxy in CementHybridCCS.json, fraction of the up-front capex per year) is 0.04 instead of the baseline 0.077.
# The baseline data (json files in dataCaseStudy_Cement) are never modified: the new value is only written in the json
# file copied to the case study folder.

# All paths are relative to the repository, independently of where the script is launched from
os.chdir(Path(__file__).resolve().parent)

# Specify the path to your input data
casepath = parallel_cases.get_casepath("./CaseStudy_Cement_opex_sensitivity")
json_files_path = Path("dataCaseStudy_Cement/technologies_json")
json_files_path_network = Path("dataCaseStudy_Cement/network_json")
result_path = Path("dataCaseStudy_Cement/raw_results/opex_sensitivity")

adopt.create_optimization_templates(casepath)

# Import data from the json file
info_cement = json.loads((json_files_path / "CementEmitter.json").read_text())
ccs_type = info_cement["Performance"]["ccs"]["ccs_type"]

# General input data
possible_plants = ["Vernasca", "Robilante", "Monselice", "Fanna"]
plant_analyzed = "Vernasca"
opex_fixed_oxy = 0.04  # baseline: 0.077
explored_carbon_tax = [100, 150, 200, 250, 300]
explored_el_price = [50, 100, 150, 200, 250]  # average el prices explored in the analysis
skip_solved_cases = parallel_cases.skip_solved_cases(1)  # do not re-run cases that already have results in result_path
distance_to_stor = 100
dymanics_on = 0
end_period = 8760
cost_extra_fuel = 15
pyhub = {}

# Electricity price profile (northern Italy), normalized
path_processed_data = Path("dataCaseStudy_Cement/dataSources/data_processed.xlsx")
electricity_price_data = pd.read_excel(path_processed_data, sheet_name="electricity_prices")
electricity_price_norm = (
    electricity_price_data["el_price_itNord"] / electricity_price_data["el_price_itNord"].mean()
)

clinker_data = pd.read_excel(path_processed_data, sheet_name="clinker_production")
clinker_demand = clinker_data[f"clinker_{plant_analyzed}"]


parallel_cases.list_cases(
    [f"carbon_tax_{ct}_el_price_{ep}" for ct in explored_carbon_tax for ep in explored_el_price]
)

os.makedirs(result_path, exist_ok=True)

# Results obtained with another opex cannot be reused
info_path = result_path / "opex_sensitivity_info.json"
if skip_solved_cases and any(result_path.glob("*/optimization_results.h5")):
    previous_opex = json.loads(info_path.read_text()).get("opex_fixed_oxy") if info_path.exists() else None
    if previous_opex != opex_fixed_oxy:
        raise ValueError(
            f"The results in {result_path} were obtained with opex_fixed_oxy = {previous_opex}. "
            f"Move or delete them before running the script (or set skip_solved_cases = 0)."
        )

with open(info_path, "w") as json_file:
    json.dump(
        {
            "opex_fixed_oxy": opex_fixed_oxy,
            "explored_carbon_tax": explored_carbon_tax,
            "explored_el_price": explored_el_price,
            "plant_analyzed": plant_analyzed,
        },
        json_file,
        indent=4,
    )


def case_is_solved(case_name):
    return any((d / "optimization_results.h5").exists() for d in result_path.glob(f"*_{case_name}"))


def run_case(case_name, carbon_tax, av_el_price):
    """
    Builds and solves one case

    :param str case_name: name of the case (used for the result folder)
    :param float carbon_tax: carbon tax [EUR/tCO2]
    :param float av_el_price: average electricity price [EUR/MWh]
    """
    electricity_price = electricity_price_norm * av_el_price

    # Load json template
    with open(casepath / "Topology.json", "r") as json_file:
        topology = json.load(json_file)
    # Nodes
    topology["nodes"] = ["storage", "industrial_cluster"]
    # Carriers:
    topology["carriers"] = [
        "electricity",
        "CO2captured",
        "heat",
        "extra_fuel",
        "gas",
        "clinker",
        "limestone"
    ]
    # Investment periods:
    topology["investment_periods"] = ["period1"]
    # Save json template
    with open(casepath / "Topology.json", "w") as json_file:
        json.dump(topology, json_file, indent=4)

    # Load json template
    with open(casepath / "ConfigModel.json", "r") as json_file:
        configuration = json.load(json_file)
    # Change objective
    configuration["optimization"]["objective"]["value"] = "costs"
    # Set MILP gap
    configuration["solveroptions"]["mipgap"]["value"] = 0.02
    configuration["performance"]["dynamics"]["value"] = dymanics_on
    # change save options
    configuration['reporting']['save_summary_path']['value'] = str(result_path)
    configuration['reporting']['save_path']['value'] = str(result_path)
    # Save json template
    with open(casepath / "ConfigModel.json", "w") as json_file:
        json.dump(configuration, json_file, indent=4)

    adopt.create_input_data_folder_template(casepath)

    node_location = pd.read_csv(casepath / "NodeLocations.csv", sep=";", index_col=0, header=0)
    for node in topology["nodes"]:
        node_location.at[node, "lon"] = 10
        node_location.at[node, "lat"] = 10
        node_location.at[node, "alt"] = 10
    node_location = node_location.reset_index()
    node_location.to_csv(casepath / "NodeLocations.csv", sep=";", index=False)

    # Add technologies
    with open(casepath / "period1" / "node_data" / "storage" / "Technologies.json", "r") as json_file:
        technologies = json.load(json_file)
    technologies["new"] = ["PermanentStorage_CO2_simple"]

    with open(casepath / "period1" / "node_data" / "storage" / "Technologies.json", "w") as json_file:
        json.dump(technologies, json_file, indent=4)

    with open(
        casepath / "period1" / "node_data" / "industrial_cluster" / "Technologies.json", "r"
    ) as json_file:
        technologies = json.load(json_file)
    technologies["new"] = ["CementHybridCCS", "CementEmitter", "HeatPump"]

    with open(
        casepath / "period1" / "node_data" / "industrial_cluster" / "Technologies.json", "w"
    ) as json_file:
        json.dump(technologies, json_file, indent=4)

    # Copy over technology files
    adopt.copy_technology_data(casepath, json_files_path)

    tec_data_path = casepath / "period1" / "node_data" / "industrial_cluster" / "technology_data"

    # copy_technology_data does not overwrite the json file of the CCS if it is already in the folder
    (tec_data_path / f"{ccs_type}.json").write_text((json_files_path / f"{ccs_type}.json").read_text())

    # Change the fixed opex of oxyfuel in the copied json file
    case_oxy_ccs = json.loads((json_files_path / "CementHybridCCS.json").read_text())
    case_oxy_ccs["Economics"]["other_economics"]["opex_fixed_oxy"] = opex_fixed_oxy
    (tec_data_path / "CementHybridCCS.json").write_text(json.dumps(case_oxy_ccs, indent=4))

    # Add networks
    with open(casepath / "period1" / "Networks.json", "r") as json_file:
        networks = json.load(json_file)
    networks["new"] = ["CO2PipelineOnshore"]

    with open(casepath / "period1" / "Networks.json", "w") as json_file:
        json.dump(networks, json_file, indent=4)

    adopt.copy_network_data(casepath, json_files_path_network)

    # Make a new folder for the new network
    os.makedirs(casepath / "period1" / "network_topology" / "new" / "CO2PipelineOnshore", exist_ok=True)
    # max size arc
    arc_size = pd.read_csv(casepath / "period1" / "network_topology" / "new" / "size_max_arcs.csv", sep=";",
                           index_col=0)
    arc_size.loc["industrial_cluster", "storage"] = 10000
    arc_size.to_csv(casepath / "period1" / "network_topology" / "new" / "CO2PipelineOnshore" / "size_max_arcs.csv",
                    sep=";")

    # Use the templates, fill and save them to the respective directory
    # Connection
    connection = pd.read_csv(casepath / "period1" / "network_topology" / "new" / "connection.csv", sep=";", index_col=0)
    connection.loc["industrial_cluster", "storage"] = 1
    connection.to_csv(casepath / "period1" / "network_topology" / "new" / "CO2PipelineOnshore" / "connection.csv",
                      sep=";")

    # Delete the template
    os.remove(casepath / "period1" / "network_topology" / "new" / "connection.csv")

    # Distance
    distance = pd.read_csv(casepath / "period1" / "network_topology" / "new" / "distance.csv", sep=";", index_col=0)
    distance.loc["industrial_cluster", "storage"] = distance_to_stor
    distance.to_csv(casepath / "period1" / "network_topology" / "new" / "CO2PipelineOnshore" / "distance.csv", sep=";")

    # Delete the template
    os.remove(casepath / "period1" / "network_topology" / "new" / "distance.csv")

    # Delete the max_size_arc template
    os.remove(casepath / "period1" / "network_topology" / "new" / "size_max_arcs.csv")

    # Set import limits/cost
    adopt.fill_carrier_data(
        casepath,
        value_or_data=5000,
        columns=["Import limit"],
        carriers=["electricity"],
        nodes=["industrial_cluster", "storage"],
    )

    adopt.fill_carrier_data(
        casepath,
        value_or_data=5000,
        columns=["Import limit"],
        carriers=["extra_fuel"],
        nodes=["industrial_cluster"],
    )

    adopt.fill_carrier_data(
        casepath,
        value_or_data=5000,
        columns=["Import limit"],
        carriers=["limestone"],
        nodes=["industrial_cluster"],
    )

    adopt.fill_carrier_data(
        casepath,
        value_or_data=cost_extra_fuel,
        columns=["Import price"],
        carriers=["extra_fuel"],
        nodes=["industrial_cluster"],
    )

    adopt.fill_carrier_data(
        casepath,
        value_or_data=electricity_price,
        columns=["Import price"],
        carriers=["electricity"],
        nodes=["industrial_cluster"],
    )

    adopt.fill_carrier_data(
        casepath,
        value_or_data=clinker_demand,
        columns=["Demand"],
        carriers=["clinker"],
        nodes=["industrial_cluster"],
    )

    carbon_price = np.ones(8760) * carbon_tax
    carbon_cost_path = (
        casepath / "period1" / "node_data" / "industrial_cluster" / "CarbonCost.csv"
    )
    carbon_cost_template = pd.read_csv(carbon_cost_path, sep=";", index_col=0, header=0)
    carbon_cost_template["price"] = carbon_price
    carbon_cost_template = carbon_cost_template.reset_index()
    carbon_cost_template.to_csv(carbon_cost_path, sep=";", index=False)

    # Construct and solve the model
    pyhub[case_name] = adopt.ModelHub()
    pyhub[case_name].read_data(casepath, start_period=0, end_period=end_period)
    pyhub[case_name].data.model_config['reporting']['case_name']['value'] = case_name
    parallel_cases.configure(pyhub[case_name], casepath)
    pyhub[case_name].construct_model()
    pyhub[case_name].construct_balances()
    pyhub[case_name].solve()


for carbon_tax in explored_carbon_tax:
    for av_el_price in explored_el_price:
        case_name = f"carbon_tax_{carbon_tax}_el_price_{av_el_price}"
        if not parallel_cases.selected(case_name):
            continue
        if skip_solved_cases and case_is_solved(case_name):
            print(f"Skipping {case_name}: already solved")
            continue
        run_case(case_name, carbon_tax, av_el_price)
        # free the memory of the solved model
        del pyhub[case_name]
