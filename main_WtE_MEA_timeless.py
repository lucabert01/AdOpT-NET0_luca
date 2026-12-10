# from adopt_net0.model_configuration import ModelConfiguration
import adopt_net0 as adopt
import json
import pandas as pd
from pathlib import Path
import numpy as np
from adopt_net0.data_preprocessing import load_climate_data_from_api
import os


# Import data from the json file
json_wasteCHP = Path("./dataCaseStudy_WtE/technologies_json/WasteCHP.json")
info_wasteCHP = json.loads(json_wasteCHP.read_text())
lhv = info_wasteCHP["Performance"]["LHV"]
th_efficiency = info_wasteCHP["Performance"]["th_efficiency"]
el_efficiency = info_wasteCHP["Performance"]["el_efficiency"]
emission_factor = info_wasteCHP["Performance"]["emission_factor"]
path_processed_data = Path("./dataCaseStudy_WtE/dataSources/hourly_data_casestudy.xlsx")
info_wasteCHP["Performance"]["ccs"]["possible"] = 1
json_wasteCHP.write_text(json.dumps(info_wasteCHP, indent=4))
data = pd.read_excel(path_processed_data)


# General input data
objective_function = "costs" # "emissions_net", "emissions_minC", "costs"
plant_analyzed = "PAIP" # one between: "silla2", "gerbido", "PAIP", "piacenza"
carbon_tax = 150
gas_price = 40
explored_dh_ratio = [0, 0.25, 0.5, 0.75,1] # ratio of peak DH demand to supply compared to peak heat prod. from WtE
existing_boiler_size = max(data[f"emission_{plant_analyzed}"])/emission_factor*lhv*th_efficiency
co2_concentration = data["co2_concentration_"+plant_analyzed]
wte_demand_is_averaged = 0
heat_demand_is_averaged = 0
rolling_av_hours = 24*7
distance_to_stor = 100
pyhub = {}

# Specify the path to your input data
casepath= Path("CaseStudies_WtE/MEA")
json_files_path = Path("./dataCaseStudy_WtE/technologies_json")
json_files_path_network = Path("./dataCaseStudy_WtE/network_json")
result_path = "./dataCaseStudy_WtE/raw_results/MEA_timeless"

adopt.create_optimization_templates(casepath)




for dh_ratio in explored_dh_ratio:
    pyhub_dh_ratio = f"dh_ratio_{dh_ratio}"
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
        "wasteIn",
        "wasteProcessed",
        "gas",
    ]
    # Investment periods:
    topology["investment_periods"] = ["period1"]
    # Save json template
    with open(casepath / "Topology.json", "w") as json_file:
        json.dump(topology, json_file, indent=4)
    
    end_period = 8760
    
    
    # Load json template
    with open(casepath / "ConfigModel.json", "r") as json_file:
        configuration = json.load(json_file)
    # Change objective
    configuration["optimization"]["objective"]["value"] = objective_function
    # Set MILP gap
    configuration["solveroptions"]["mipgap"]["value"] = 0.02
    # change save options
    configuration['reporting']['save_summary_path']['value'] = result_path
    configuration['reporting']['save_path']['value'] = result_path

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
    technologies["new"] = [ "WasteCHP"] # ,"WasteCHP"
    technologies["existing"] = {"Boiler_Industrial_NG": existing_boiler_size}

    with open(
        casepath / "period1" / "node_data" / "industrial_cluster" / "Technologies.json", "w"
    ) as json_file:
        json.dump(technologies, json_file, indent=4)
    
    # Copy over technology files
    adopt.copy_technology_data(casepath, json_files_path)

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
    print("Max size per arc:", arc_size)

    # Use the templates, fill and save them to the respective directory
    # Connection
    connection = pd.read_csv(casepath / "period1" / "network_topology" / "new" / "connection.csv", sep=";", index_col=0)
    connection.loc["industrial_cluster", "storage"] = 1
    connection.to_csv(casepath / "period1" / "network_topology" / "new" / "CO2PipelineOnshore" / "connection.csv",
                      sep=";")
    print("Connection:", connection)

    # Delete the template
    os.remove(casepath / "period1" / "network_topology" / "new" / "connection.csv")

    # Distance
    distance = pd.read_csv(casepath / "period1" / "network_topology" / "new" / "distance.csv", sep=";", index_col=0)
    distance.loc["industrial_cluster", "storage"] = distance_to_stor
    distance.to_csv(casepath / "period1" / "network_topology" / "new" / "CO2PipelineOnshore" / "distance.csv", sep=";")
    print("Distance:", distance)

    # Delete the template
    os.remove(casepath / "period1" / "network_topology" / "new" / "distance.csv")

    # Delete the max_size_arc template
    os.remove(casepath / "period1" / "network_topology" / "new" / "size_max_arcs.csv")

    # Import hourly profiles
    path_processed_data = Path("./dataCaseStudy_WtE/dataSources/hourly_data_casestudy.xlsx")
    data = pd.read_excel(path_processed_data)
    electricity_price = data["el_price_itNord"]
    if wte_demand_is_averaged:
        wasteProcessed_demand = data[f"waste_in_{plant_analyzed}"].rolling(window=rolling_av_hours,
                                                                           min_periods=1).mean()
    else:
        wasteProcessed_demand = data[f"waste_in_{plant_analyzed}"]
    # emissions  = emissions.to_numpy()
    norm_heat_demand = data["normalized_heat_demand_milan"]
    json_WasteCaL_CCS = Path("./dataCaseStudy_WtE/technologies_json/WasteCaL_CCS.json")
    info_WasteCaL_CCS = json.loads(json_WasteCaL_CCS.read_text())
    lhv = info_WasteCaL_CCS["Performance"]["LHV"]
    th_efficiency = info_WasteCaL_CCS["Performance"]["th_efficiency"]
    max_useful_heat_output = wasteProcessed_demand.mean() * lhv * th_efficiency
    peak_heat_demand = dh_ratio*max_useful_heat_output
    heat_demand = (norm_heat_demand * peak_heat_demand).rolling(window=rolling_av_hours, min_periods=1).mean()
    if heat_demand_is_averaged:
        heat_demand = (norm_heat_demand * peak_heat_demand).rolling(window=rolling_av_hours, min_periods=1).mean()
    else:
        heat_demand = (norm_heat_demand * peak_heat_demand)
    i = 0
    for t in range(len(heat_demand)):
        if (wasteProcessed_demand[t]*lhv*th_efficiency-heat_demand[t])<0:
            i = i+1
            print(f"Demand is greater than prod. in timestep {t}")

    # Set import limits/cost
    adopt.fill_carrier_data(
        casepath,
        value_or_data=1000,
        columns=["Export limit"],
        carriers=["electricity"],
        nodes=["industrial_cluster"],
    )
    adopt.fill_carrier_data(
        casepath,
        value_or_data=1000,
        columns=["Export limit"],
        carriers=["heat"],
        nodes=["industrial_cluster"],
    )
    


    adopt.fill_carrier_data(
        casepath,
        value_or_data=electricity_price.mean(),
        columns=["Export price"],
        carriers=["electricity"],
        nodes=["industrial_cluster"],
    )
    

    adopt.fill_carrier_data(
        casepath,
        value_or_data=1000,
        columns=["Import limit"],
        carriers=["wasteIn"],
        nodes=["industrial_cluster"],
    )


    adopt.fill_carrier_data(
        casepath,
        value_or_data=5000,
        columns=["Import limit"],
        carriers=["gas"],
        nodes=["industrial_cluster"],
    )

    adopt.fill_carrier_data(
        casepath,
        value_or_data=gas_price,
        columns=["Import price"],
        carriers=["gas"],
        nodes=["industrial_cluster"],
    )

    
    adopt.fill_carrier_data(
        casepath,
        value_or_data=wasteProcessed_demand.mean(),
        columns=["Demand"],
        carriers=["wasteProcessed"],
        nodes=["industrial_cluster"],
    )
    # constant heat demand: average over the hours with some demand (hours without demand are not counted)
    heat_demand_hours = heat_demand[heat_demand > 0]
    heat_demand_timeless = heat_demand_hours.mean() if len(heat_demand_hours) > 0 else 0
    print(f"DH ratio {dh_ratio}: constant heat demand {heat_demand_timeless:.2f} MW "
          f"(average of {len(heat_demand_hours)} hours with demand; average of all hours {heat_demand.mean():.2f} MW)")
    adopt.fill_carrier_data(
        casepath,
        value_or_data=heat_demand_timeless,
        columns=["Demand"],
        carriers=["heat"],
        nodes=["industrial_cluster"],
    )
    adopt.fill_carrier_data(
        casepath,
        value_or_data=1000,
        columns=["Import limit"],
        carriers=["electricity"],
        nodes=["storage"],
    )

    adopt.fill_carrier_data(
        casepath,
        value_or_data=0,
        columns=["Import price"],
        carriers=["electricity"],
        nodes=["storage"],
    )

    # Add hourly co2 concentration to ClimateData
    tech_with_hourly_co2_concentration = ["WasteCHP"]
    climate_data_file = (
            casepath / "period1" / "node_data" / "industrial_cluster" / "ClimateData.csv"
    )
    climate_data = pd.read_csv(climate_data_file)
    for tech in tech_with_hourly_co2_concentration:
        climate_data["co2_concentration_" + tech] = np.ones(len(co2_concentration)) * co2_concentration.mean()
    climate_data.to_csv(climate_data_file, index=False, sep=";")

    carbon_price = np.ones(8760) * carbon_tax
    carbon_cost_path = (
        casepath / "period1" / "node_data" / "industrial_cluster" / "CarbonCost.csv"
    )
    carbon_cost_template = pd.read_csv(carbon_cost_path, sep=";", index_col=0, header=0)
    carbon_cost_template["price"] = carbon_price
    carbon_cost_template = carbon_cost_template.reset_index()
    carbon_cost_template.to_csv(carbon_cost_path, sep=";", index=False)
    
    load_climate_data_from_api(folder_path=casepath)
    
    # Construct and solve the model
    pyhub[pyhub_dh_ratio] = adopt.ModelHub()
    pyhub[pyhub_dh_ratio].read_data(casepath, start_period=0, end_period=end_period)

    pyhub[pyhub_dh_ratio].data.model_config['reporting']['case_name'][
        'value'] = f"{pyhub_dh_ratio}_{objective_function}"
    # pyhub[pyhub_dh_ratio].data.time_series['full']['period1', 'industrial_cluster', 'CarrierData', 'heat', 'Demand'] = heat_demand
    
    
    pyhub[pyhub_dh_ratio].construct_model()
    pyhub[pyhub_dh_ratio].construct_balances()
    pyhub[pyhub_dh_ratio].solve()
    a=1

